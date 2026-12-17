"""Generation-time shape rules for a specialist model's tool call (17 Dec 2026).

Live, 16-17 Dec 2026: the small jira specialist (greedy, 256-token budget) sometimes never closed its JSON
(a quoted summary repeated until the budget ran out), wrote ``"arguments"`` before ``"name"``, or invented argument
keys and values; earlier calls failed parsing or were refused by SemanticGuard for unbound values. The disclosed
capability catalog and the worker protocol know the valid shape while the call is being written:

- one canonical call ``[{"name":"<disclosed tool>","arguments":{...}}]``, ``"name"`` first; argument keys only from
  that tool's schema, each at most once; values typed (JSON string with escapes and no raw controls, int without
  leading zeros, bool, list of strings, or an exact enum value);
- or a refusal: optional whitespace, the exact prefix ``I can't do that``, then words with no ``[``, ``{``, CR or LF,
  at most 400 bytes from the prefix start.

Nothing else is constrained; parser, SemanticGuard and ToolGateway check the call exactly as before. The constraint
works on byte pieces of the tokenizer (multi-byte pieces may carry a value's end, a key's start and a closer
together). A generation-only no-repeat n-gram rule stops a token loop inside a free string or refusal; prompt tokens
are never counted. A batch, an unexpected token, an unsupported tokenizer or a malformed catalog leaves generation
unconstrained.
"""
import random

import pytest
import torch

from subagents.core.orchestration.runtime import worker_refusal
from subagents.llm.runtime import plan_constraint as module
from subagents.llm.runtime.plan_constraint import (
    NO_REPEAT_NGRAM,
    CallTokenTable,
    RoutingPlanConstraint,
    SpecialistCallConstraint,
    TokenTable,
    current_specialist,
    plan_constraint,
    routing_plan,
    specialist_call,
    specialist_constraint,
    specialist_rules,
)


def _build_pieces():
    pieces = [""]

    def add(piece):
        if piece not in pieces:
            pieces.append(piece)

    for code in range(0x20, 0x7F):
        add(chr(code))
    add("\n")
    add("\t")
    add("\r")
    add("é")
    for piece in [
        '[{"name":"', '","arguments":{', '","arguments":', '","arguments":{}',
        '"name"', '"arguments"', '{"name":"', '"name":"', '"arguments":{',
        'ticket_create', 'ticket_get', 'ticket_', '_create', 'ticket',
        'project_key', 'summary', 'labels', 'dry_run', 'limit', 'priority',
        '"project_key"', '"summary"', '"labels"', '"dry_run"', '"limit"', '"priority"',
        '"project_key":"', '"summary":"', '"labels":', '"limit":', '"dry_run":', '"priority":"',
        'SUP-1', 'SUP', 'OPS', 'Low', 'High', 'Hello world',
        "I can't do that", " can't do that", " can't", " do that",
        'true', 'false', 'tru', '\\"', '\\n', '\\u00e9', '12', '10', '01',
        '}}]', '"}}]', '}]', '}}', '"]', '"}', '":', '":"', '","', '":["', '":{',
        ',"arguments":', '{"arguments":', '"arguments":{}', '{}', '[]',
    ]:
        add(piece)
    return pieces


PIECES = _build_pieces()
ID = {piece: index for index, piece in enumerate(PIECES)}
TABLE = CallTokenTable([piece.encode("utf-8") for piece in PIECES])
PROMPT = [ID["x"]] * 3

CATALOG = [
    {
        "name": "ticket_create",
        "description": "Create a Jira ticket.",
        "argument_schema": {
            "project_key": {"type": "str"},
            "summary": {"type": "str"},
            "labels": {"type": "list[str]"},
            "limit": {"type": "int"},
            "dry_run": {"type": "bool"},
            "priority": {"type": "str", "enum": ["Low", "High"]},
        },
    },
    {
        "name": "ticket_get",
        "description": "Get a Jira ticket.",
        "argument_schema": {
            "project_key": {"type": "str", "enum": ["SUP", "OPS"]},
        },
    },
    {"name": "ticket_ping", "description": "No arguments.", "argument_schema": None},
]

CREATE = ['[{"name":"', "ticket_create", '","arguments":{']
GET = ['[{"name":"', "ticket_get", '","arguments":{']
GET_KEY = [*GET, '"project_key":"']
GET_CALL = [*GET_KEY, "SUP", '"}}]']
REFUSAL = "I can't do that"
REFUSAL_TEXT = [REFUSAL, " ", "s", "o", "r", "r", "y", "."]
EPS = float("-inf")


def spell(text):
    return list(text)


def constraint(catalog=CATALOG):
    return SpecialistCallConstraint(TABLE, specialist_rules(catalog))


def ids_of(pieces):
    return [ID[piece] for piece in pieces]


def allowed_after(c, pieces=(), vocab=None, prompt=PROMPT):
    vocab = len(PIECES) if vocab is None else vocab
    c(torch.tensor([prompt]), torch.zeros((1, vocab)))
    out = c(torch.tensor([prompt + ids_of(list(pieces))]), torch.zeros((1, vocab)))
    assert "stopped=True" not in c.summary()
    return {PIECES[i] if i < len(PIECES) else i for i in range(vocab) if out[0, i] > EPS}


def run_greedy(c, wanted, distractor=None, prompt=PROMPT, vocab=None):
    vocab = len(PIECES) if vocab is None else vocab
    generated = []
    c(torch.tensor([prompt]), torch.zeros((1, vocab)))
    for piece in wanted:
        scores = torch.zeros((1, vocab))
        scores[0, ID[piece]] = 2.0
        if distractor is not None:
            scores[0, ID[distractor]] = 5.0
        out = c(torch.tensor([prompt + ids_of(generated)]), scores)
        token = int(out[0].argmax())
        if token == ID[""]:
            break
        generated.append(PIECES[token])
    return generated


# ============================================================
# SCOPED CONTEXT AND RULES
# ============================================================


def test_a_specialist_generation_is_constrained_only_inside_specialist_call():
    assert specialist_constraint(TABLE) is None
    assert current_specialist() is None
    with specialist_call(CATALOG):
        rules = current_specialist()
        assert rules is not None
        assert [tool.name for tool in rules.tools] == [b"ticket_create", b"ticket_get", b"ticket_ping"]
        first = specialist_constraint(TABLE)
        assert isinstance(first, SpecialistCallConstraint)
        assert isinstance(specialist_constraint(lambda: TABLE), SpecialistCallConstraint)
        assert specialist_constraint(lambda: None) is None
        assert plan_constraint(TABLE) is None
    assert current_specialist() is None
    assert specialist_constraint(TABLE) is None
    assert plan_constraint(TABLE) is None


def test_the_context_resets_after_an_error():
    with pytest.raises(RuntimeError):
        with specialist_call(CATALOG):
            raise RuntimeError("boom")
    assert current_specialist() is None


def test_routing_and_specialist_scopes_are_separate():
    with specialist_call(CATALOG):
        with routing_plan(("proxmox_backups",)):
            assert plan_constraint(TABLE) is not None
            assert specialist_constraint(TABLE) is not None
        assert plan_constraint(TABLE) is None
        assert specialist_constraint(TABLE) is not None
    assert specialist_constraint(TABLE) is None


@pytest.mark.parametrize(
    "catalog",
    [
        None,
        {},
        [],
        "x",
        [42],
        [{}],
        [{"name": ""}],
        [{"name": 5}],
        [{"name": 'ticket"x'}],
        [{"name": "ticket\\x"}],
        [{"name": "ticket x"}],
        [{"name": "a"}, {"name": "a"}],
        [{"name": "a", "argument_schema": []}],
        [{"name": "a", "argument_schema": {"k": "str"}}],
        [{"name": "a", "argument_schema": {"k": {}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "float"}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "object"}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "str", "enum": []}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "str", "enum": "x"}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "str", "enum": [1]}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "int", "enum": ["1"]}}}],
        [{"name": "a", "argument_schema": {"k": {"type": "str", "enum": ['a"b']}}}],
        [{"name": "a", "argument_schema": {"bad key": {"type": "str"}}}],
        [{"name": "a", "argument_schema": {'bad"key': {"type": "str"}}}],
    ],
)
def test_malformed_catalogs_leave_the_generation_unconstrained(catalog, capsys):
    assert specialist_rules(catalog) is None
    with specialist_call(catalog):
        assert current_specialist() is None
        assert specialist_constraint(TABLE) is None
    if catalog is not None:
        assert "[SPECIALIST_CONSTRAINT] not used reason=" in capsys.readouterr().out
    else:
        assert capsys.readouterr().out == ""


def test_a_valid_catalog_without_an_argument_schema_has_a_tool_with_no_arguments():
    rules = specialist_rules([{"name": "ping", "description": "No arguments."}])
    assert rules is not None
    assert rules.tools[0].name == b"ping" and rules.tools[0].arguments == ()


# ============================================================
# CANONICAL CALL SHAPE
# ============================================================


def test_a_disclosed_call_from_multi_byte_pieces_is_valid_json_and_then_only_ends():
    c = constraint()
    allowed = allowed_after(c, GET_CALL)
    assert allowed == {"", " ", "\n", "\t", "\r"}
    assert "".join(GET_CALL) == '[{"name":"ticket_get","arguments":{"project_key":"SUP"}}]'


def test_name_comes_first_and_only_a_disclosed_name_is_written():
    c = constraint()
    after_open = allowed_after(c, ["[", "{"])
    assert '"name"' in after_open and '"' in after_open
    assert '"arguments"' not in after_open
    after_open_quote = allowed_after(c, ["[", "{", '"'])
    assert "n" in after_open_quote
    assert "a" not in after_open_quote and '"arguments"' not in after_open_quote and "x" not in after_open_quote
    after_name_key = allowed_after(c, ["[", "{", '"name"', ":"])
    assert '"' in after_name_key and " " in after_name_key
    assert "n" not in after_name_key
    inside_name = allowed_after(c, ["[", "{", '"name":"'])
    assert "t" in inside_name and "ticket_create" in inside_name and "ticket_get" in inside_name
    assert "x" not in inside_name and "s" not in inside_name
    after_ticket_c = allowed_after(c, [*["[", "{", '"name":"'], *spell("ticket_c")])
    assert "r" in after_ticket_c           # ticket_create
    assert "g" not in after_ticket_c       # ticket_get does not continue 'ticket_c'
    assert '"' not in after_ticket_c       # the name is not complete yet


def test_the_name_value_must_be_followed_by_arguments_and_the_call_must_close():
    c = constraint()
    after_name = allowed_after(c, ['[{"name":"', "ticket_get"])
    assert '"' in after_name and "," not in after_name and "}" not in after_name
    after_closing_quote = allowed_after(c, ['[{"name":"', "ticket_get", '"'])
    assert "," in after_closing_quote and "}" not in after_closing_quote
    after_comma = allowed_after(c, ['[{"name":"', "ticket_get", '"', ","])
    assert '"' in after_comma and "x" not in after_comma
    after_key_start = allowed_after(c, ['[{"name":"', "ticket_get", '"', ",", '"'])
    assert "a" in after_key_start and "n" not in after_key_start
    after_args_open = allowed_after(c, GET)
    assert '"' in after_args_open and "}" in after_args_open and "]" not in after_args_open
    after_args_done = allowed_after(c, [*GET_KEY, "SUP", '"', "}"])
    assert "}" in after_args_done and "]" not in after_args_done and "x" not in after_args_done
    after_call_object = allowed_after(c, [*GET_KEY, "SUP", '"', "}", "}"])
    assert "]" in after_call_object and "}" not in after_call_object and "]" in after_call_object


def test_whitespace_is_allowed_between_structural_tokens_only():
    c = constraint()
    spaced = [
        " ", "\n", "[", " ", "{", "\n", '"', "n", "a", "m", "e", '"', " ", ":", " ",
        '"', *spell("ticket_ping"), '"', " ", ",", " ", '"arguments"', ":", " ", "{", " ", "}",
        " ", "}", " ", "]", " ", "\n",
    ]
    assert allowed_after(c, spaced) == {"", " ", "\n", "\t", "\r"}
    text = "".join(spaced)
    assert text.replace(" ", "").replace("\n", "") == '[{"name":"ticket_ping","arguments":{}}]'
    # whitespace never appears inside a literal, a name, a bool or between '-' and digits
    assert " " not in allowed_after(c, ["[", "{", '"'])
    assert " " not in allowed_after(c, ["[", "{", '"name":"'])
    after_limit_minus = allowed_after(c, [*CREATE, '"limit":', "-"])
    assert " " not in after_limit_minus and "\n" not in after_limit_minus
    after_bool_t = allowed_after(c, [*CREATE, '"dry_run":', "t"])
    assert " " not in after_bool_t


def test_argument_keys_come_only_from_the_chosen_tools_schema_each_at_most_once():
    c = constraint()
    create_keys = allowed_after(c, CREATE)
    for key in ('"project_key"', '"summary"', '"labels"', '"dry_run"', '"limit"', '"priority"'):
        assert key in create_keys
    assert "x" not in create_keys and "a" not in create_keys
    get_keys = allowed_after(c, GET)
    assert '"project_key"' in get_keys
    assert '"summary"' not in get_keys and '"limit"' not in get_keys and '"labels"' not in get_keys
    # only one key exists for ticket_get: after its value no second key can follow
    get_after_value = allowed_after(c, [*GET_KEY, "SUP", '"'])
    assert "}" in get_after_value and "," not in get_after_value
    # ticket_create has more keys: a comma is allowed, then an unused key only
    used_labels = [*CREATE, '"labels":', "[", "]"]
    after_labels = allowed_after(c, used_labels)
    assert "," in after_labels and "}" in after_labels
    after_next_open = allowed_after(c, [*used_labels, ",", '"'])
    assert "s" in after_next_open and "p" in after_next_open
    after_next_l = allowed_after(c, [*used_labels, ",", '"', "l"])
    assert "i" in after_next_l                 # limit
    assert "a" not in after_next_l             # labels is already written
    # a trailing comma before '}' is never allowed
    assert "}" not in allowed_after(c, [*used_labels, ","])


def test_string_values_are_free_json_text_with_escapes_and_no_raw_controls():
    c = constraint()
    body = [*CREATE, '"summary":"']
    inside = allowed_after(c, body)
    assert {"a", " ", "[", "]", "\\", '"', "Hello world", "\\n", "\\u00e9", '\\"'} <= inside
    assert "\n" not in inside and "\r" not in inside and "\t" not in inside
    assert '","arguments":{' not in inside      # it would leave the string and write an unknown key
    after_space = allowed_after(c, [*body, *spell("Hello world")])
    assert '"' in after_space and "a" in after_space
    after_escape = allowed_after(c, [*body, "\\"])
    assert {'"', "\\", "/", "b", "f", "n", "r", "t", "u"} <= after_escape
    assert "x" not in after_escape and "0" not in after_escape
    after_hex_start = allowed_after(c, [*body, "\\", "u"])
    assert "0" in after_hex_start and "9" in after_hex_start and "e" in after_hex_start and "f" in after_hex_start
    assert "g" not in after_hex_start and '"' not in after_hex_start and " " not in after_hex_start
    after_three_hex = allowed_after(c, [*body, "\\", "u", "0", "0", "e"])
    assert "9" in after_three_hex and '"' not in after_three_hex
    after_hex = allowed_after(c, [*body, "\\", "u", "0", "0", "e", "9"])
    assert '"' in after_hex and "a" in after_hex
    # closing the string reaches the argument's end: comma (more keys), '}' or whitespace, never ']'
    after_close = allowed_after(c, [*body, "a", '"'])
    assert {" ", ",", "}"} <= after_close and '"' not in after_close
    assert "]" not in after_close and "a" not in after_close
    # a piece may close the string, end the argument and close both objects at once
    closed = allowed_after(c, [*body, "a"])
    assert '"}}]' in closed


def test_integer_values_follow_json_digits_without_a_leading_zero():
    c = constraint()
    start = [*CREATE, '"limit":']
    first = allowed_after(c, start)
    assert set("0123456789-") <= first and " " in first
    assert '"' not in first and "." not in first and "a" not in first
    after_minus = allowed_after(c, [*start, "-"])
    assert set("0123456789") <= after_minus
    assert "-" not in after_minus and " " not in after_minus and "." not in after_minus
    after_zero = allowed_after(c, [*start, "0"])
    assert " " in after_zero and "," in after_zero and "}" in after_zero
    assert not (set("0123456789") & after_zero) and "." not in after_zero
    after_minus_zero = allowed_after(c, [*start, "-", "0"])
    assert not (set("0123456789") & after_minus_zero)
    assert "." not in allowed_after(c, [*start, "1", "2"])
    assert set("0123456789") <= allowed_after(c, [*start, "1", "2"])
    assert '"' not in allowed_after(c, [*start, "1", "2"])
    after_comma = allowed_after(c, [*start, "1", "2", ","])
    assert '"' in after_comma and "0" not in after_comma


def test_boolean_values_are_exactly_true_or_false():
    c = constraint()
    start = [*CREATE, '"dry_run":']
    first = allowed_after(c, start)
    assert {"t", "f", " ", "true", "false"} <= first
    assert "a" not in first and '"' not in first and "0" not in first and "T" not in first
    after_t = allowed_after(c, [*start, "t"])
    assert "r" in after_t and "f" not in after_t and "a" not in after_t
    after_tru = allowed_after(c, [*start, "tru"])
    assert "e" in after_tru and "x" not in after_tru and after_tru & set("abcfghijklmnopqrstuvwxyz") == set()
    after_true = allowed_after(c, [*start, "true"])
    assert " " in after_true and "," in after_true and "}" in after_true
    assert not (after_true & set("abcdefghijklmnopqrstuvwxyz")) and '"' not in after_true
    after_false = allowed_after(c, [*start, "false"])
    assert " " in after_false and "," in after_false and "}" in after_false
    assert not (after_false & set("abcdefghijklmnopqrstuvwxyz"))
    after_true_comma = allowed_after(c, [*start, "true", ","])
    assert '"' in after_true_comma and "e" not in after_true_comma


def test_list_of_strings_takes_string_items_with_commas_only():
    c = constraint()
    start = [*CREATE, '"labels":']
    first = allowed_after(c, start)
    assert "[" in first and " " in first and '"' not in first
    after_open = allowed_after(c, [*start, "["])
    assert {" ", "]", '"'} <= after_open and "a" not in after_open
    empty = allowed_after(c, [*start, "[", "]"])
    assert {" ", ",", "}"} <= empty and "]" not in empty and '"' not in empty
    after_item = allowed_after(c, [*start, "[", '"', "a", '"'])
    assert {" ", ",", "]"} <= after_item and "}" not in after_item and "a" not in after_item
    after_comma = allowed_after(c, [*start, "[", '"', "a", '"', ","])
    assert {" ", '"'} <= after_comma and "]" not in after_comma and "," not in after_comma
    after_second = allowed_after(c, [*start, "[", '"', "a", '"', ",", '"', "b", '"'])
    assert "]" in after_second and "," in after_second and "}" not in after_second
    after_list = allowed_after(c, [*start, "[", '"', "a", '"', ",", '"', "b", '"', "]"])
    assert "}" in after_list and "," in after_list and "]" not in after_list
    closed = allowed_after(c, [*start, "[", '"', "a", '"', "]"])
    assert "}" in closed and "," in closed
    assert "}}]" in closed


def test_enum_values_match_exactly():
    c = constraint()
    inside = allowed_after(c, GET_KEY)
    assert {"S", "O"} <= inside
    assert not (inside & (set("abcdefghijklmnopqrstuvwxyz") - {"t"}))
    assert "s" not in inside and "o" not in inside and '"' not in inside and "X" not in inside
    after_s = allowed_after(c, [*GET_KEY, "S"])
    assert "U" in after_s and "O" not in after_s and "X" not in after_s
    after_su = allowed_after(c, [*GET_KEY, "S", "U"])
    assert "P" in after_su and "X" not in after_su and '"' not in after_su
    after_complete = allowed_after(c, [*GET_KEY, "S", "U", "P"])
    assert '"' in after_complete and '"}}]' in after_complete
    assert not (after_complete & set("abcdefghijklmnopqrstuvwxyz")) and "X" not in after_complete
    after_json = allowed_after(c, [*GET_KEY, "S", "U", "P", '"', "}", "}", "]"])
    assert "" in after_json and '"' not in after_json
    priority = allowed_after(c, [*CREATE, '"priority":"'])
    assert {"Low", "High", "L", "H"} <= priority
    assert "l" not in priority and "S" not in priority and '"' not in priority
    after_high = allowed_after(c, [*CREATE, '"priority":"', "High"])
    assert '"' in after_high and "H" not in after_high and "L" not in after_high


# ============================================================
# REFUSALS
# ============================================================


def test_only_the_refusal_prefix_and_square_brace_start_a_response():
    c = constraint()
    first = allowed_after(c, [])
    assert {"[", " ", "\n", "I", "I can't do that", " can't"} & first == {"[", " ", "\n", "I", "I can't do that"}
    assert "" not in first and "a" not in first and '"' not in first and "{" not in first and " can't" not in first
    after_i = allowed_after(c, ["I"])
    assert {" ", " can't", " can't do that"} <= after_i
    assert "a" not in after_i and "[" not in after_i and "\n" not in after_i and "" not in after_i
    after_space = allowed_after(c, ["I", " "])
    assert "c" in after_space and "x" not in after_space
    after_mid = allowed_after(c, ["I", *spell(" can't do tha")])
    assert "t" in after_mid and "" not in after_mid
    after_prefix = allowed_after(c, [REFUSAL])
    assert "c" in after_prefix and "" in after_prefix


def test_refusal_words_hold_no_bracket_brace_or_newline_and_may_end():
    c = constraint()
    after_prefix = allowed_after(c, [REFUSAL])
    assert "" in after_prefix and "a" in after_prefix and " " in after_prefix
    assert "}" in after_prefix and "]" in after_prefix and "\\" in after_prefix and '"' in after_prefix
    for blocked in ("[", "{", "\n", "\r", '[{"name":"', '","arguments":{', '"arguments":{}'):
        assert blocked not in after_prefix
    after_words = allowed_after(c, [REFUSAL, *spell(" sorry.")])
    assert "" in after_words and "a" in after_words
    assert "[" not in after_words and "{" not in after_words and "\n" not in after_words
    with_leading_ws = allowed_after(c, [" ", "\n"])
    assert "I" in with_leading_ws and "I can't do that" in with_leading_ws
    full = "".join([REFUSAL, *spell(" sorry.")])
    assert worker_refusal(full) == full


def _filler(count, seed=7):
    rng = random.Random(seed)
    alphabet = [ch for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-_/;:()"]
    return [rng.choice(alphabet) for _ in range(count)]


def test_a_refusal_is_at_most_400_bytes_from_its_prefix_start():
    c = constraint()
    # "I can't do that" is 15 bytes; 384 more reach 399, leaving room for one byte only
    near = [REFUSAL, *_filler(384)]
    allowed = allowed_after(c, near)
    assert "a" in allowed and " " in allowed and "" in allowed
    assert "Hello world" not in allowed and "true" not in allowed and "SUP" not in allowed
    full_text = "".join([REFUSAL, *_filler(385)])
    assert len(full_text) == 400
    at_limit = allowed_after(c, [REFUSAL, *_filler(385)])
    assert at_limit == {""}
    assert worker_refusal(full_text) == full_text


# ============================================================
# EOS / SPECIAL / UNKNOWN IDS, UNEXPECTED TOKENS, REPETITION
# ============================================================


def test_eos_special_and_unknown_ids_are_allowed_only_where_a_call_or_refusal_may_end():
    vocab = len(PIECES) + 2
    extra = len(PIECES) + 1
    c = constraint()
    start = allowed_after(c, [], vocab=vocab)
    assert "" not in start and extra not in start and len(PIECES) not in start
    inside = allowed_after(c, [*GET_KEY, "SUP"], vocab=vocab)
    assert "" not in inside and extra not in inside and len(PIECES) not in inside
    open_array = allowed_after(c, ["["], vocab=vocab)
    assert "" not in open_array and extra not in open_array and len(PIECES) not in open_array
    call_ended = allowed_after(c, GET_CALL, vocab=vocab)
    assert "" in call_ended and extra in call_ended and len(PIECES) in call_ended
    prefix = allowed_after(c, ["I"], vocab=vocab)
    assert "" not in prefix and extra not in prefix
    refused = allowed_after(c, [REFUSAL], vocab=vocab)
    assert "" in refused and extra in refused and len(PIECES) in refused


def test_a_batch_or_an_unexpected_token_leaves_the_scores_as_they_are():
    c = constraint()
    scores = torch.zeros((2, len(PIECES)))
    assert torch.equal(c(torch.zeros((2, 4), dtype=torch.long), scores), scores)
    c = constraint()
    c(torch.tensor([PROMPT]), torch.zeros((1, len(PIECES))))
    broken = PROMPT + [ID["["], ID["]"]]          # ']' cannot follow '[': a call object must open
    scores = torch.zeros((1, len(PIECES)))
    assert torch.equal(c(torch.tensor([broken]), scores), scores)
    later = torch.zeros((1, len(PIECES)))
    assert torch.equal(c(torch.tensor([broken + [ID["{"]]]), later), later)
    assert "stopped=True" in c.summary()


def test_repetition_blocks_only_tokens_from_repeating_a_generated_ngram():
    assert NO_REPEAT_NGRAM == 8
    c = constraint()
    prefix = [REFUSAL]
    seven = allowed_after(c, [*prefix, *["a"] * 7])
    assert "a" in seven                              # only 7 'a's generated: no repeated 8-gram yet
    eight = allowed_after(c, [*prefix, *["a"] * 8])
    assert "a" not in eight and "b" in eight and "" in eight
    assert c.repeats >= 1
    cycle = allowed_after(c, [*prefix, *list("abcd" * 3)])
    assert "a" not in cycle and "z" in cycle
    # prompt tokens are never counted: a prompt full of one token does not ban writing it
    c2 = constraint()
    prompt = [ID["a"]] * 12
    allowed = allowed_after(c2, [REFUSAL], prompt=prompt)
    assert "a" in allowed
    allowed = allowed_after(c2, [REFUSAL, *["a"] * 7], prompt=prompt)
    assert "a" in allowed


def test_scores_preferring_a_blocked_token_are_masked_and_counted():
    c = constraint()
    scores = torch.zeros((1, len(PIECES)))
    scores[0, ID["a"]] = 5.0
    c(torch.tensor([PROMPT]), torch.zeros((1, len(PIECES))))
    out = c(torch.tensor([PROMPT]), scores)
    assert out[0, ID["a"]] == EPS
    assert out[0, ID["["]] == 0.0
    assert c.changed == 1 and c.steps == 2
    summary = c.summary()
    assert "tools=3" in summary and "steps=2" in summary and "changed=1" in summary and "stopped=False" in summary


# ============================================================
# GREEDY DECODING
# ============================================================


def test_greedy_decoding_writes_one_canonical_call_and_stops_at_eos():
    c = constraint()
    wanted = [*GET_CALL, ""]
    generated = run_greedy(c, wanted, distractor="x")
    text = "".join(generated)
    assert text == '[{"name":"ticket_get","arguments":{"project_key":"SUP"}}]'
    assert c.changed >= 1


def test_greedy_decoding_writes_a_refusal_in_words_and_stops_at_eos():
    c = constraint()
    wanted = [*REFUSAL_TEXT, ""]
    generated = run_greedy(c, wanted)
    text = "".join(generated)
    assert text == "I can't do that sorry."
    assert worker_refusal(text) == text
