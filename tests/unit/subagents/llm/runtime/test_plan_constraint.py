"""Generation-time format rules for the local hub's routing plan (16 Dec 2026).

Measured: of the QA user's stored plans that were not valid JSON (and not cut by storage), 42 of 57 broke at a closer
of the wrong kind; live on 16 Dec 17 first plans listed two or more capabilities in one intent. A plan-only evaluation
(off 27/40, on 29/40) showed that cutting the list in the FIRST generation also turned one passing case into a wrong
one, so the cut applies only in the repair, to a read intent, after a disclosed first name. Closers always match.

These tests use a small byte-piece vocabulary with the multi-byte pieces that matter on the hub's Tekken tokenizer
(`":[`, `"]`, `"],"`, `"]}`, `}]`, `]}` ...). Token 0 is the end of sequence (no bytes).
"""
import json

import torch

from subagents.llm.runtime import plan_constraint as module
from subagents.llm.runtime.plan_constraint import RoutingPlanConstraint, TokenTable, plan_constraint, routing_plan

PIECES = [
    "", "{", "}", "[", "]", ",", ":", '"', '":', '":[', '":["', '":"', '"]', '"],"', '"]}', '",', '"}', '":{"',
    '{"', "}]", "]}", "}}", "}]}", "[]", " ", "\\", '\\"', "allowed", "_tools", "effect", "read", "mutation",
    "summary", "intent", "delegations", "proxmox", "_backups", "_database", "_inventory", "x", "a b", "_x",
]
ID = {piece: index for index, piece in enumerate(PIECES)}
NAMES = ("proxmox_database_inventory", "proxmox_backups")
TABLE = TokenTable([piece.encode() for piece in PIECES])
PROMPT = [ID["x"]] * 3
CLOSERS = {"}", "]", "}]", "]}", "}}", "}]}"}
# Outside every container a closer has nothing to close; everything else (strings included) is possible.
TOP = set(PIECES) - CLOSERS
READ_LIST = ("{", '"', "effect", '":"', "read", '",', '"', "allowed", "_tools", '":[')


def rule(one_read=False, names=NAMES):
    return RoutingPlanConstraint(TABLE, names, one_read=one_read)


def left_open(constraint, *pieces, vocab=len(PIECES)):
    """The pieces the constraint leaves possible after the plan so far (its first call sees the prompt alone)."""
    constraint(torch.tensor([PROMPT]), torch.zeros((1, vocab)))
    sequence = PROMPT + [ID[piece] for piece in pieces]
    out = constraint(torch.tensor([sequence]), torch.zeros((1, vocab)))
    return {PIECES[index] if index < len(PIECES) else index
            for index in range(vocab) if out[0, index] > float("-inf")}


def test_before_and_after_the_plan_only_a_closer_is_refused_and_it_may_end():
    assert left_open(rule()) == TOP
    assert left_open(rule(), "{", '"', "summary", '":"', "x", '"}') == TOP


def test_a_closer_of_the_wrong_kind_is_never_written():
    inside_object = left_open(rule(), "{", '"', "summary", '":"', "x", '"')
    assert "}" in inside_object and "]" not in inside_object and "]}" not in inside_object
    inside_list = left_open(rule(), "{", '"', "delegations", '":', "[", "{", "}")
    assert "]" in inside_list and "}" not in inside_list and "]}" in inside_list and "}]" not in inside_list
    nested = left_open(rule(), "{", '"', "delegations", '":', "[", "{", '"', "summary", '":"', "x", '"')
    assert "}]}" in nested and "}}" not in nested and "]}" not in nested


def test_the_plan_cannot_end_while_a_container_or_string_is_open():
    assert "" not in left_open(rule(), "{", '"', "summary", '":"', "x")
    assert "" not in left_open(rule(), "{", '"', "delegations", '":', "[")
    assert "" in left_open(rule(), "{", '"', "summary", '":"', "x", '"}')


def test_brackets_and_quotes_inside_a_string_are_text():
    left = left_open(rule(), "{", '"', "summary", '":"', "]", "}", "[", '\\"', "x", '"')
    assert "}" in left and "]" not in left          # the object is still the innermost container
    assert '"' in left_open(rule(), "{", '"', "summary", '":"', "\\")   # an escaped quote stays in the string


def test_without_the_cut_a_list_may_name_several_capabilities():
    """The first generation keeps the model's own list; the contract refuses two names, as before."""
    left = left_open(rule(), *READ_LIST, '"', "proxmox", "_backups")
    assert '",' in left and '"]' in left


def test_in_a_read_repair_the_list_ends_after_its_first_disclosed_name():
    left = left_open(rule(one_read=True), *READ_LIST, '"', "proxmox", "_backups")
    assert '",' not in left and '"' in left and {'"]', '"],"', '"]}'} <= left
    after = left_open(rule(one_read=True), *READ_LIST, '"', "proxmox", "_backups", '"')
    assert after == {"]", "]}", " "}
    closed = left_open(rule(one_read=True), *READ_LIST, '"', "proxmox", "_backups", '"]')
    assert "," in closed and "}" in closed and "]" not in closed


def test_the_cut_never_chooses_or_completes_a_name():
    """Inside the name every text is possible: an undisclosed name is the contract's to refuse."""
    inside = left_open(rule(one_read=True), *READ_LIST, '"', "proxmox")
    assert {"_backups", "_database", "_x", "x", "a b"} <= inside
    undisclosed = left_open(rule(one_read=True), *READ_LIST, '"', "proxmox", "_x")
    assert '",' in undisclosed                     # not disclosed: no cut, the list goes on as written


def test_a_change_or_an_effect_written_after_the_list_is_never_cut():
    mutation = ("{", '"', "effect", '":"', "mutation", '",', '"', "allowed", "_tools", '":[')
    assert '",' in left_open(rule(one_read=True), *mutation, '"', "proxmox", "_backups")
    no_effect_yet = ("{", '"', "allowed", "_tools", '":[')
    assert '",' in left_open(rule(one_read=True), *no_effect_yet, '"', "proxmox", "_backups")


def test_the_key_text_inside_a_value_is_only_text():
    value = ("{", '"', "effect", '":"', "read", '",', '"', "summary", '":"', "allowed", "_tools", '"', ":", "[")
    assert '",' in left_open(rule(one_read=True), *value, '"', "proxmox", "_backups")


def test_greedy_decoding_in_a_read_repair_keeps_the_first_name_and_valid_json():
    """The scores prefer a second name and a wrong closer; only the valid continuation is left."""
    wanted = ['{"', "effect", '":"', "read", '",', '"', "allowed", "_tools", '":["', "proxmox", "_database",
              "_inventory", '",', '"', "proxmox", "_backups", '"]}']
    constraint, generated = rule(one_read=True), []
    for want in wanted:
        scores = torch.full((1, len(PIECES)), -5.0)
        scores[0, ID[want]] = 5.0
        scores[0, ID['"]}']] = 2.0
        out = constraint(torch.tensor([PROMPT + generated]), scores)
        token = int(out[0].argmax())
        generated.append(token)
        if token == ID['"]}']:
            break
    text = "".join(PIECES[token] for token in generated)
    assert json.loads(text) == {"effect": "read", "allowed_tools": ["proxmox_database_inventory"]}
    assert constraint.changed >= 1


def test_a_new_generation_starts_a_new_scan():
    constraint = rule()
    left_open(constraint, "{", '"', "summary", '":"')
    assert left_open(constraint) == TOP


def test_a_batch_or_an_unexpected_token_leaves_the_scores_as_they_are():
    constraint = rule()
    scores = torch.zeros((2, len(PIECES)))
    assert torch.equal(constraint(torch.zeros((2, 4), dtype=torch.long), scores), scores)
    constraint = rule()
    constraint(torch.tensor([PROMPT]), torch.zeros((1, len(PIECES))))
    broken = PROMPT + [ID["{"], ID["]"]]           # a closer the constraint would have refused
    scores = torch.zeros((1, len(PIECES)))
    assert torch.equal(constraint(torch.tensor([broken]), scores), scores)
    later = torch.zeros((1, len(PIECES)))           # and it stays off for the rest of that generation
    assert torch.equal(constraint(torch.tensor([broken + [ID["}"]]]), later), later)
    assert "stopped=True" in constraint.summary()


def test_ids_beyond_the_table_are_written_only_outside_the_plan():
    assert len(PIECES) + 1 in left_open(rule(), vocab=len(PIECES) + 2)
    assert len(PIECES) + 1 not in left_open(rule(), "{", vocab=len(PIECES) + 2)


def test_only_a_routing_plan_generation_is_constrained():
    assert plan_constraint(TABLE) is None
    with routing_plan(NAMES):
        first = plan_constraint(TABLE)
        assert isinstance(first, RoutingPlanConstraint) and first.one_read is False
        assert plan_constraint(None) is None
        assert plan_constraint(lambda: None) is None
    with routing_plan(NAMES, one_read=True):
        assert plan_constraint(lambda: TABLE).one_read is True
    with routing_plan(()):
        assert plan_constraint(TABLE).names == frozenset()   # closers still match; nothing can be cut
    assert plan_constraint(TABLE) is None
    assert module.current_plan() is None
