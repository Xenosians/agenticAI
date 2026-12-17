"""Generation-time format rules for the local hub's routing plan (owner decision 15 Dec 2026; live 16 Dec 2026).

The local hub writes its routing plan as free JSON. Two of its mistakes cost a repair generation that often fails too,
and trusted code knows the valid continuation while the plan is being written:

- **A closer of the wrong kind.** Of the QA user's stored plans that were not valid JSON (and not cut by storage), 42 of
  57 broke at a ``}`` where a ``]`` was due, or the reverse (``tmp/hermes/qa_closer_mismatch.py``); live, 15 first
  plans on 16 Dec were invalid JSON. Only the closer of the innermost open container is valid there, and a plan cannot
  end while a container or string is open. Every local compact plan generation gets this rule: exactly one valid
  continuation, so it cannot change what the plan says.
- **A read intent that still lists several capabilities in the repair.** ``"allowed_tools"`` must hold one capability.
  The repair after a refused plan is told which capabilities it listed and to keep the one that performs the request;
  when a read intent (``"effect":"read"`` written before the list) still lists more, the list ends after its first
  capability that trusted code disclosed (``one_read``). Not in the first generation: there the same cut turned one
  passing case into a wrong one in the plan-only evaluation of 16 Dec (``jdoe can't use VPN, why?``: the hub listed
  check_access before access_explain, and only the repair chose access_explain). Never for a change.

Nothing else is constrained. A capability name is never completed, replaced or chosen by this code (an undisclosed or
invented name is written as the model writes it and the contract refuses it, as before), and the semantic contract,
SemanticGuard, policy and approval check the plan exactly as before. The rules never make a plan valid by themselves.

They work on bytes: each token id maps to its byte piece (``Tekkenizer.id_to_byte_piece`` on the hub), so a token may
carry a key's end with the list's start (``":["``), a name's end with the list's closer (``"]``, ``"],"``, ``"]}``) or
any part of a name, and the scan is exact for any tokenization.

Only generations inside :func:`routing_plan` are constrained (the router opens it around its local compact plan
generation); the hub backend adds the processor through :func:`plan_constraint`. A batch, a missing byte table or a
token the rules did not allow leaves the generation unconstrained from there on, exactly as before.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Iterator, Sequence

if TYPE_CHECKING:
    import torch

_QUOTE, _BACKSLASH, _COLON, _COMMA = 0x22, 0x5C, 0x3A, 0x2C
_OBJECT, _ARRAY, _OBJECT_END, _ARRAY_END = 0x7B, 0x5B, 0x7D, 0x5D
_OPENER_OF = {_OBJECT_END: _OBJECT, _ARRAY_END: _ARRAY}
_WHITESPACE = frozenset(b" \t\r\n")
_STRUCTURAL = frozenset(b'"\\{}[]')
_LIST_KEY, _EFFECT_KEY = b"allowed_tools", b"effect"
_KEYS = (_LIST_KEY, _EFFECT_KEY)
_READ = b"read"
_LONGEST = 96   # a capability name or effect longer than this is never matched


@dataclass(frozen=True)
class PlanRules:
    """The rules of the routing plan being generated: the disclosed capability names and whether to cut reads."""

    names: frozenset[str]
    one_read: bool


_plan: ContextVar[PlanRules | None] = ContextVar("routing_plan", default=None)


@contextmanager
def routing_plan(names: Iterable[str] = (), *, one_read: bool = False) -> Iterator[None]:
    """Generate a routing plan in this scope: closers always match; with ``one_read`` a read intent lists one name."""
    token = _plan.set(PlanRules(frozenset(name for name in names if isinstance(name, str) and name), one_read))
    try:
        yield
    finally:
        _plan.reset(token)


def current_plan() -> PlanRules | None:
    """The rules of the routing plan being generated in this context, or None outside a plan generation."""
    return _plan.get()


class TokenTable:
    """Every token id's bytes, indexed once per tokenizer."""

    def __init__(self, pieces: Sequence[bytes]):
        import torch

        self.pieces = [bytes(piece) if isinstance(piece, (bytes, bytearray)) else b"" for piece in pieces]
        self.size = len(self.pieces)
        plain_ids: list[int] = []                               # no quote, escape or bracket
        text_ids: list[int] = []                                # no quote or escape (brackets in a string are text)
        self.structural: list[int] = []                         # a quote, escape or bracket
        self.quoting: list[int] = []                            # a quote or escape
        self.specials: list[int] = []                           # no bytes (end of sequence included)
        self.first: dict[int, list[int]] = {}                   # by first byte
        self.after_space: dict[int | None, list[int]] = {}      # whitespace-led, by first other byte (None: blank)
        for token_id, piece in enumerate(self.pieces):
            if not piece:
                self.specials.append(token_id)
                continue
            if _STRUCTURAL.isdisjoint(piece):
                plain_ids.append(token_id)
            else:
                self.structural.append(token_id)
            if b'"' in piece or b"\\" in piece:
                self.quoting.append(token_id)
            else:
                text_ids.append(token_id)
            self.first.setdefault(piece[0], []).append(token_id)
            if piece[0] in _WHITESPACE:
                rest = piece.lstrip(b" \t\r\n")
                self.after_space.setdefault(rest[0] if rest else None, []).append(token_id)
        self.plain = torch.zeros(self.size, dtype=torch.bool)
        self.plain[plain_ids] = True
        self.text = torch.zeros(self.size, dtype=torch.bool)
        self.text[text_ids] = True

    def leading(self, byte: int) -> list[int]:
        """The tokens whose first byte, or first byte after blanks, is ``byte``."""
        return [*self.first.get(byte, ()), *self.after_space.get(byte, ())]


class _Scan:
    """Where the generated plan is: open containers, the open string, governed keys and the list's first name."""

    __slots__ = ("stack", "effects", "want_key", "in_string", "escaped", "kind", "text", "awaiting", "colon",
                 "mode", "cut")

    def __init__(self):
        self.stack: tuple[int, ...] = ()               # open containers, innermost last
        self.effects: tuple[bytes | None, ...] = ()    # per open container: the effect written in that object
        self.want_key = False                          # the innermost object expects a key next
        self.in_string = False
        self.escaped = False
        self.kind = ""                                 # the open string: key, effect, name or value
        self.text: bytes | None = b""                  # its bytes while they may still matter, else None
        self.awaiting: bytes | None = None             # a governed key was written; its ':' and value come next
        self.colon = False                             # that key's ':' was written
        self.mode = "free"                             # free; list_first (governed list opened); after_name
        self.cut = False                               # this list ends after a disclosed first name

    def copy(self) -> "_Scan":
        other = _Scan.__new__(_Scan)
        for slot in _Scan.__slots__:
            setattr(other, slot, getattr(self, slot))
        return other

    def signature(self) -> tuple:
        return tuple(getattr(self, slot) for slot in _Scan.__slots__)

    def closed(self) -> bool:
        return self.mode == "free" and not self.stack and not self.in_string


def _string_step(scan: _Scan, byte: int, names: frozenset[bytes]) -> bool:
    if scan.escaped:
        scan.escaped = False
        return True
    if byte == _BACKSLASH:
        scan.escaped, scan.text = True, None
        return True
    if byte != _QUOTE:
        if scan.text is not None:
            text = scan.text + bytes((byte,))
            if len(text) > _LONGEST or (scan.kind == "key" and not any(key.startswith(text) for key in _KEYS)):
                text = None
            scan.text = text
        return True
    kind, text = scan.kind, scan.text
    scan.in_string, scan.kind, scan.text = False, "", b""
    if kind == "key":
        scan.want_key = False
        if text in _KEYS:
            scan.awaiting = text
    elif kind == "effect":
        scan.effects = scan.effects[:-1] + (text,)
    elif kind == "name":
        if scan.cut and text in names:
            scan.mode = "after_name"
        scan.cut = False
    return True


def _step(scan: _Scan, byte: int, names: frozenset[bytes], one_read: bool) -> bool:
    """Advance ``scan`` by one byte; False when the byte breaks a rule."""
    if scan.in_string:
        return _string_step(scan, byte, names)
    if byte in _WHITESPACE:
        return True
    if scan.mode == "after_name":         # one disclosed name in a read repair: only the list's end may follow
        if byte != _ARRAY_END:
            return False
        scan.mode = "free"
    elif scan.mode == "list_first":       # the governed list just opened: its first element
        scan.mode = "free"
        if byte == _QUOTE:
            scan.in_string, scan.escaped = True, False
            scan.kind, scan.text = ("name", b"") if scan.cut else ("value", None)
            return True
        scan.cut = False
    if scan.awaiting is not None:
        key, colon = scan.awaiting, scan.colon
        scan.awaiting, scan.colon = None, False
        if not colon and byte == _COLON:
            scan.awaiting, scan.colon = key, True
            return True
        if colon and key == _LIST_KEY and byte == _ARRAY:
            scan.cut = one_read and scan.effects[-1:] == (_READ,)
            scan.stack, scan.effects = scan.stack + (_ARRAY,), scan.effects + (None,)
            scan.want_key, scan.mode = False, "list_first"
            return True
        if colon and key == _EFFECT_KEY and byte == _QUOTE:
            scan.in_string, scan.escaped, scan.kind, scan.text = True, False, "effect", b""
            return True
    if byte == _QUOTE:
        is_key = bool(scan.stack) and scan.stack[-1] == _OBJECT and scan.want_key
        scan.in_string, scan.escaped = True, False
        scan.kind, scan.text = ("key", b"") if is_key else ("value", None)
        return True
    if byte in (_OBJECT, _ARRAY):
        scan.stack, scan.effects = scan.stack + (byte,), scan.effects + (None,)
        scan.want_key = byte == _OBJECT
        return True
    if byte in _OPENER_OF:
        if not scan.stack or scan.stack[-1] != _OPENER_OF[byte]:
            return False
        scan.stack, scan.effects = scan.stack[:-1], scan.effects[:-1]
        scan.want_key = False
        return True
    if byte == _COMMA and scan.stack and scan.stack[-1] == _OBJECT:
        scan.want_key = True
    return True


def _feed(scan: _Scan, piece: bytes, names: frozenset[bytes], one_read: bool) -> bool:
    return all(_step(scan, byte, names, one_read) for byte in piece)


class RoutingPlanConstraint:
    """A logits processor for one routing-plan generation (see the module docstring)."""

    def __init__(self, table: TokenTable, names: Iterable[str] = (), *, one_read: bool = False):
        self.table = table
        self.names = frozenset(name.encode("utf-8") for name in names if isinstance(name, str) and name)
        self.one_read = one_read
        self._prompt_length: int | None = None
        self._scan = _Scan()
        self._consumed = 0
        self._blocked: dict[tuple, torch.Tensor] = {}
        self._off = False
        self.steps = self.changed = 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self._off or input_ids.dim() != 2 or input_ids.shape[0] != 1:
            return scores   # the hub generates one plan; anything else is left as it is
        length = int(input_ids.shape[1])
        if self._prompt_length is None or length <= self._prompt_length:
            # A generation's first step sees only its prompt; a shorter or equal length is a new generation.
            self._prompt_length, self._consumed, self._scan = length, length, _Scan()
        for token_id in input_ids[0, self._consumed:].tolist():
            piece = self.table.pieces[token_id] if 0 <= token_id < self.table.size else b""
            if not _feed(self._scan, piece, self.names, self.one_read):
                self._off = True   # a token these rules did not allow: never guess what follows
                print("[PLAN_CONSTRAINT] stopped: an unexpected token", flush=True)
                return scores
        self._consumed = length
        blocked = self._blocked_for(self._scan, scores.shape[-1])
        self.steps += 1
        if bool(blocked[int(scores[0].argmax())]):
            self.changed += 1
        return scores.masked_fill(blocked.to(scores.device), float("-inf"))

    def summary(self) -> str:
        return (f"one_read={self.one_read} names={len(self.names)} steps={self.steps} changed={self.changed} "
                f"stopped={self._off}")

    def _blocked_for(self, scan: _Scan, vocab: int) -> torch.Tensor:
        """The tokens to block in this state, on the CPU; states repeat (every token inside a string), so cached."""
        key = (scan.signature(), vocab)
        blocked = self._blocked.get(key)
        if blocked is None:
            if len(self._blocked) >= 256:
                self._blocked.clear()
            blocked = ~self._allowed(scan, vocab)
            self._blocked[key] = blocked
        return blocked

    def _allowed(self, scan: _Scan, vocab: int) -> torch.Tensor:
        import torch

        table = self.table
        allowed = torch.zeros(vocab, dtype=torch.bool)
        limit = min(vocab, table.size)
        if scan.in_string:
            allowed[:limit] = table.text[:limit]    # no quote or escape: the string goes on, whatever it says
            candidates = table.quoting
        elif scan.mode == "after_name":
            candidates = [*table.leading(_ARRAY_END), *table.after_space.get(None, ())]
        else:
            allowed[:limit] = table.plain[:limit]   # no quote, escape or bracket: never breaks a rule here
            candidates = table.structural
        for token_id in candidates:
            if token_id < vocab and _feed(scan.copy(), table.pieces[token_id], self.names, self.one_read):
                allowed[token_id] = True
        if scan.closed():
            # Special tokens (and the end of the plan) only outside every container and string.
            allowed[[token_id for token_id in table.specials if token_id < vocab]] = True
            allowed[table.size:] = True
        return allowed


def plan_constraint(table) -> RoutingPlanConstraint | None:
    """A fresh constraint for the routing plan being generated in this context, or None (unconstrained).

    ``table`` is a :class:`TokenTable`, a callable that builds one (only for a routing plan generation), or None.
    """
    rules = current_plan()
    if rules is None:
        return None
    if callable(table):
        table = table()
    if table is None:
        return None
    return RoutingPlanConstraint(table, rules.names, one_read=rules.one_read)


# ============================================================
# SPECIALIST CALL SHAPE (17 Dec 2026)
# ============================================================

NO_REPEAT_NGRAM = 8
_REFUSAL_PREFIX = b"I can't do that"
_NAME_KEY_LIT = b'name"'
_ARGUMENTS_KEY_LIT = b'arguments"'
_JSON_ESCAPES = frozenset(b'"\\/bfnrt')
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
_REFUSAL_BANNED_BYTES = frozenset(b"[{\r\n")


class CallTokenTable(TokenTable):
    """Byte pieces plus the indices a specialist call constraint uses."""

    def __init__(self, pieces: Sequence[bytes]):
        import torch

        super().__init__(pieces)
        grouped: dict[bytes, list[int]] = {}
        json_text_ids: list[int] = []
        refusal_ids: list[int] = []
        quote_ids: list[int] = []
        ws_ids: list[int] = []
        for token_id, piece in enumerate(self.pieces):
            if not piece:
                continue
            grouped.setdefault(piece, []).append(token_id)
            if all(b >= 0x20 and b not in (_QUOTE, _BACKSLASH) for b in piece):
                json_text_ids.append(token_id)
            if _REFUSAL_BANNED_BYTES.isdisjoint(piece):
                refusal_ids.append(token_id)
            if b'"' in piece or b"\\" in piece:
                quote_ids.append(token_id)
            if all(b in _WHITESPACE for b in piece):
                ws_ids.append(token_id)
        self.piece_to_ids: dict[bytes, tuple[int, ...]] = {piece: tuple(ids) for piece, ids in grouped.items()}
        self._sorted_pieces = sorted(self.piece_to_ids)
        self._starts_cache: dict[bytes, tuple[int, ...]] = {}
        self.max_piece = max((len(piece) for piece in self.pieces), default=0)
        self.lengths = torch.tensor([len(piece) for piece in self.pieces], dtype=torch.long)
        self.json_text_ids = json_text_ids
        self.refusal_ids = refusal_ids
        self.quote_ids = quote_ids
        self.ws_ids = ws_ids
        self.json_text = torch.zeros(self.size, dtype=torch.bool)
        self.json_text[json_text_ids] = True
        self.refusal_text = torch.zeros(self.size, dtype=torch.bool)
        self.refusal_text[refusal_ids] = True
        self.ws_only = torch.zeros(self.size, dtype=torch.bool)
        self.ws_only[ws_ids] = True

    def starts_with(self, prefix: bytes) -> tuple[int, ...]:
        """The ids of every non-empty piece that starts with ``prefix`` (cached)."""
        from bisect import bisect_left

        cached = self._starts_cache.get(prefix)
        if cached is not None:
            return cached
        if not prefix:
            result = tuple(token_id for token_id, piece in enumerate(self.pieces) if piece)
        else:
            found: list[int] = []
            index = bisect_left(self._sorted_pieces, prefix)
            while index < len(self._sorted_pieces) and self._sorted_pieces[index].startswith(prefix):
                found.extend(self.piece_to_ids[self._sorted_pieces[index]])
                index += 1
            result = tuple(found)
        self._starts_cache[prefix] = result
        return result


@dataclass(frozen=True)
class ArgRule:
    name: bytes
    kind: str                             # str, int, bool or list_str
    enum: tuple[bytes, ...] = ()


@dataclass(frozen=True)
class ToolRule:
    name: bytes
    arguments: tuple[ArgRule, ...]


@dataclass(frozen=True)
class SpecialistRules:
    tools: tuple[ToolRule, ...]


def _valid_specialist_literal(value) -> bool:
    if not isinstance(value, str) or not value:
        return False
    for char in value:
        code = ord(char)
        if char in '"\\' or char.isspace() or code < 0x20 or code == 0x7F:
            return False
    return True


def _parse_specialist_rules(catalog) -> tuple[SpecialistRules | None, str | None]:
    if not isinstance(catalog, list):
        return None, "catalog_not_list"
    if not catalog:
        return None, "empty_catalog"
    tools: list[ToolRule] = []
    seen_names: set[str] = set()
    for entry in catalog:
        if not isinstance(entry, dict):
            return None, "tool_not_object"
        name = entry.get("name")
        if not _valid_specialist_literal(name):
            return None, "invalid_tool_name"
        if name in seen_names:
            return None, "duplicate_tool_name"
        seen_names.add(name)
        schema = entry.get("argument_schema")
        arguments: list[ArgRule] = []
        if schema is not None:
            if not isinstance(schema, dict):
                return None, "invalid_argument_schema"
            seen_keys: set[str] = set()
            for key, spec in schema.items():
                if not _valid_specialist_literal(key):
                    return None, "invalid_argument_name"
                if key in seen_keys:
                    return None, "duplicate_argument_name"
                seen_keys.add(key)
                if not isinstance(spec, dict):
                    return None, "invalid_argument_spec"
                kind = spec.get("type")
                if kind not in ("str", "int", "bool", "list[str]"):
                    return None, "unsupported_argument_type"
                enum: tuple[bytes, ...] = ()
                if "enum" in spec:
                    if kind != "str":
                        return None, "enum_on_non_string"
                    values = spec["enum"]
                    if not isinstance(values, list) or not values:
                        return None, "invalid_enum"
                    if any(not _valid_specialist_literal(value) for value in values):
                        return None, "invalid_enum_value"
                    enum = tuple(value.encode("utf-8") for value in values)
                arguments.append(ArgRule(key.encode("utf-8"), "list_str" if kind == "list[str]" else kind, enum))
        tools.append(ToolRule(name.encode("utf-8"), tuple(arguments)))
    return SpecialistRules(tuple(tools)), None


def specialist_rules(catalog) -> SpecialistRules | None:
    """The validated specialist call rules for a disclosed capability catalog, or None (malformed)."""
    if catalog is None:
        return None
    return _parse_specialist_rules(catalog)[0]


_specialist: ContextVar[SpecialistRules | None] = ContextVar("specialist_call", default=None)


@contextmanager
def specialist_call(catalog) -> Iterator[None]:
    """Constrain specialist generations in this scope to one canonical call or a refusal."""
    reason = None
    if catalog is None:
        rules = None
    else:
        rules, reason = _parse_specialist_rules(catalog)
        if rules is None:
            print(f"[SPECIALIST_CONSTRAINT] not used reason={reason}", flush=True)
    token = _specialist.set(rules)
    try:
        yield
    finally:
        _specialist.reset(token)


def current_specialist() -> SpecialistRules | None:
    """The specialist call rules of the current specialist generation, or None outside one."""
    return _specialist.get()


class _CallScan:
    """Where a specialist response is: its JSON call state or its refusal text."""

    __slots__ = ("phase", "lit_pos", "text", "escape", "refuse_len", "tool_index", "arg_index", "used",
                 "allow_close", "int_state")

    def __init__(self):
        self.phase = "start"
        self.lit_pos = 0
        self.text = b""
        self.escape = 0
        self.refuse_len = 0
        self.tool_index = -1
        self.arg_index = -1
        self.used: frozenset[int] = frozenset()
        self.allow_close = False
        self.int_state = ""

    def copy(self) -> "_CallScan":
        other = _CallScan.__new__(_CallScan)
        for slot in _CallScan.__slots__:
            setattr(other, slot, getattr(self, slot))
        return other

    def signature(self) -> tuple:
        return tuple(getattr(self, slot) for slot in _CallScan.__slots__)

    def accepting(self) -> bool:
        return self.phase in ("after_call", "refuse_text")


def _to_arg_after_value(scan: _CallScan) -> None:
    scan.phase = "arg_after_value"
    scan.text = b""
    scan.escape = 0
    scan.int_state = ""
    scan.arg_index = -1
    scan.lit_pos = 0
    scan.allow_close = False


def _arg_after_value_step(scan: _CallScan, byte: int, rules: SpecialistRules) -> bool:
    if byte in _WHITESPACE:
        return True
    if byte == _COMMA:
        tool = rules.tools[scan.tool_index]
        if len(scan.used) >= len(tool.arguments):
            return False
        scan.phase = "args_key_start"
        scan.allow_close = False
        scan.text = b""
        scan.lit_pos = 0
        return True
    if byte == _OBJECT_END:
        scan.phase = "after_args_object"
        scan.text = b""
        scan.lit_pos = 0
        scan.allow_close = False
        return True
    return False


def _args_key_start_step(scan: _CallScan, byte: int, rules: SpecialistRules) -> bool:
    if byte in _WHITESPACE:
        return True
    if byte == _OBJECT_END and scan.allow_close:
        scan.phase = "after_args_object"
        scan.allow_close = False
        return True
    if byte == _QUOTE:
        tool = rules.tools[scan.tool_index]
        if len(scan.used) >= len(tool.arguments):
            return False
        scan.phase = "arg_key_body"
        scan.text = b""
        scan.allow_close = False
        return True
    return False


def _string_byte(scan: _CallScan, byte: int) -> bool:
    if scan.escape == 0:
        if byte == _QUOTE:
            if scan.phase == "arg_str":
                _to_arg_after_value(scan)
            else:
                scan.phase = "list_after_item"
            return True
        if byte == _BACKSLASH:
            scan.escape = 1
            return True
        return byte >= 0x20
    if scan.escape == 1:
        if byte == 0x75:                 # u
            scan.escape = 2
            return True
        if byte in _JSON_ESCAPES:
            scan.escape = 0
            return True
        return False
    if 2 <= scan.escape <= 5:
        if byte not in _HEX_DIGITS:
            return False
        scan.escape = 0 if scan.escape == 5 else scan.escape + 1
        return True
    return False


def _int_byte(scan: _CallScan, byte: int, rules: SpecialistRules) -> bool:
    if scan.int_state == "minus":
        if 0x30 <= byte <= 0x39:
            scan.int_state = "zero" if byte == 0x30 else "digits"
            return True
        return False
    if scan.int_state == "zero":
        if byte in _WHITESPACE or byte in (_COMMA, _OBJECT_END):
            scan.phase = "arg_after_value"
            scan.int_state = ""
            scan.arg_index = -1
            return _arg_after_value_step(scan, byte, rules)
        return False
    if scan.int_state == "digits":
        if 0x30 <= byte <= 0x39:
            return True
        if byte in _WHITESPACE or byte in (_COMMA, _OBJECT_END):
            scan.phase = "arg_after_value"
            scan.int_state = ""
            scan.arg_index = -1
            return _arg_after_value_step(scan, byte, rules)
        return False
    return False


def _bool_byte(scan: _CallScan, byte: int) -> bool:
    new = scan.text + bytes((byte,))
    if not any(option.startswith(new) for option in (b"true", b"false")):
        return False
    if new in (b"true", b"false"):
        _to_arg_after_value(scan)
    else:
        scan.text = new
    return True


def _step_call(scan: _CallScan, byte: int, rules: SpecialistRules) -> bool:
    """Advance a specialist call scan by one byte; False when the byte breaks the shape."""
    phase = scan.phase
    if phase in ("arg_str", "list_str"):
        return _string_byte(scan, byte)
    if phase == "start":
        if byte in _WHITESPACE:
            return True
        if byte == _ARRAY:
            scan.phase = "open_array"
            return True
        if byte == 0x49:                 # I
            scan.phase = "refuse_prefix"
            scan.lit_pos = 1
            return True
        return False
    if phase == "refuse_prefix":
        if byte != _REFUSAL_PREFIX[scan.lit_pos]:
            return False
        scan.lit_pos += 1
        if scan.lit_pos == len(_REFUSAL_PREFIX):
            scan.phase = "refuse_text"
            scan.refuse_len = len(_REFUSAL_PREFIX)
            scan.lit_pos = 0
        return True
    if phase == "refuse_text":
        if scan.refuse_len >= 400 or byte in _REFUSAL_BANNED_BYTES:
            return False
        scan.refuse_len += 1
        return True
    if phase == "open_array":
        if byte in _WHITESPACE:
            return True
        if byte == _OBJECT:
            scan.phase = "call_start"
            return True
        return False
    if phase == "call_start":
        if byte in _WHITESPACE:
            return True
        if byte == _QUOTE:
            scan.phase = "name_key_body"
            scan.lit_pos = 0
            return True
        return False
    if phase in ("name_key_body", "arguments_key_body"):
        literal = _NAME_KEY_LIT if phase == "name_key_body" else _ARGUMENTS_KEY_LIT
        if byte != literal[scan.lit_pos]:
            return False
        scan.lit_pos += 1
        if scan.lit_pos == len(literal):
            scan.phase = "name_colon" if phase == "name_key_body" else "arguments_colon"
            scan.lit_pos = 0
        return True
    if phase == "name_colon":
        if byte in _WHITESPACE:
            return True
        if byte == _COLON:
            scan.phase = "tool_start"
            return True
        return False
    if phase == "tool_start":
        if byte in _WHITESPACE:
            return True
        if byte == _QUOTE:
            scan.phase = "tool_body"
            scan.text = b""
            return True
        return False
    if phase == "tool_body":
        if byte == _QUOTE:
            for index, tool in enumerate(rules.tools):
                if tool.name == scan.text:
                    scan.phase = "after_name"
                    scan.tool_index = index
                    scan.text = b""
                    scan.used = frozenset()
                    scan.arg_index = -1
                    return True
            return False
        new = scan.text + bytes((byte,))
        if not any(tool.name.startswith(new) for tool in rules.tools):
            return False
        scan.text = new
        return True
    if phase == "after_name":
        if byte in _WHITESPACE:
            return True
        if byte == _COMMA:
            scan.phase = "arguments_start"
            return True
        return False
    if phase == "arguments_start":
        if byte in _WHITESPACE:
            return True
        if byte == _QUOTE:
            scan.phase = "arguments_key_body"
            scan.lit_pos = 0
            return True
        return False
    if phase == "arguments_colon":
        if byte in _WHITESPACE:
            return True
        if byte == _COLON:
            scan.phase = "arguments_object_start"
            return True
        return False
    if phase == "arguments_object_start":
        if byte in _WHITESPACE:
            return True
        if byte == _OBJECT:
            scan.phase = "args_key_start"
            scan.allow_close = True
            scan.text = b""
            return True
        return False
    if phase == "args_key_start":
        return _args_key_start_step(scan, byte, rules)
    if phase == "arg_key_body":
        tool = rules.tools[scan.tool_index]
        if byte == _QUOTE:
            for index, arg in enumerate(tool.arguments):
                if index not in scan.used and arg.name == scan.text:
                    scan.used = scan.used | {index}
                    scan.arg_index = index
                    scan.phase = "arg_colon"
                    scan.text = b""
                    return True
            return False
        new = scan.text + bytes((byte,))
        if not any(index not in scan.used and arg.name.startswith(new) for index, arg in enumerate(tool.arguments)):
            return False
        scan.text = new
        return True
    if phase == "arg_colon":
        if byte in _WHITESPACE:
            return True
        if byte == _COLON:
            scan.phase = "arg_value_start"
            return True
        return False
    if phase == "arg_value_start":
        if byte in _WHITESPACE:
            return True
        arg = rules.tools[scan.tool_index].arguments[scan.arg_index]
        if arg.kind == "str":
            if byte != _QUOTE:
                return False
            if arg.enum:
                scan.phase = "enum_body"
                scan.text = b""
            else:
                scan.phase = "arg_str"
                scan.escape = 0
                scan.arg_index = -1
            return True
        if arg.kind == "int":
            if byte == 0x2D:
                scan.phase, scan.int_state, scan.arg_index = "int", "minus", -1
                return True
            if byte == 0x30:
                scan.phase, scan.int_state, scan.arg_index = "int", "zero", -1
                return True
            if 0x31 <= byte <= 0x39:
                scan.phase, scan.int_state, scan.arg_index = "int", "digits", -1
                return True
            return False
        if arg.kind == "bool":
            if byte not in (0x74, 0x66):     # t, f
                return False
            scan.phase = "bool"
            scan.text = b""
            scan.arg_index = -1
            return _bool_byte(scan, byte)
        if arg.kind == "list_str":
            if byte != _ARRAY:
                return False
            scan.phase = "list_start"
            scan.arg_index = -1
            return True
        return False
    if phase == "int":
        return _int_byte(scan, byte, rules)
    if phase == "bool":
        return _bool_byte(scan, byte)
    if phase == "enum_body":
        arg = rules.tools[scan.tool_index].arguments[scan.arg_index]
        if byte == _QUOTE:
            if scan.text not in arg.enum:
                return False
            _to_arg_after_value(scan)
            return True
        new = scan.text + bytes((byte,))
        if not any(value.startswith(new) for value in arg.enum):
            return False
        scan.text = new
        return True
    if phase == "list_start":
        if byte in _WHITESPACE:
            return True
        if byte == _ARRAY_END:
            _to_arg_after_value(scan)
            return True
        if byte == _QUOTE:
            scan.phase = "list_str"
            scan.escape = 0
            return True
        return False
    if phase == "list_after_item":
        if byte in _WHITESPACE:
            return True
        if byte == _COMMA:
            scan.phase = "list_after_comma"
            return True
        if byte == _ARRAY_END:
            _to_arg_after_value(scan)
            return True
        return False
    if phase == "list_after_comma":
        if byte in _WHITESPACE:
            return True
        if byte == _QUOTE:
            scan.phase = "list_str"
            scan.escape = 0
            return True
        return False
    if phase == "arg_after_value":
        return _arg_after_value_step(scan, byte, rules)
    if phase == "after_args_object":
        if byte in _WHITESPACE:
            return True
        if byte == _OBJECT_END:
            scan.phase = "after_call_object"
            return True
        return False
    if phase == "after_call_object":
        if byte in _WHITESPACE:
            return True
        if byte == _ARRAY_END:
            scan.phase = "after_call"
            return True
        return False
    if phase == "after_call":
        return byte in _WHITESPACE
    return False


def _feed_call(scan: _CallScan, piece: bytes, rules: SpecialistRules) -> bool:
    return all(_step_call(scan, byte, rules) for byte in piece)


def _prefix_candidates(table: CallTokenTable, remaining: bytes, ids: set[int]) -> None:
    for length in range(1, len(remaining) + 1):
        found = table.piece_to_ids.get(remaining[:length])
        if found:
            ids.update(found)
    ids.update(table.starts_with(remaining))


class SpecialistCallConstraint:
    """A logits processor for one specialist generation (see the module docstring)."""

    def __init__(self, table: CallTokenTable, rules: SpecialistRules):
        self.table = table
        self.rules = rules
        self._prompt_length: int | None = None
        self._consumed = 0
        self._scan = _CallScan()
        self._generated: list[int] = []
        self._blocked: dict[tuple, torch.Tensor] = {}
        self._off = False
        self.steps = self.changed = self.repeats = 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self._off or input_ids.dim() != 2 or input_ids.shape[0] != 1:
            return scores
        length = int(input_ids.shape[1])
        if self._prompt_length is None or length <= self._prompt_length:
            self._prompt_length, self._consumed = length, length
            self._scan = _CallScan()
            self._generated = []
        for token_id in input_ids[0, self._consumed:].tolist():
            piece = self.table.pieces[token_id] if 0 <= token_id < self.table.size else b""
            if not _feed_call(self._scan, piece, self.rules):
                self._off = True
                print("[SPECIALIST_CONSTRAINT] stopped: an unexpected token", flush=True)
                return scores
            self._generated.append(token_id)
        self._consumed = length
        vocab = int(scores.shape[-1])
        blocked = self._blocked_for(self._scan, vocab)
        repeat_ids = self._repeat_blocked(vocab)
        if repeat_ids:
            blocked = blocked.clone()
            for token_id in repeat_ids:
                if not bool(blocked[token_id]):
                    blocked[token_id] = True
                    self.repeats += 1
        self.steps += 1
        device_blocked = blocked.to(scores.device)
        row = scores[0]
        top = int(row.argmax())
        if bool(blocked[top]) and not bool(((row >= row[top]) & ~device_blocked).any()):
            self.changed += 1
        return scores.masked_fill(device_blocked, float("-inf"))

    def _repeat_blocked(self, vocab: int) -> set[int]:
        generated = self._generated
        size = NO_REPEAT_NGRAM
        if len(generated) < size - 1:
            return set()
        suffix = tuple(generated[-(size - 1):])
        blocked: set[int] = set()
        for index in range(0, len(generated) - size + 1):
            if tuple(generated[index:index + size - 1]) == suffix:
                token_id = generated[index + size - 1]
                if 0 <= token_id < vocab:
                    blocked.add(token_id)
        return blocked

    def summary(self) -> str:
        return (f"tools={len(self.rules.tools)} steps={self.steps} changed={self.changed} repeats={self.repeats} "
                f"stopped={self._off}")

    def _blocked_for(self, scan: _CallScan, vocab: int) -> torch.Tensor:
        key = (scan.signature(), vocab)
        blocked = self._blocked.get(key)
        if blocked is None:
            if len(self._blocked) >= 256:
                self._blocked.clear()
            blocked = ~self._allowed(scan, vocab)
            self._blocked[key] = blocked
        return blocked

    def _allowed(self, scan: _CallScan, vocab: int) -> torch.Tensor:
        import torch

        table, rules = self.table, self.rules
        allowed = torch.zeros(vocab, dtype=torch.bool)
        limit = min(vocab, table.size)
        phase = scan.phase
        if phase in ("arg_str", "list_str") and scan.escape == 0:
            allowed[:limit] = table.json_text[:limit]
            for token_id in table.quote_ids:
                if token_id < limit and _feed_call(scan.copy(), table.pieces[token_id], rules):
                    allowed[token_id] = True
            return allowed
        if phase == "refuse_text":
            remaining = 400 - scan.refuse_len
            if remaining >= table.max_piece:
                allowed[:limit] = table.refusal_text[:limit]
            elif remaining > 0:
                allowed[:limit] = table.refusal_text[:limit] & (table.lengths[:limit] <= remaining)
            for token_id in table.specials:
                if token_id < vocab:
                    allowed[token_id] = True
            if vocab > table.size:
                allowed[table.size:] = True
            return allowed
        if phase == "after_call":
            allowed[:limit] = table.ws_only[:limit]
            for token_id in table.specials:
                if token_id < vocab:
                    allowed[token_id] = True
            if vocab > table.size:
                allowed[table.size:] = True
            return allowed
        if phase in ("tool_body", "arg_key_body", "enum_body", "bool", "refuse_prefix",
                     "name_key_body", "arguments_key_body"):
            candidates = self._literal_candidates(scan)
        else:
            candidates = self._structural_candidates(scan)
        for token_id in candidates:
            if token_id < limit and _feed_call(scan.copy(), table.pieces[token_id], rules):
                allowed[token_id] = True
        return allowed

    def _literal_candidates(self, scan: _CallScan) -> set[int]:
        table, rules = self.table, self.rules
        ids: set[int] = set()
        phase = scan.phase
        if phase == "name_key_body":
            _prefix_candidates(table, _NAME_KEY_LIT[scan.lit_pos:], ids)
        elif phase == "arguments_key_body":
            _prefix_candidates(table, _ARGUMENTS_KEY_LIT[scan.lit_pos:], ids)
        elif phase == "refuse_prefix":
            _prefix_candidates(table, _REFUSAL_PREFIX[scan.lit_pos:], ids)
        elif phase == "tool_body":
            exact = False
            for tool in rules.tools:
                if tool.name.startswith(scan.text):
                    remaining = tool.name[len(scan.text):]
                    if remaining:
                        _prefix_candidates(table, remaining, ids)
                    else:
                        exact = True
            if exact:
                ids.update(table.starts_with(b'"'))
        elif phase == "arg_key_body":
            tool = rules.tools[scan.tool_index]
            exact = False
            for index, arg in enumerate(tool.arguments):
                if index in scan.used or not arg.name.startswith(scan.text):
                    continue
                remaining = arg.name[len(scan.text):]
                if remaining:
                    _prefix_candidates(table, remaining, ids)
                else:
                    exact = True
            if exact:
                ids.update(table.starts_with(b'"'))
        elif phase == "enum_body":
            arg = rules.tools[scan.tool_index].arguments[scan.arg_index]
            exact = False
            for value in arg.enum:
                if not value.startswith(scan.text):
                    continue
                remaining = value[len(scan.text):]
                if remaining:
                    _prefix_candidates(table, remaining, ids)
                else:
                    exact = True
            if exact:
                ids.update(table.starts_with(b'"'))
        elif phase == "bool":
            for option in (b"true", b"false"):
                if option.startswith(scan.text):
                    remaining = option[len(scan.text):]
                    if remaining:
                        _prefix_candidates(table, remaining, ids)
        return ids

    def _structural_candidates(self, scan: _CallScan) -> set[int]:
        table, rules = self.table, self.rules
        valid: list[int] = []
        ws_valid = False
        for byte in range(256):
            if _step_call(scan.copy(), byte, rules):
                if byte in _WHITESPACE:
                    ws_valid = True
                else:
                    valid.append(byte)
        ids: set[int] = set()
        for byte in valid:
            ids.update(table.first.get(byte, ()))
        if ws_valid:
            for byte in valid:
                ids.update(table.after_space.get(byte, ()))
            ids.update(table.after_space.get(None, ()))
        return ids


def specialist_constraint(table) -> SpecialistCallConstraint | None:
    """A fresh constraint for the specialist generation in this context, or None (unconstrained)."""
    rules = current_specialist()
    if rules is None:
        return None
    if callable(table):
        table = table()
    if table is None:
        return None
    return SpecialistCallConstraint(table, rules)


def hf_call_table(tokenizer) -> CallTokenTable:
    """Build a call constraint table from a ByteLevel Hugging Face tokenizer."""
    from subagents.llm.runtime.token_bytes import hf_byte_pieces

    return CallTokenTable(hf_byte_pieces(tokenizer))
