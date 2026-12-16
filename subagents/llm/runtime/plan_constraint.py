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
