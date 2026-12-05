"""Trusted calculators, slice 1 (owner decision 4 Dec 2026, 12:52; provisional reading 5 Dec 2026).

"Trusted calculators: code turns units, dates, sums and comparisons into exact values from your words and the tool
readings, and the answer states the figures it used. The model only decides what to compute."

Slice 1 answers a request that is *entirely* a calculation in a form this code fully understands, before routing:
arithmetic, "P% of X", "A as a percentage of B", data and time units, and calendar dates. It is exact (decimal
arithmetic, the calendar) and its answer shows the expression and every conversion factor it used. Anything it does
not fully understand returns None and the request goes the normal way, unchanged: a calculator that guesses would be
worse than the model (live 5 Dec: 141.8 s for "15% of 64 GB", and 87 days instead of 46 for a date span).

Deliberately refused (None): a comma or dot as a thousands separator (1,024 / 1.024 differ between locales),
numeric dates whose day/month order is unknown (05/12/2026), dates without a year, months and years as durations,
bits and bit rates, words the code does not know, and anything long or unbounded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext

MAX_REQUEST_CHARACTERS = 200
MAX_DIGITS = 15            # per number
MAX_EXPONENT = 64          # 2^64 at most
MAX_TOKENS = 40

_CONTEXT = Context(prec=50, rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True)
class Calculation:
    kind: str       # arithmetic | percentage_of | percentage | conversion | unit_arithmetic | date_span | date_shift
    value: str      # the result as shown
    answer: str     # the whole answer, figures and factors included


# ---- numbers -------------------------------------------------------------------------------------------------

_NUMBER = r"\d{1,15}(?:\.\d{1,15})?"


def _number(text: str) -> Decimal | None:
    if not re.fullmatch(_NUMBER, text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _shown(value: Decimal) -> str:
    """A result as people write it: thousands grouped, at most 6 decimals, trailing zeros dropped."""
    with localcontext(_CONTEXT):
        rounded = value.quantize(Decimal("0.000001"))
        text = f"{rounded:,f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _exact(value: Decimal) -> bool:
    with localcontext(_CONTEXT):
        return value == value.quantize(Decimal("0.000001"))


def _equals(value: Decimal) -> str:
    return ("= " if _exact(value) else "≈ ") + _shown(value)


# ---- units ---------------------------------------------------------------------------------------------------

# name -> (kind, size in the kind's base unit, the factor sentence's unit name)
_DATA = {"B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "PB": 10**15,
         "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40, "PiB": 2**50}
# Only these spellings are data units. "Mb", "Gb" and "mb" may be megabits or gigabits, so they are refused.
_DATA_FORMS = {name: name for name in _DATA} | {"kB": "KB", "byte": "B", "bytes": "B", "Byte": "B", "Bytes": "B"}
_TIME = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}
_TIME_ALIASES = {"s": "second", "sec": "second", "secs": "second", "seconds": "second", "second": "second",
                 "min": "minute", "mins": "minute", "minutes": "minute", "minute": "minute",
                 "h": "hour", "hr": "hour", "hrs": "hour", "hours": "hour", "hour": "hour",
                 "day": "day", "days": "day", "week": "week", "weeks": "week"}


def unit_of(word: str) -> tuple[str, str] | None:
    """(kind, canonical unit) for a data or time unit; bits (Mb, Gbit) are not units here."""
    if word in _DATA_FORMS:
        return "data", _DATA_FORMS[word]
    if word.lower() in _TIME_ALIASES:
        return "time", _TIME_ALIASES[word.lower()]
    return None


def _size(kind: str, unit: str) -> int:
    return _DATA[unit] if kind == "data" else _TIME[unit]


def unit_label(kind: str, unit: str, amount: Decimal) -> str:
    if kind == "data":
        return unit
    return unit if amount == 1 else unit + "s"


def factor_sentence(kind: str, first: str, second: str) -> str:
    """The conversion factor between two units, as stated in the answer."""
    if first == second:
        return ""
    big, small = (first, second) if _size(kind, first) >= _size(kind, second) else (second, first)
    ratio = Decimal(_size(kind, big)) / Decimal(_size(kind, small))
    if kind == "data" and (big.endswith("iB") != small.endswith("iB")) and small != "B":
        def bytes_of(unit: str) -> str:
            size = _DATA[unit]
            return f"2^{size.bit_length() - 1}" if unit.endswith("iB") else f"10^{len(str(size)) - 1}"
        return f"1 {big} = {bytes_of(big)} bytes, 1 {small} = {bytes_of(small)} bytes"
    return f"1 {big} = {_shown(ratio)} {unit_label(kind, small, ratio)}"


def convert(amount: Decimal, kind: str, source: str, target: str) -> Decimal:
    with localcontext(_CONTEXT):
        return amount * Decimal(_size(kind, source)) / Decimal(_size(kind, target))


# ---- dates ---------------------------------------------------------------------------------------------------

_MONTHS = {name: number for number, names in enumerate((
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
    ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"),
    ("november", "nov"), ("december", "dec")), start=1) for name in names}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DATE_FORMS = (
    (re.compile(rf"^(\d{{4}})-(\d{{1,2}})-(\d{{1,2}})$"), ("y", "m", "d")),
    (re.compile(rf"^{_DAY}\s+({_MONTH})\.?,?\s+(\d{{4}})$", re.IGNORECASE), ("d", "M", "y")),
    (re.compile(rf"^({_MONTH})\.?\s+{_DAY},?\s+(\d{{4}})$", re.IGNORECASE), ("M", "d", "y")),
)


def parse_date(text: str, today: date) -> tuple[date, str] | None:
    """(date, how it is shown) for an unambiguous date with a year, or today; else None."""
    text = text.strip().strip(",").strip()
    if text.lower() == "today":
        return today, f"today ({show_date(today)})"
    for pattern, order in _DATE_FORMS:
        match = pattern.match(text)
        if not match:
            continue
        parts = dict(zip(order, match.groups()))
        month = int(parts["m"]) if "m" in parts else _MONTHS[parts["M"].lower()]
        try:
            value = date(int(parts["y"]), month, int(parts["d"]))
        except ValueError:
            return None
        return value, show_date(value)
    return None


def show_date(value: date) -> str:
    return f"{value.day} {value.strftime('%B')} {value.year}"


# ---- arithmetic with numbers and quantities --------------------------------------------------------------------

class _Refused(Exception):
    """Not a calculation this code fully understands: the request goes the normal way."""


class _NoValue(Exception):
    """A division by zero: stated, never guessed."""


_WORD_OPERATORS = (("multiplied by", "*"), ("divided by", "/"), ("plus", "+"), ("minus", "-"), ("times", "*"),
                   ("x", "*"))
_CHAR_OPERATORS = {"+": "+", "-": "-", "*": "*", "×": "*", "/": "/", "÷": "/", "^": "^", "(": "(", ")": ")"}
_AMBIGUOUS_NUMBER = re.compile(r"[1-9]\d{0,2}\.\d{3}")   # 1.024 is 1024 in Indonesian notation
_SHOWN_OPERATOR = {"+": "+", "-": "-", "*": "×", "/": "÷"}


def _checked_number(literal: str) -> Decimal:
    if len(literal.replace(".", "")) > MAX_DIGITS or _AMBIGUOUS_NUMBER.fullmatch(literal):
        raise _Refused
    return Decimal(literal)


def _tokens(text: str) -> list[tuple]:
    tokens, position = [], 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        number = re.compile(r"\d+(?:\.\d+)?").match(text, position)
        if number:
            value = _checked_number(number.group())
            position = number.end()
            word = re.compile(r"\s*([A-Za-z]+)\b").match(text, position)
            found = unit_of(word.group(1)) if word else None
            if found:
                tokens.append(("quantity", value, *found))
                position = word.end()
            else:
                tokens.append(("number", value))
            continue
        for phrase, operator in _WORD_OPERATORS:
            word = re.compile(rf"{phrase}\b", re.IGNORECASE).match(text, position)
            if word:
                tokens.append(("op", operator))
                position = word.end()
                break
        else:
            character = text[position]
            if character == "*" and text.startswith("**", position):
                tokens.append(("op", "^"))
                position += 2
            elif character in _CHAR_OPERATORS:
                tokens.append(("op", _CHAR_OPERATORS[character]))
                position += 1
            else:
                raise _Refused
        if len(tokens) > MAX_TOKENS:
            raise _Refused
    return tokens


class _Parser:
    """Recursive descent over the tokens; each node is (shown text, amount in base units, kind, unit)."""

    def __init__(self, tokens: list[tuple]):
        self.tokens, self.position, self.units, self.operators = tokens, 0, [], 0

    def peek(self):
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take_operator(self, *operators: str) -> str | None:
        token = self.peek()
        if token and token[0] == "op" and token[1] in operators:
            self.position += 1
            return token[1]
        return None

    def parse(self):
        node = self.expression()
        if self.position != len(self.tokens) or self.operators == 0:
            raise _Refused
        return node

    def expression(self):
        node = self.term()
        while (operator := self.take_operator("+", "-")) is not None:
            node = self.combine(operator, node, self.term())
        return node

    def term(self):
        node = self.unary()
        while (operator := self.take_operator("*", "/")) is not None:
            node = self.combine(operator, node, self.unary())
        return node

    def unary(self):
        if self.take_operator("-") is not None:
            shown, amount, kind, unit = self.unary()
            return "-" + shown, -amount, kind, unit
        return self.power()

    def power(self):
        node = self.atom()
        if self.take_operator("^") is not None:
            node = self.combine("^", node, self.unary())
        return node

    def atom(self):
        token = self.peek()
        if token is None:
            raise _Refused
        self.position += 1
        if token[0] == "number":
            return _shown(token[1]), token[1], None, None
        if token[0] == "quantity":
            _, value, kind, unit = token
            self.units.append((kind, unit))
            with localcontext(_CONTEXT):
                return f"{_shown(value)} {unit_label(kind, unit, value)}", value * _size(kind, unit), kind, unit
        if token == ("op", "("):
            shown, amount, kind, unit = self.expression()
            if self.take_operator(")") is None:
                raise _Refused
            return f"({shown})", amount, kind, unit
        raise _Refused

    def combine(self, operator: str, left, right):
        self.operators += 1
        left_shown, a, left_kind, left_unit = left
        right_shown, b, right_kind, right_unit = right
        shown = f"{left_shown}^{right_shown}" if operator == "^" else \
            f"{left_shown} {_SHOWN_OPERATOR[operator]} {right_shown}"
        with localcontext(_CONTEXT):
            if operator in "+-":
                if left_kind != right_kind:
                    raise _Refused            # 64 GB + 2, 5 GB + 3 hours
                return shown, (a + b if operator == "+" else a - b), left_kind, left_unit or right_unit
            if operator == "*":
                if left_kind and right_kind:
                    raise _Refused            # GB × GB
                return shown, a * b, left_kind or right_kind, left_unit or right_unit
            if operator == "/":
                if right_kind:
                    raise _Refused            # ÷ a quantity
                if b == 0:
                    raise _NoValue(shown)
                return shown, a / b, left_kind, left_unit
            if left_kind or right_kind or b != b.to_integral_value() or abs(b) > MAX_EXPONENT:
                raise _Refused                # powers of plain numbers by small whole exponents only
            if a == 0 and b < 0:
                raise _NoValue(shown)
            return shown, a ** int(b), None, None


def _arithmetic(text: str) -> Calculation | None:
    if "," in text or re.search(r"\d\s*[/-]\d|\d[/-]\s*\d", text):   # 1,5  5/12/2026  101-102
        return None
    try:
        parser = _Parser(_tokens(text))
        shown, amount, kind, unit = parser.parse()
    except _NoValue as no_value:
        return Calculation("arithmetic", "no value", f"{no_value.args[0]} has no value: it divides by zero.")
    except (_Refused, InvalidOperation, OverflowError):
        return None
    if kind is None:
        if abs(amount) >= Decimal(10) ** 18:
            return None
        return Calculation("arithmetic", _shown(amount), f"{shown} {_equals(amount)}")
    with localcontext(_CONTEXT):
        value = amount / _size(kind, unit)
    if abs(value) >= Decimal(10) ** 18:
        return None
    factors = [factor_sentence(kind, unit, other) for other_kind, other in dict.fromkeys(parser.units)
               if other != unit]
    suffix = f" ({'; '.join(factors)})" if factors else ""
    result = f"{_shown(value)} {unit_label(kind, unit, value)}"
    return Calculation("unit_arithmetic", result, f"{shown} {'=' if _exact(value) else '≈'} {result}{suffix}")


# ---- percentages and conversions -------------------------------------------------------------------------------

_QUANTITY = rf"({_NUMBER})\s*([A-Za-z]+)?"


def _quantity(number: str, word: str | None) -> tuple[Decimal, tuple[str, str] | None] | None:
    try:
        value = _checked_number(number)
    except _Refused:
        return None
    if word is None:
        return value, None
    found = unit_of(word)
    return (value, found) if found else None


def _labelled(value: Decimal, unit: tuple[str, str] | None) -> str:
    return _shown(value) if unit is None else f"{_shown(value)} {unit_label(unit[0], unit[1], value)}"


def _percentage_of(text: str) -> Calculation | None:
    match = re.fullmatch(rf"({_NUMBER})\s*(?:%|percent)\s+of\s+{_QUANTITY}", text, re.IGNORECASE)
    if not match:
        return None
    parsed = _quantity(match.group(2), match.group(3))
    if parsed is None:
        return None
    percent, (base, unit) = Decimal(match.group(1)), parsed
    with localcontext(_CONTEXT):
        value = base * percent / 100
    result = _labelled(value, unit)
    return Calculation("percentage_of", result, f"{_shown(percent)}% of {_labelled(base, unit)} "
                       f"{'=' if _exact(value) else '≈'} {result} ({_shown(base)} × {_shown(percent)} ÷ 100)")


def _percentage(text: str) -> Calculation | None:
    forms = (rf"{_QUANTITY}\s+as\s+a\s+percentage\s+of\s+{_QUANTITY}",
             rf"{_QUANTITY}\s+is\s+what\s+(?:percent|percentage)\s+of\s+{_QUANTITY}")
    for form in forms:
        match = re.fullmatch(form, text, re.IGNORECASE)
        if match:
            part, whole = match.group(1, 2), match.group(3, 4)
            break
    else:
        match = re.fullmatch(rf"what\s+(?:percent|percentage)\s+of\s+{_QUANTITY}\s+is\s+{_QUANTITY}", text,
                             re.IGNORECASE)
        if not match:
            return None
        whole, part = match.group(1, 2), match.group(3, 4)
    first, second = _quantity(*part), _quantity(*whole)
    if first is None or second is None or (first[1] is None) != (second[1] is None):
        return None
    (a, a_unit), (b, b_unit) = first, second
    if a_unit and a_unit[0] != b_unit[0]:
        return None
    if b == 0:
        return Calculation("percentage", "no value", f"{_labelled(a, a_unit)} as a percentage of "
                           f"{_labelled(b, b_unit)} has no value: it divides by zero.")
    with localcontext(_CONTEXT):
        converted = convert(a, a_unit[0], a_unit[1], b_unit[1]) if a_unit else a
        value = converted / b * 100
    if a_unit and a_unit != b_unit:
        working = f"{_labelled(converted, b_unit)} ÷ {_labelled(b, b_unit)} × 100"
    else:
        working = f"{_shown(a)} ÷ {_shown(b)} × 100"
    return Calculation("percentage", f"{_shown(value)}%", f"{_labelled(a, a_unit)} is "
                       f"{'' if _exact(value) else '≈ '}{_shown(value)}% of {_labelled(b, b_unit)} ({working})")


def _conversion(text: str) -> Calculation | None:
    match = (re.fullmatch(rf"(?:convert\s+)?{_QUANTITY}\s+(?:to|in|into)\s+([A-Za-z]+)", text, re.IGNORECASE)
             or re.fullmatch(rf"how\s+many\s+([A-Za-z]+)\s+(?:is|are|in|are\s+in|is\s+in)\s+{_QUANTITY}", text,
                             re.IGNORECASE))
    if not match:
        return None
    if text.lower().startswith("how"):
        target_word, number, word = match.group(1), match.group(2), match.group(3)
    else:
        number, word, target_word = match.group(1), match.group(2), match.group(3)
    parsed, target = _quantity(number, word), unit_of(target_word)
    if parsed is None or parsed[1] is None or target is None or parsed[1][0] != target[0]:
        return None
    amount, (kind, source) = parsed
    value = convert(amount, kind, source, target[1])
    result = f"{_shown(value)} {unit_label(kind, target[1], value)}"
    factor = factor_sentence(kind, source, target[1])
    return Calculation("conversion", result, f"{_labelled(amount, (kind, source))} "
                       f"{'=' if _exact(value) else '≈'} {result}" + (f" ({factor})" if factor else ""))


# ---- dates ---------------------------------------------------------------------------------------------------

def _date_span(text: str, today: date) -> Calculation | None:
    match = (re.fullmatch(r"(?:how\s+many\s+)?(days|weeks)\s+(?:are\s+there\s+)?(?:from|between)\s+(.+?)\s+"
                          r"(?:to|and|until)\s+(.+)", text, re.IGNORECASE)
             or re.fullmatch(r"how\s+many\s+(days|weeks)\s+(?:are\s+there\s+)?(?:from\s+)?(?:between\s+)?(.+?)\s+"
                             r"(?:to|and|until)\s+(.+)", text, re.IGNORECASE))
    until = re.fullmatch(r"how\s+many\s+(days|weeks)\s+(?:are\s+there\s+)?(?:left\s+)?(?:until|till|to)\s+(.+)",
                         text, re.IGNORECASE)
    if match:
        unit, first, second = match.group(1).lower(), parse_date(match.group(2), today), \
            parse_date(match.group(3), today)
    elif until:
        unit, first, second = until.group(1).lower(), parse_date("today", today), parse_date(until.group(2), today)
    else:
        return None
    if first is None or second is None:
        return None
    days = (second[0] - first[0]).days
    if unit == "weeks":
        weeks, rest = divmod(abs(days), 7)
        sign = "-" if days < 0 else ""
        figure = f"{sign}{weeks} weeks" + (f" and {rest} days" if rest else "") + f" ({days} days)"
    else:
        figure = f"{days} days" if abs(days) != 1 else f"{days} day"
    earlier = " (the second date is earlier)" if days < 0 else ""
    return Calculation("date_span", figure, f"From {first[1]} to {second[1]} is {figure}{earlier}.")


def _date_shift(text: str, today: date) -> Calculation | None:
    match = re.fullmatch(r"(?:what\s+(?:date|day)\s+is\s+)?(\d{1,5})\s+(days|weeks)\s+(after|before|from)\s+(.+)",
                         text, re.IGNORECASE)
    if match:
        count, unit, direction = int(match.group(1)), match.group(2).lower(), match.group(3).lower()
        start = parse_date(match.group(4), today)
        if start is None:
            return None
        days = count * (7 if unit == "weeks" else 1) * (-1 if direction == "before" else 1)
        try:
            value = start[0] + timedelta(days=days)
        except OverflowError:
            return None
        shown = f"{value.strftime('%A')} {show_date(value)}"
        word = "before" if days < 0 else "after"
        return Calculation("date_shift", shown, f"{count} {unit} {word} {start[1]} is {shown}.")
    weekday = re.fullmatch(r"what\s+day\s+of\s+the\s+week\s+(?:is|was|will\s+be)\s+(.+)", text, re.IGNORECASE)
    if weekday:
        found = parse_date(weekday.group(1), today)
        if found is None:
            return None
        return Calculation("date_shift", found[0].strftime("%A"), f"{found[1]} is a {found[0].strftime('%A')}.")
    return None


# ---- the entry point -----------------------------------------------------------------------------------------

_LEAD = re.compile(r"^(?:please\s+)?(?:(?:can|could)\s+you\s+)?(?:calculate|compute|work\s+out|what\s+is|what's|"
                   r"whats|how\s+much\s+is|tell\s+me)\s+", re.IGNORECASE)


def exact_calculation(request: str, *, today: date | None = None) -> Calculation | None:
    """The exact answer when the whole request is a calculation this code fully understands, else None."""
    if not isinstance(request, str):
        return None
    text = " ".join(request.split())
    if not text or len(text) > MAX_REQUEST_CHARACTERS:
        return None
    today = today or date.today()
    text = text.rstrip("?.! ").strip()
    for attempt in (_date_span, _date_shift):
        found = attempt(text, today)
        if found is not None:
            return found
    body = _LEAD.sub("", text, count=1)
    for attempt in (_percentage_of, _percentage, _conversion, _arithmetic):
        found = attempt(body)
        if found is not None:
            return found
    return None
