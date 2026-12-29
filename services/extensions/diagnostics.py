"""Secret-safe diagnostics for external inference.

Provider and harness diagnostics may be written to server logs, but credentials
must never become exception text, durable job payloads, frontend responses, or
provider-request payloads.

Model/provider output remains data, never authority.
"""

from __future__ import annotations

import re
from typing import Iterable


_REDACTION_PATTERNS: tuple[
    tuple[re.Pattern[str], str],
    ...
] = (
    (
        re.compile(
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"
        ),
        "Bearer [REDACTED]",
    ),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|password|secret|credential|authorization)"
            r"\s*[:=]\s*['\"]?[^,'\"\s}\]]{6,}"
        ),
        r"\1=[REDACTED]",
    ),
    (
        re.compile(
            r"\bsk-[A-Za-z0-9_-]{12,}\b"
        ),
        "[REDACTED_KEY]",
    ),
    (
        re.compile(
            r"\borg_[A-Za-z0-9_-]{8,}\b"
        ),
        "[REDACTED_ORG]",
    ),
    (
        re.compile(
            r"\breq_[A-Za-z0-9_-]{8,}\b"
        ),
        "[REDACTED_REQUEST]",
    ),
)


def sanitize_diagnostic(
    value: object,
    *,
    secrets: Iterable[str] = (),
    max_chars: int = 3000,
) -> str:
    text = str(value)

    for secret in secrets:
        if (
            isinstance(secret, str)
            and secret
        ):
            text = text.replace(
                secret,
                "[REDACTED]",
            )

    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(
            replacement,
            text,
        )

    text = text.replace(
        "\x00",
        "",
    )

    if len(text) > max_chars:
        text = (
            text[:max_chars]
            + "...[TRUNCATED]"
        )

    return text


# What a provider's HTTP status means, the same on every kind of connection. The name decides whether a request is sent
# again (retry.py) and whether its step may run on the local model (subagents/llm/runtime/inference.py).
_STATUS_FAILURES = {
    401: "provider_authentication_failed", 402: "provider_billing_required", 403: "provider_permission_denied",
    404: "provider_model_unavailable", 408: "provider_timeout", 413: "provider_request_too_large",
    429: "provider_rate_limited", 504: "provider_timeout", 529: "provider_overloaded",
}

# Failures as providers name them. They come before the status: a gateway wraps another provider's refusal in its own
# 503, and a used-up account answers 429. The first match counts.
_NAMED_FAILURES = tuple((re.compile(pattern, re.DOTALL), category) for pattern, category in (
    (r"insufficient_quota|billing_error|credit balance", "provider_billing_required"),
    (r"authentication_error|invalid_api_key", "provider_authentication_failed"),
    (r"permission_error", "provider_permission_denied"),
    (r"rate_limit_error", "provider_rate_limited"),
    (r"overloaded_error", "provider_overloaded"),
    (r"request_too_large", "provider_request_too_large"),
    (r"timeout_error", "provider_timeout"),
    (r"not_found_error|model_not_found", "provider_model_unavailable"),
    (r"tokens per minute|request too large|rate_limit_exceeded.*token|token.*rate_limit_exceeded",
     "provider_token_budget_exceeded"),
    (r"rate_limit_exceeded", "provider_rate_limited"),
))

# Loose words, read only when neither a name nor a status says what happened.
_HINTED_FAILURES = tuple((re.compile(pattern, re.DOTALL), category) for pattern, category in (
    (r"api_error|server_error", "provider_unavailable"),
    (r"rate limit|too many requests", "provider_rate_limited"),
    (r"unauthorized|forbidden|invalid api key|authentication", "provider_authentication_failed"),
    (r"model not found|unknown model|model.*does not exist|does not exist.*model", "provider_model_unavailable"),
    (r"spend limit|usage limit", "provider_billing_required"),
    (r"content[_-]filter", "provider_refused"),
    (r"timeout|timed out", "provider_timeout"),
    (r"connection refused|connection failed|network|dns", "provider_connection_failed"),
    (r"invalid json|malformed", "provider_malformed_response"),
))

# How the pi and opencode programs print the provider's status inside their own output.
_PRINTED_STATUS = re.compile(
    r'"statuscode"\s*:\s*([45]\d\d)\b'
    r'|(?:stop_reason=\w+; |"errormessage"\s*:\s*")([45]\d\d)\b'
    r"|\b([45]\d\d)(?: status code\b|\)?:\s*\{)"
)


def _first_match(text: str, failures) -> str | None:
    return next((category for pattern, category in failures if pattern.search(text)), None)


def classify_external_failure(
    text: str,
    *,
    status_code: int | None = None,
) -> str:
    """The one name of a provider's failure, whichever adapter met it. The start of a long text is enough."""
    lower = text[:4000].lower()
    named = _first_match(lower, _NAMED_FAILURES)
    if named is not None:
        return named
    if status_code is None:
        printed = _PRINTED_STATUS.search(lower)
        status_code = int(next(filter(None, printed.groups()))) if printed else None
    if status_code in _STATUS_FAILURES:
        return _STATUS_FAILURES[status_code]
    if status_code is not None and 500 <= status_code <= 599:
        return "provider_unavailable"
    return _first_match(lower, _HINTED_FAILURES) or "provider_error"


# Why a model stopped writing. Servers spell a finished answer differently, and some leave the reason out.
_FINISHED = frozenset({"", "stop", "eos", "eos_token", "end_turn", "stop_sequence"})
_UNFINISHED = {
    "length": "provider_output_truncated", "max_tokens": "provider_output_truncated",
    "model_length": "provider_output_truncated", "content_filter": "provider_refused", "refusal": "provider_refused",
    "tool_calls": "provider_unexpected_tool_use", "function_call": "provider_unexpected_tool_use",
    "tool_use": "provider_unexpected_tool_use", "insufficient_system_resource": "provider_overloaded",
    "error": "provider_unavailable",
}


def finish_failure(reason: object, *, strict: bool = True) -> str | None:
    """The failure a finish reason stands for; None for a finished answer.

    An unknown reason counts as unfinished. With ``strict=False`` it is let through, for a program that reports every
    reason it does not know under one name.
    """
    name = str(reason or "").lower().replace("-", "_")
    if name in _FINISHED:
        return None
    return _UNFINISHED.get(name, "provider_incomplete_turn" if strict else None)


IN_THE_LOG = "The details are in the AI service log."


class PublicError(ValueError):
    """An error whose text was written for the user: it holds no secret, no path and no address."""


def _own_words(error: BaseException) -> str:
    return (getattr(error, "message", None) or str(error)) if isinstance(error, PublicError) else ""


def public_text(error: BaseException) -> str:
    """What a user may read about an error: the words written for them, else one fixed sentence. The caller logs it."""
    return _own_words(error) or f"Janus stopped because of an unexpected error. {IN_THE_LOG}"


def public_failure(what: str, error: BaseException) -> str:
    """``what`` failed, with the reason when the error has words for the user. The caller logs the error itself."""
    words = _own_words(error)
    return f"{what}: {words}" if words else f"{what}. {IN_THE_LOG}"


def system_reason(error: OSError) -> str:
    """The system's own words for a failed file or process call, without the path they usually come with."""
    return error.strerror or "the system refused it"


class ExternalProviderError(
    PublicError
):
    """Public exception with secret-free text."""

    def __init__(
        self,
        category: str,
        *,
        status_code: int | None = None,
    ):
        self.category = category
        self.status_code = status_code

        suffix = (
            f", HTTP {status_code}"
            if status_code is not None
            else ""
        )

        super().__init__(
            "External provider request failed "
            f"({category}{suffix})"
        )


class HarnessFailure(
    PublicError
):
    """Public harness exception with secret-free text."""

    def __init__(
        self,
        backend: str,
        provider: str,
        category: str,
        *,
        exit_code: int | None = None,
    ):
        self.backend = backend
        self.provider = provider
        self.category = category
        self.exit_code = exit_code

        exit_suffix = (
            f", exit={exit_code}"
            if exit_code is not None
            else ""
        )

        super().__init__(
            "External inference harness failed "
            f"(backend={backend}, "
            f"provider={provider}, "
            f"category={category}"
            f"{exit_suffix})"
        )


class LocalModelMissing(PublicError):
    """A step needs a model of this installation's own, and there is none. The text is written for the user."""
