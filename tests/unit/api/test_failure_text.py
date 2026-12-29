"""What a failed job says in the chat (contract audit, 29 Dec 2026, D3): text written for the user arrives as written,
without the Python class around it. Any other exception is replaced by one fixed sentence (test_private_error_text.py)."""
from types import SimpleNamespace

import pytest

from api.app import failure_payload
from services.extensions.diagnostics import ExternalProviderError, HarnessFailure, LocalModelMissing


@pytest.mark.parametrize("error", [
    LocalModelMissing("No AI model is connected yet."),
    ExternalProviderError("provider_authentication_failed", status_code=401),
    HarnessFailure("pi", "anthropic", "provider_timeout"),
])
def test_text_written_for_the_user_arrives_as_written(error):
    payload = failure_payload(SimpleNamespace(attempt=2), error)
    assert payload["status"] == "failed" and payload["attempt"] == 2
    assert payload["error"] == str(error) and type(error).__name__ not in payload["error"]
