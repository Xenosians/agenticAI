"""One failure has one name on every kind of connection (contract audit, 29 Dec 2026, D2 and D5).

The name decides whether a request is sent again and whether its step may run on the local model, so an outage must not
be called something else only because another adapter met it. The same cases run against all four adapters.
"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from services.extensions import harness
from services.extensions.diagnostics import ExternalProviderError, HarnessFailure, classify_external_failure
from services.extensions.retry import retryable
from services.extensions.transport import remote_generate
from subagents.llm.runtime.inference import UNREACHABLE

KEY = "private-test-credential"
ADAPTERS = ["chat", "messages", "pi", "opencode"]
MESSAGES = [{"role": "user", "content": "Is the router up?"}]
_REAL_CLIENT = httpx.AsyncClient


def over_http(monkeypatch, url, model, answer):
    def handler(request):
        # The Messages adapter asks for the model's limits first; an outage there does not block the request.
        return answer if request.method == "POST" else httpx.Response(500)

    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda *args, **options: _REAL_CLIENT(*args, **{**options, "transport": httpx.MockTransport(handler)}))
    return asyncio.run(remote_generate({"backend": "http", "url": url, "model": model, "api_key": KEY}, MESSAGES, 128))


def chat(monkeypatch, answer):
    return over_http(monkeypatch, "https://api.groq.com/openai/v1", "openai/gpt-oss-20b", answer)


def program(monkeypatch, tmp_path, kind, *events):
    """The pi or opencode program, answering with these events."""
    monkeypatch.setattr(harness, "harness_binary", lambda _: tmp_path / kind)
    monkeypatch.setattr(harness, "_resolve_node_runtime", lambda: tmp_path / "node")

    async def spawn(*args, **options):
        reader = asyncio.StreamReader()
        reader.feed_data(b"".join(json.dumps(event).encode() + b"\n" for event in events))
        reader.feed_eof()

        async def nothing():
            return 0

        return SimpleNamespace(stdin=SimpleNamespace(write=lambda _: None, drain=nothing, close=lambda: None),
                               stdout=reader, returncode=0, wait=nothing)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    return asyncio.run(harness.harness_generate({"backend": kind, "model": "groq/example", "api_key": KEY}, MESSAGES, 128))


def fail(monkeypatch, tmp_path, adapter, status):
    """One provider's HTTP error, in the words each adapter really receives it in."""
    said = {"error": {"message": f"upstream said no {KEY}"}}
    with pytest.raises((ExternalProviderError, HarnessFailure)) as caught:
        if adapter == "chat":
            chat(monkeypatch, httpx.Response(status, json=said))
        elif adapter == "messages":
            over_http(monkeypatch, "https://api.anthropic.com", "claude-sonnet-5-5", httpx.Response(status, json=said))
        elif adapter == "pi":
            program(monkeypatch, tmp_path, "pi", {"type": "message_end", "message": {
                "role": "assistant", "stopReason": "error", "errorMessage": f"{status}: {json.dumps(said)}", "content": []}})
        else:
            program(monkeypatch, tmp_path, "opencode", {"type": "error", "error": {"name": "APIError", "data": {
                "message": f"upstream said no {KEY}", "statusCode": status, "isRetryable": True,
                "responseHeaders": {"keep-alive": "timeout=5"}}}})
    return caught.value


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("status, category", [
    (401, "provider_authentication_failed"), (402, "provider_billing_required"), (403, "provider_permission_denied"),
    (404, "provider_model_unavailable"), (408, "provider_timeout"), (413, "provider_request_too_large"),
    (429, "provider_rate_limited"), (500, "provider_unavailable"), (502, "provider_unavailable"),
    (503, "provider_unavailable"), (504, "provider_timeout"), (529, "provider_overloaded")])
def test_a_status_has_the_same_name_on_every_adapter(monkeypatch, tmp_path, capsys, adapter, status, category):
    error = fail(monkeypatch, tmp_path, adapter, status)
    assert error.category == category and category in str(error)
    assert KEY not in str(error) + capsys.readouterr().out


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("status", [500, 502, 503, 529])
def test_a_short_outage_is_sent_again_and_may_use_the_local_model(monkeypatch, tmp_path, adapter, status):
    error = fail(monkeypatch, tmp_path, adapter, status)
    assert retryable(error) and error.category in UNREACHABLE


@pytest.mark.parametrize("text, status, category", [
    # A gateway wraps another provider's refusal in its own server error (both seen live, 14-28 Dec 2026).
    ('[claude] [429]: {"error":{"type":"rate_limit_error","message":"exceed your account\'s rate limit"}}', 503,
     "provider_rate_limited"),
    ('[claude] [401]: {"error":{"type":"authentication_error","message":"OAuth access token has expired."}}', 503,
     "provider_authentication_failed"),
    # A used-up account answers like a rate limit, but sending the request again cannot help.
    ('{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}', 429, "provider_billing_required"),
    ("upstream connect error: connection timeout", 503, "provider_unavailable"),
    # Programs that fail print the provider's answer as text, without a status of their own.
    ('{"type":"message_end","message":{"errorMessage":"503 status code (no body)"}}', None, "provider_unavailable"),
    ('{"type":"error","error":{"data":{"statusCode":529}}}', None, "provider_overloaded"),
    ("Provider finish_reason: content_filter", None, "provider_refused"),
    ("The operation timed out", None, "provider_timeout"), ("read 503 bytes", None, "provider_error")])
def test_exact_words_come_before_the_status_and_hints_after_it(text, status, category):
    assert classify_external_failure(text, status_code=status) == category


def completion(reason, text="The router is", **choice):
    given = {} if reason == "left out" else {"finish_reason": reason}
    return httpx.Response(200, json={"choices": [{"message": {"content": text}, **given, **choice}]})


@pytest.mark.parametrize("reason", ["stop", "eos", "eos_token", "end_turn", "stop_sequence", None, "", "left out"])
def test_a_finished_answer_is_accepted_however_the_provider_spells_it(monkeypatch, reason):
    assert chat(monkeypatch, completion(reason)) == "The router is"


@pytest.mark.parametrize("reason, category", [
    ("length", "provider_output_truncated"), ("model_length", "provider_output_truncated"),
    ("content_filter", "provider_refused"), ("tool_calls", "provider_unexpected_tool_use"),
    ("function_call", "provider_unexpected_tool_use"), ("insufficient_system_resource", "provider_overloaded"),
    ("error", "provider_unavailable"), ("aborted", "provider_incomplete_turn"), ("something_new", "provider_incomplete_turn")])
def test_an_unfinished_answer_is_refused_even_when_it_holds_text(monkeypatch, reason, category):
    with pytest.raises(ExternalProviderError) as caught:
        chat(monkeypatch, completion(reason))
    assert caught.value.category == category


@pytest.mark.parametrize("reason, category", [
    ("length", "provider_output_truncated"), ("content-filter", "provider_refused"),
    ("tool-calls", "provider_unexpected_tool_use"), ("error", "provider_unavailable")])
def test_opencode_reports_an_unfinished_answer_too(monkeypatch, tmp_path, reason, category):
    with pytest.raises(HarnessFailure) as caught:
        program(monkeypatch, tmp_path, "opencode", {"type": "text", "part": {"text": "The router is"}},
                {"type": "step_finish", "part": {"type": "step-finish", "reason": reason}})
    assert caught.value.category == category


@pytest.mark.parametrize("reason", ["stop", "other", "unknown", None])
def test_opencode_hides_an_unusual_reason_so_the_answer_stands(monkeypatch, tmp_path, reason):
    assert program(monkeypatch, tmp_path, "opencode", {"type": "text", "part": {"text": "The router is up."}},
                   {"type": "step_finish", "part": {"type": "step-finish", "reason": reason}}) == "The router is up."


@pytest.mark.parametrize("error, category, status", [
    ({"code": 502, "message": "Provider disconnected"}, "provider_unavailable", 502),
    ({"code": 429, "message": "Rate limit exceeded"}, "provider_rate_limited", 429),
    ({"code": "server_error", "message": "try later"}, "provider_unavailable", None)])
@pytest.mark.parametrize("place", ["body", "choice"])
def test_an_error_inside_a_successful_response_keeps_its_own_name(monkeypatch, capsys, error, category, status, place):
    # OpenRouter answers HTTP 200 once the model has started, and puts a later failure in the body.
    error = {**error, "message": f"{error['message']} {KEY}"}
    answer = httpx.Response(200, json={"error": error}) if place == "body" else completion("error", error=error)
    with pytest.raises(ExternalProviderError) as caught:
        chat(monkeypatch, answer)
    assert (caught.value.category, caught.value.status_code) == (category, status)
    assert KEY not in str(caught.value) + capsys.readouterr().out


def test_an_empty_error_field_is_not_a_failure(monkeypatch):
    assert chat(monkeypatch, completion("stop", error=None)) == "The router is"
