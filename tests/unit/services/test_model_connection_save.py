"""Saving a model connection (owner report 4 Dec 2026: three OpenCode saves were refused with "Extension request
rejected. Check fields, resource ownership, admission and endpoint access.", and three repeated saves of the same
connection were each stored again).

A refused save names the field and the fix with a stable model_* code; saving the same connection again (same name,
backend, model and endpoint) updates the stored one instead of adding a duplicate."""
import asyncio
from types import SimpleNamespace

import pytest

from services.extensions.service import ModelConnectionError, command, extension_store

SETTINGS = SimpleNamespace(model_profiles={})
OPENROUTER = {"name": "OpenRouter Direct", "backend": "http", "model": "openrouter/free",
              "url": "https://openrouter.ai/api/v1", "api_key": "test-openrouter-key-123456"}


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTENSION_STORAGE_ROOT", str(tmp_path / "extensions"))
    extension_store.cache_clear()
    yield extension_store()
    extension_store.cache_clear()


def save(payload, owner="alice"):
    return asyncio.run(command(owner, "model", payload, SETTINGS))


def refusal(payload):
    with pytest.raises(ModelConnectionError) as caught:
        save(payload)
    return caught.value.public_detail()


def test_a_harness_model_without_provider_names_the_field_and_an_example():
    detail = refusal({"name": "OpenCode", "backend": "opencode", "model": "iceman-contributor-free",
                      "api_key": "test-key-123456"})
    assert detail["code"] == "model_harness_identifier"
    assert detail["field"] == "model"
    assert "provider/model" in detail["message"] and "openrouter/openrouter/free" in detail["message"]
    assert extension_store().list("alice") == []


def test_each_refusal_names_its_field_and_never_repeats_the_key():
    cases = [
        ({"name": "", "backend": "http", "model": "m", "url": "https://openrouter.ai/api/v1", "api_key": "k-123"},
         "model_name_required", "name"),
        ({"name": "X", "backend": "smtp", "model": "m", "api_key": "k-123"}, "model_backend", "backend"),
        ({**OPENROUTER, "url": "https://user:pw@openrouter.ai/api/v1"}, "model_endpoint", "url"),
        ({**OPENROUTER, "url": "https://unlisted.example/v1"}, "model_endpoint_origin", "url"),
        ({**OPENROUTER, "api_key": ""}, "model_api_key_required", "api_key"),
    ]
    for payload, code, field in cases:
        detail = refusal(payload)
        assert (detail["code"], detail["field"]) == (code, field), payload
        assert "k-123" not in detail["message"] and "pw@" not in detail["message"]


def test_saving_the_same_connection_again_updates_it_instead_of_adding_a_copy():
    first = save(OPENROUTER)
    again = save({**OPENROUTER, "api_key": "test-openrouter-key-654321", "answer_max_tokens": 256})
    assert again["id"] == first["id"]
    models = [row for row in extension_store().list("alice") if row["kind"] == "model"]
    assert len(models) == 1
    assert models[0]["answer_max_tokens"] == 256
    stored = extension_store().get("alice", first["id"], secret=True)
    assert stored["api_key"] == "test-openrouter-key-654321"


def test_a_refused_save_again_leaves_the_stored_connection_and_key_untouched():
    first = save(OPENROUTER)
    assert refusal({**OPENROUTER, "api_key": ""})["code"] == "model_api_key_required"
    models = [row for row in extension_store().list("alice") if row["kind"] == "model"]
    assert [row["id"] for row in models] == [first["id"]]
    assert extension_store().get("alice", first["id"], secret=True)["api_key"] == OPENROUTER["api_key"]


def test_a_keyless_local_endpoint_saved_again_is_still_one_connection(monkeypatch):
    monkeypatch.setenv("EXTENSION_ALLOWED_ORIGINS", "http://127.0.0.1:8099")
    local = {"name": "Local", "backend": "http", "model": "local-model", "url": "http://127.0.0.1:8099/v1",
             "api_key": ""}
    first = save(local)
    again = save(local)
    assert again["id"] == first["id"] and again["credential_configured"] is False
    assert len([row for row in extension_store().list("alice") if row["kind"] == "model"]) == 1


def test_a_different_model_or_another_owner_is_a_new_connection():
    first = save(OPENROUTER)
    other_model = save({**OPENROUTER, "model": "openrouter/auto"})
    other_owner = save(OPENROUTER, owner="bob")
    assert len({first["id"], other_model["id"], other_owner["id"]}) == 3
