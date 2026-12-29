"""An unexpected error never shows its own text in a chat (contract audit, 29 Dec 2026, D3).

Such a text can hold a file path, an address or another internal of this machine. It goes to the server log; the chat
gets one fixed sentence, or words that were written for the user.
"""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from ldap3.core.exceptions import LDAPBindError, LDAPSocketOpenError, LDAPSocketReceiveError

from agent.approval_store import ApprovalStore
from agent.approvals import ApprovalManager
from api.app import failure_payload
from services.directory.access_mutations import LdapAccessMutationService
from services.directory.account_lifecycle import LdapAccountLifecycleService
from services.directory.ldap import LdapDirectoryService
from services.extensions import harness, transport
from services.extensions.admission import ProviderAdmissionError
from services.extensions.budget import ExternalInferenceBudgetError
from services.lua_adapters.runtime import LuaAdapterError
from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentDefinition, AgentTask
from subagents.core.orchestration.runtime import AgentRuntime
from subagents.core.tooling.gateway import ToolGateway

ROOT = Path(__file__).resolve().parents[3]
PRIVATE = "/home/service/private/key.pem at 192.0.2.7"
FIXED = "Janus stopped because of an unexpected error. The details are in the AI service log."


def hides_the_details(text):
    return not any(part in text for part in ("/home", "key.pem", "192.0.2.7", "Error(", "Errno"))


@pytest.mark.parametrize("error", [
    KeyError(PRIVATE), RuntimeError(PRIVATE), ValueError(PRIVATE), FileNotFoundError(2, "No such file", PRIVATE)])
def test_a_failed_job_says_one_fixed_sentence(error):
    payload = failure_payload(SimpleNamespace(attempt=1), error)
    assert payload["status"] == "failed" and payload["error"] == FIXED


@pytest.mark.parametrize("error, text", [
    (ExternalInferenceBudgetError("The newest request exceeds the input budget"), "The newest request exceeds the input budget"),
    (ProviderAdmissionError("provider_admission_queue_full"), "provider_admission_queue_full"),
    (LuaAdapterError("lua_adapter_time_limit"), "The Lua adapter exceeded its time limit.")])
def test_words_written_for_the_user_still_arrive(error, text):
    assert failure_payload(SimpleNamespace(attempt=1), error)["error"] == text


def test_a_connection_that_is_not_set_up_correctly_still_says_what_to_change(monkeypatch, tmp_path):
    monkeypatch.setenv("PI_BINARY", str(tmp_path / "missing"))
    for attempt, words in ((lambda: transport.validate_url("https://elsewhere.example/v1"), "EXTENSION_ALLOWED_ORIGINS"),
                           (lambda: harness.harness_binary("pi"), "not installed on the AI host")):
        with pytest.raises(ValueError) as caught:
            attempt()
        assert words in failure_payload(SimpleNamespace(attempt=1), caught.value)["error"]


class Broken:
    """A model, gateway or tool server that fails with a private text."""

    async def generate(self, **options):
        raise KeyError(PRIVATE)

    async def execute(self, **options):
        raise RuntimeError(PRIVATE)

    async def call_tool(self, *args, **options):
        raise RuntimeError(PRIVATE)


class Model:
    async def generate(self, **options):
        return '[{"name": "account_status", "arguments": {"user_id": "jdoe"}}]'


@pytest.mark.parametrize("inference, code, start", [
    (Broken(), "model_generation_error", "Worker model failed"), (Model(), "tool_gateway_exception", "Tool gateway failed")])
def test_a_failed_specialist_step_hides_the_details(capsys, inference, code, start):
    registry = AgentRegistry()
    registry.register_many(load_agent_directory(ROOT / "subagents/agents"))
    runtime = AgentRuntime(agent_registry=registry, inference=inference, tool_gateway=Broken())
    result = asyncio.run(runtime.run(AgentTask(task_id="task-1", agent_name="account-specialist", user_request="Is jdoe locked?")))
    assert result.outcome_code == code and result.error.startswith(start) and hides_the_details(result.error)
    assert PRIVATE in capsys.readouterr().out


def test_a_policy_that_breaks_hides_the_details(capsys):
    def policy(target):
        raise RuntimeError(PRIVATE)

    tool = {"risk": "high", "requires_approval": True, "grounded_arguments": ["target"],
            "parameters": {"target": {"type": "str"}}, "policy_resolver": policy}
    gateway = ToolGateway(tool_lookup=lambda name: tool if name == "bound_mutation" else None,
                          approval_creator=lambda *args, **options: pytest.fail("proposed"), mcp=Broken())
    agent = AgentDefinition(name="test-agent", description="test", tools=["bound_mutation"], model="test-model")
    result = asyncio.run(gateway.execute(agent=agent, user_input="Change alpha.", tool_name="bound_mutation",
                                         arguments={"target": "alpha"}))
    assert result["decision_code"] == "policy_evaluation_error" and hides_the_details(result["error"])
    assert PRIVATE in capsys.readouterr().out


class Tool:
    def __init__(self, status):
        self.status = status

    async def call_tool(self, *args, **options):
        return {"ok": self.status == "success", "status": self.status, "operation": "ticket_create"}


@pytest.mark.parametrize("mcp, broken_step, words", [
    (Broken(), None, "could not be confirmed"), (Tool("outcome_unknown"), "record_execution_result", "ambiguous remote outcome"),
    (Tool("success"), "mark_approved", "could not be persisted")])
def test_an_approved_change_whose_outcome_is_lost_hides_the_details(monkeypatch, tmp_path, capsys, mcp, broken_step, words):
    store = ApprovalStore(tmp_path / "approvals.db")
    store.initialize()
    manager = ApprovalManager(store=store, mcp=mcp, tool_lookup=lambda name: {"requires_approval": True, "risk": "medium"})
    approval = manager.create_approval("ticket_create", {"project_key": "KAN", "summary": "VPN login failure"}, risk="medium")

    def fail(*args, **options):
        raise OSError(PRIVATE)

    if broken_step:
        monkeypatch.setattr(store, broken_step, fail)
    result = asyncio.run(manager.approve_approval(approval["id"]))
    assert result["ok"] is False and words in " ".join(result["error"].split()) and hides_the_details(result["error"])
    assert PRIVATE in capsys.readouterr().out


UNREACHABLE = LDAPSocketOpenError("unable to open socket", [(LDAPSocketOpenError(PRIVATE), ("192.0.2.7", 636))])


class Directory(LdapDirectoryService):
    def __init__(self, error):  # no Settings, no directory and no .env
        self.error, self.access_groups = error, {"vpn": "CN=VPN,DC=example,DC=test"}

    def _connect(self):
        raise self.error

    _connect_write = _connect


def directory_errors(error):
    directory = Directory(error)
    access, lifecycle = LdapAccessMutationService(directory), LdapAccountLifecycleService(directory)
    yield directory.account_status("audit_user")["error"]
    yield directory.check_access("audit_user", "vpn")["error"]
    yield directory.unlock_user("audit_user")["error"]
    yield directory.account_search("audit")["error"]
    yield access.grant_access("audit_user", "vpn").error
    yield access.revoke_access("audit_user", "vpn").error
    yield lifecycle.disable_user("audit_user").error


@pytest.mark.parametrize("error, words", [
    (UNREACHABLE, "could not be reached"), (LDAPSocketReceiveError(PRIVATE), "could not be reached"),
    (LDAPBindError("automatic bind not successful - invalidCredentials"), "invalidCredentials"), (KeyError(PRIVATE), "AI service log")])
def test_a_directory_failure_says_why_without_its_address(error, words):
    for text in directory_errors(error):
        assert text.startswith("Active Directory") and words in text and hides_the_details(text), text


# Reviewed places where an exception's text goes somewhere other than a user's answer.
REVIEWED = {
    "api/app.py": "the outbox keeps a delivery failure for the operator",
    "api/ticket_queue.py": "only a refusal with a code of its own, whose text is written for the owner",
    "services/extensions/link_addresses.py": "raised to the HTTP client, which reports a failed connection",
    "services/knowledge/address_policy.py": "raised to the HTTP client, which reports a failed connection",
    "services/knowledge/self_learning.py": "the automation ledger",
    "services/mailbox.py": "only this adapter's own texts",
    "services/qa_user.py": "a plan-only measurement record",
    "subagents/llm/runtime/artifact_cache.py": "the model cache's log",
    "subagents/llm/runtime/observability.py": "the metrics log",
}
CATCH_ALL = {"Exception", "BaseException", "OSError"}


def shown(node, name):
    """Uses of a caught exception's text in a value; printing it, naming its type or chaining it is fine."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"print", "type", "isinstance"}:
        return
    for child in ast.iter_child_nodes(node):
        if isinstance(node, ast.Raise) and child is node.cause:
            continue
        text_of = isinstance(node, ast.FormattedValue) or (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"str", "repr"})
        if text_of and isinstance(child, ast.Name) and child.id == name:
            yield child.lineno
        yield from shown(child, name)


def test_no_catch_all_handler_puts_an_exceptions_text_into_a_value():
    found = []
    for folder in ("agent", "api", "mcp_server", "services", "subagents", "tools"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            place = path.relative_to(ROOT).as_posix()
            if place in REVIEWED:
                continue
            for handler in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(handler, ast.ExceptHandler) and handler.name and handler.type is not None:
                    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
                    if CATCH_ALL & {ast.unparse(kind) for kind in kinds}:
                        found += [f"{place}:{line}" for statement in handler.body for line in shown(statement, handler.name)]
    assert found == []
