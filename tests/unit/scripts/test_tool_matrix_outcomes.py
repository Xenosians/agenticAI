"""Acceptance completion must reflect executed, declared coverage."""
import json
from pathlib import Path

import pytest

from scripts import tool_matrix as matrix


CASE = ("read", "read_tool", "Read a fixture", None)


def test_the_live_tailnet_targets_are_loaded_from_a_private_validated_profile(tmp_path):
    path = tmp_path / "tool-matrix.json"
    path.write_text(json.dumps({"lab_tag": "tag:fixture-lab", "trainer_tag": "tag:fixture-worker",
                                "router": "fixture-router", "dns_ip": "10.250.0.1"}))
    path.chmod(0o600)
    assert matrix.load_tailnet_targets(path) == {
        "lab_tag": "tag:fixture-lab", "trainer_tag": "tag:fixture-worker",
        "router": "fixture-router", "dns_ip": "10.250.0.1"}
    assert matrix.load_tailnet_targets(tmp_path / "missing.json") is None


def test_live_tailnet_case_prompts_have_no_deployment_target_defaults():
    cases = {case[0]: case[2] for case in matrix.build_cases("10191234", "FIX")}
    assert "{tailnet_lab_tag}" in cases["network-tailnet-grant-add"]
    assert "{tailnet_router}" in cases["network-tailnet-device-set"]
    assert "{tailnet_dns_ip}" in cases["network-tailnet-dns-set"]


def test_cli_json_prompt_braces_survive_context_formatting():
    prompt = next(case[2] for case in matrix.build_cases("10191234", "FIX") if case[0] == "cli-run")
    assert prompt.format() == 'Use jq to get the name field from {"name": "matrix"}.'


def summary(verdict, *, tools=("read_tool",), full_scope=True):
    return matrix.acceptance_summary({"read": {"tool": "read_tool", "verdict": verdict}},
                                     [CASE], registered_tools=tools, full_scope=full_scope)


@pytest.mark.parametrize("verdict", ["blocked", "skipped", "plan_limited"])
def test_unexecuted_or_unavailable_cases_are_incomplete(verdict):
    result = summary(verdict)
    assert result["overall"] == "INCOMPLETE" and result["exit_code"] == 2
    assert result["all_registered_tools_passed"] is False


def test_only_nonempty_complete_success_can_exit_zero():
    result = summary("pass")
    assert result["overall"] == "PASS" and result["exit_code"] == 0
    assert result["all_registered_tools_passed"] is True
    empty = matrix.acceptance_summary({}, [], registered_tools=["read_tool"], full_scope=True)
    assert empty["exit_code"] == 2 and empty["all_registered_tools_passed"] is False


def test_failures_remain_failures():
    assert summary("fail")["exit_code"] == 1
    assert summary("fail")["overall"] == "FAIL"


def test_missing_invalid_or_wrong_tool_rows_do_not_pass():
    for rows in [{}, {"read": {"tool": "other", "verdict": "pass"}},
                 {"read": {"tool": "read_tool", "verdict": "not_a_verdict"}}]:
        result = matrix.acceptance_summary(rows, [CASE], registered_tools=["read_tool"], full_scope=True)
        assert result["exit_code"] == 2 and result["invalid_or_missing_cases"] == ["read"]


def test_full_scope_requires_all_registered_tools_while_selected_scope_is_honest():
    full = summary("pass", tools=["read_tool", "uncovered"])
    assert full["exit_code"] == 2 and full["tools_outside_selected_coverage"] == ["uncovered"]
    partial = summary("pass", tools=["read_tool", "uncovered"], full_scope=False)
    assert partial["exit_code"] == 0 and partial["selected_scope_passed"] is True
    assert partial["all_registered_tools_passed"] is False


def test_code_changes_during_a_run_invalidate_acceptance():
    result = matrix.acceptance_summary({"read": {"tool": "read_tool", "verdict": "pass"}},
                                     [CASE], registered_tools=["read_tool"], full_scope=True,
                                     source_unchanged=False)
    assert result["exit_code"] == 2 and result["overall"] == "INCOMPLETE"
    assert result["all_registered_tools_passed"] is False


def test_unknown_and_empty_selection_are_configuration_errors():
    with pytest.raises(ValueError, match="Unknown case"):
        matrix.select_matrix_cases([CASE], ["misspelled"])
    with pytest.raises(ValueError, match="at least one"):
        matrix.select_matrix_cases([], [])
    assert matrix.select_matrix_cases([CASE], []) == [CASE]


def test_resume_preserves_original_run_and_refuses_stale_or_legacy_evidence(tmp_path):
    path = tmp_path / "report.json"
    identity = {"ai": {"head": "fixture", "source_sha256": "first"}}
    original = matrix.load_matrix_report(path, resume=False, identity=identity, run="10191234", project="FIX")
    original["results"] = {"read": {"tool": "read_tool", "verdict": "pass"}}
    path.write_text(json.dumps(original))
    resumed = matrix.load_matrix_report(path, resume=True, identity=identity, run="10191235", project="FIX")
    assert resumed["run"] == "10191234" and resumed["results"] == original["results"]
    for change in [{"schema": "live-tool-matrix.v1"}, {"source_identity": {}}, {"project": "other"}]:
        path.write_text(json.dumps({**original, **change}))
        with pytest.raises(ValueError, match="matching source"):
            matrix.load_matrix_report(path, resume=True, identity=identity, run="10191235", project="FIX")


def test_existing_report_cannot_be_silently_overwritten_and_resume_requires_report(tmp_path):
    path = tmp_path / "report.json"
    with pytest.raises(ValueError, match="missing"):
        matrix.load_matrix_report(path, resume=True, identity={}, run="10191234", project="FIX")
    path.write_text("{}")
    with pytest.raises(ValueError, match="already exists"):
        matrix.load_matrix_report(path, resume=False, identity={}, run="10191234", project="FIX")


@pytest.mark.parametrize("selection", [[], ["does-not-exist"]])
def test_cli_rejects_invalid_scope_before_source_or_credential_access(tmp_path, monkeypatch, selection):
    def forbidden():
        raise AssertionError("Invalid scope must fail before source/credential inspection")
    monkeypatch.setattr(matrix, "source_identity", forbidden)
    monkeypatch.setattr(matrix.sys, "argv", ["tool_matrix", "--report", str(tmp_path / "new.json"),
                                          "--only", *selection])
    with pytest.raises(SystemExit) as result:
        matrix.main()
    assert result.value.code == 2
    assert not (tmp_path / "new.json").exists()


def test_report_cannot_accumulate_results_for_a_different_account():
    report = {}
    matrix.bind_principal(report, "first@example.invalid")
    matrix.bind_principal(report, "FIRST@example.invalid")
    with pytest.raises(ValueError, match="account changed"):
        matrix.bind_principal(report, "second@example.invalid")


def test_lost_submission_is_recorded_and_resume_never_creates_a_replacement(tmp_path, monkeypatch):
    calls = []
    class Client:
        def __init__(self, *args, **kwargs):
            pass
        def preflight(self):
            pass
        def login(self, *args):
            pass
        def create_chat(self, name):
            calls.append("chat")
            return "observed-chat"
        def create_job(self, **kwargs):
            calls.append("job")
            raise RuntimeError("Acknowledgement lost after dispatch")
        def close(self):
            pass
    monkeypatch.setattr(matrix, "BrowserPathClient", Client)
    monkeypatch.setattr(matrix, "source_identity", lambda: {"ai": {"head": "test-source"}})
    monkeypatch.setattr(matrix, "build_cases", lambda *args, **kwargs: [CASE])
    monkeypatch.setattr(matrix, "dotenv_values", lambda *args: {
        "ACCEPTANCE_EMAIL": "operator@example.invalid", "ACCEPTANCE_PASSWORD": "fixture-only"})
    monkeypatch.setattr(matrix, "discover_fixtures", lambda *args: None)
    monkeypatch.setattr(matrix, "atlassian_admin_configured", lambda: False)
    path = tmp_path / "report.json"
    args = ["tool_matrix", "--report", str(path), "--only", "read"]
    monkeypatch.setattr(matrix.sys, "argv", args)
    assert matrix.main() == 1
    saved = json.loads(path.read_text())
    assert saved["results"]["read"]["chat_id"] == "observed-chat"
    assert saved["results"]["read"]["verdict"] == "fail"
    monkeypatch.setattr(matrix.sys, "argv", [*args, "--resume"])
    assert matrix.main() == 1
    assert calls == ["chat", "job"]


def test_fixture_identity_is_stable_for_original_run():
    original = matrix.build_cases("10191234", "FIX")
    same = matrix.build_cases("10191234", "FIX")
    new = matrix.build_cases("10191235", "FIX")
    assert same == original and new != original
    assert len({row[0] for row in original}) == len(original)


def test_source_identity_detects_uncommitted_source_changes_without_collecting_env(tmp_path, monkeypatch):
    ai = tmp_path / "agenticaiPersonal" / "itsm-agent"
    repos = [ai, tmp_path / "agenticBackend" / "itsm_backend", tmp_path / "agenticFrontend"]
    for repo in repos:
        repo.mkdir(parents=True)
        (repo / "source.py").write_text("value = 1\n")
        (repo / ".env").write_text("not-collected")
    monkeypatch.setattr(matrix, "PROJECT_ROOT", ai)
    def git(args, **kwargs):
        return "same-head\n" if args[1] == "rev-parse" else b"source.py\0.env\0"
    monkeypatch.setattr(matrix.subprocess, "check_output", git)
    before = matrix.source_identity()
    (ai / ".env").write_text("different-private-value")
    assert matrix.source_identity() == before
    (ai / "source.py").write_text("value = 2\n")
    after = matrix.source_identity()
    assert after["ai"]["head"] == before["ai"]["head"]
    assert after["ai"]["source_sha256"] != before["ai"]["source_sha256"]


def metric(stage, adapter, *, role=None, outcome="success", repair_of=None, operation="generate"):
    return {"operation": operation, "stage": stage, "repair_of": repair_of, "adapter": adapter,
            "outcome": outcome, "role": role}


LOCAL = {"adapter": "local", "networking": {"adapter": "local"}}
OUTBOUND = {"adapter": "http", "networking": {"adapter": "local"}}


def test_a_case_proves_a_profile_only_when_its_steps_ran_on_that_profile():
    local_run = [metric("CONTROL_ROUTING", "local"), metric("SEMANTIC_ROUTING", "local"),
                 metric("SPECIALIST_REASONING", "local", role="jira-specialist"), metric("SYNTHESIS", "local")]
    assert matrix.inference_evidence(local_run, LOCAL) == {
        "adapters": ["local"],
        "stages": ["CONTROL_ROUTING", "SEMANTIC_ROUTING", "SPECIALIST_REASONING", "SYNTHESIS"]}
    # A read the routing contract fully determines has no specialist step (decision 11).
    determined = [metric("CONTROL_ROUTING", "local"), metric("SYNTHESIS", "local")]
    assert matrix.inference_evidence(determined, LOCAL)["adapters"] == ["local"]
    with pytest.raises(matrix.AcceptanceFailure, match="SPECIALIST_REASONING ran on http, not local"):
        matrix.inference_evidence([metric("SPECIALIST_REASONING", "http", role="jira-specialist")], LOCAL)
    with pytest.raises(matrix.AcceptanceFailure, match="SEMANTIC_ROUTING ran on local, not http"):
        matrix.inference_evidence([metric("SEMANTIC_ROUTING", "local"),
                                   metric("SPECIALIST_REASONING", "http")], OUTBOUND)
    # The networking specialist follows its own assignment; a repair counts as the step it repairs.
    # Host routing always runs on the local model, whatever the profile.
    networking = [metric("CONTROL_ROUTING", "local"), metric("SEMANTIC_ROUTING", "http"),
                  metric("REPAIR", "local", role="networking-specialist", repair_of="NETWORKING")]
    assert matrix.inference_evidence(networking, OUTBOUND)["adapters"] == ["http", "local"]
    # Failed steps, warm-ups and host routing prove nothing about the chosen profile.
    with pytest.raises(matrix.AcceptanceFailure, match="no step ran on the chosen profile"):
        matrix.inference_evidence([metric("SPECIALIST_REASONING", "http", outcome="error"),
                                   metric("SYNTHESIS", "http", operation="warm"),
                                   metric("CONTROL_ROUTING", "local")], OUTBOUND)


@pytest.mark.parametrize("profile", [["--model-id", "connection"], ["--adapter", "local", "--model-id", "connection"],
                                     ["--adapter", "http"], ["--networking", "local"]])
def test_an_incomplete_profile_is_refused_before_source_or_credential_access(tmp_path, monkeypatch, profile):
    def forbidden():
        raise AssertionError("An invalid profile must fail before source/credential inspection")
    monkeypatch.setattr(matrix, "source_identity", forbidden)
    monkeypatch.setattr(matrix.sys, "argv", ["tool_matrix", "--report", str(tmp_path / "new.json"), *profile])
    with pytest.raises(SystemExit) as result:
        matrix.main()
    assert result.value.code == 2
    assert not (tmp_path / "new.json").exists()


def test_every_case_runs_inside_the_chosen_profile_and_the_account_is_restored(tmp_path, monkeypatch):
    events, restoration = [], {"status": "restored"}
    fingerprint = {"schema": "acceptance-inference-profile.v1", "sha256": "fixture", "adapter": "local",
                   "networking": {"adapter": "local"}}

    class Scope:
        def __init__(self, client, *, adapter, model_id, networking):
            events.append(("scope", adapter, model_id, networking))
            self.fingerprint = fingerprint
            self.original = type("Snapshot", (), {"selected": {"model_id": "own", "dataset_id": None},
                                                  "roles": {}})()

        def __enter__(self):
            events.append("selected")
            return self

        def assert_unchanged(self):
            events.append("checked")
            return self.fingerprint

        def restore(self):
            events.append("restored")
            return restoration

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def preflight(self):
            pass

        def login(self, *args):
            pass

        def create_chat(self, name):
            return "observed-chat"

        def create_job(self, **kwargs):
            events.append("job")
            return {"job_id": "a" * 32}

        def wait_for_terminal(self, job_id, poll_seconds):
            return {"job_id": job_id, "status": "completed", "attempts": 1, "message": CASE[2],
                    "result": {"results": [{"proposed_tool": "read_tool",
                                            "tool_result": {"ok": True, "status": "success"}}]}}

        def get_history(self, chat_id):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(matrix, "AcceptanceProfileScope", Scope)
    monkeypatch.setattr(matrix, "BrowserPathClient", Client)
    monkeypatch.setattr(matrix, "job_inference_metrics", lambda client, job_id, attempt: [
        metric("CONTROL_ROUTING", "local"), metric("SPECIALIST_REASONING", "local", role="jira-specialist")])
    monkeypatch.setattr(matrix, "_assert_history_roundtrip", lambda *args, **kwargs: None)
    monkeypatch.setattr(matrix, "source_identity", lambda: {"ai": {"head": "test-source"}})
    monkeypatch.setattr(matrix, "build_cases", lambda *args, **kwargs: [CASE])
    monkeypatch.setattr(matrix, "dotenv_values", lambda *args: {
        "ACCEPTANCE_EMAIL": "operator@example.invalid", "ACCEPTANCE_PASSWORD": "fixture-only"})
    monkeypatch.setattr(matrix, "discover_fixtures", lambda *args: None)
    monkeypatch.setattr(matrix, "atlassian_admin_configured", lambda: False)
    path = tmp_path / "report.json"
    monkeypatch.setattr(matrix.sys, "argv", ["tool_matrix", "--report", str(path), "--only", "read",
                                             "--adapter", "local", "--networking", "local"])
    assert matrix.main() == 0
    assert events == [("scope", "local", None, "local"), "selected", "checked", "job", "restored"]
    saved = json.loads(path.read_text())
    assert saved["inference_profile"] == fingerprint
    assert saved["original_selection"] == {"selected": {"model_id": "own", "dataset_id": None}, "roles": {}}
    assert saved["inference_restoration"] == {"status": "restored"}
    assert saved["results"]["read"]["verdict"] == "pass"
    assert saved["results"]["read"]["inference"]["adapters"] == ["local"]

    # An account left on the test selection must never look like a clean run.
    restoration = {"status": "reconciliation_required"}
    monkeypatch.setattr(matrix.sys, "argv", ["tool_matrix", "--report", str(tmp_path / "second.json"),
                                             "--only", "read", "--adapter", "local", "--networking", "local"])
    assert matrix.main() == 1


def test_every_registered_tool_has_a_live_matrix_case():
    from mcp_server import register_capability_signatures
    from tools.registry import TOOLS

    register_capability_signatures()
    covered = {case[1] for case in matrix.build_cases("10191234", "FIX")}
    assert sorted(set(TOOLS) - covered) == []


def test_guest_change_cases_run_on_disposable_guests_and_leave_the_lab_guest_as_found():
    cases = [case for case in matrix.build_cases("10191234", "FIX") if case[1].startswith("proxmox_")]
    order = [case[0] for case in cases]
    tools = {case[0]: case[1] for case in cases}
    # A new container is created, cloned, backed up, restored, and every guest
    # the run made is deleted again; the lab guest only gets reversible changes.
    assert order.index("proxmox-guest-create") < order.index("proxmox-guest-clone") \
        < order.index("proxmox-backup-now") < order.index("proxmox-backup-restore") \
        < order.index("proxmox-delete-restored") < order.index("proxmox-delete-clone") \
        < order.index("proxmox-delete-created")
    for case_id in ("proxmox-delete-restored", "proxmox-delete-clone", "proxmox-delete-created"):
        assert tools[case_id] == "proxmox_guest_delete"
    prompts = {case[0]: case[2] for case in cases}
    assert "{proxmox_created_vmid}" in prompts["proxmox-delete-created"]
    assert "{proxmox_vmid}" not in prompts["proxmox-delete-created"]
    assert "{proxmox_vmid}" in prompts["proxmox-snapshot-rollback"]


def test_new_guests_are_asked_for_in_the_lab_pool_only_when_one_is_configured():
    # Live, 20 Nov 2026: the token may create guests only inside its pool (/pool/<pool>), so a
    # create without a pool was refused (HTTP 403); with no pool configured the prompts name none.
    pooled = {case[0]: case[2] for case in matrix.build_cases("10191234", "FIX", "janus")}
    plain = {case[0]: case[2] for case in matrix.build_cases("10191234", "FIX")}
    for case_id in ("proxmox-guest-create", "proxmox-guest-clone", "proxmox-backup-restore"):
        assert " in pool janus" in pooled[case_id]
        assert " in pool" not in plain[case_id]
    assert pooled["proxmox-guest-start"] == plain["proxmox-guest-start"]


def test_every_run_placeholder_in_a_prompt_is_filled_by_the_run_context():
    # Live, 20 Nov 2026: six guest-change prompts used {run} while the run's context never held it,
    # so they were skipped instead of run.
    source = Path(matrix.__file__).read_text(encoding="utf-8")
    assert 'context.setdefault("run", RUN)' in source
    uses_run = [case for case in matrix.build_cases("10191234", "FIX") if "{run}" in case[2]]
    assert uses_run, "the guest-change prompts name their disposable guests after the run"
    for case in uses_run:
        assert "10191234" in case[2].format(**{"run": "10191234", "proxmox_node": "n", "proxmox_vmid": "1",
                                               "proxmox_template": "t", "proxmox_disk_storage": "s",
                                               "proxmox_created_vmid": "2", "proxmox_backup_volume": "v",
                                               "tailnet_lab_tag": "tag:fixture-lab", "tailnet_trainer_tag": "tag:fixture-worker",
                                               "tailnet_router": "fixture-router", "tailnet_dns_ip": "10.250.0.1"})


def test_a_destructive_proposal_is_approved_with_the_name_it_shows():
    assert matrix.confirmation_for({"proposed_tool": {"tool": "proxmox_guest_delete", "arguments": {},
                                                      "confirmation_text": "lab-2"}}) == "lab-2"
    assert matrix.confirmation_for({"proposed_tool": {"tool": "proxmox_guest_start", "arguments": {}}}) is None
    assert matrix.confirmation_for({"proposed_tool": None}) is None


def test_every_tailnet_and_database_change_case_is_undone_in_the_same_run():
    # 20 Nov 2026: the new tailnet device/DNS/key tools and the database guest run live; each change
    # is followed by its undo so the tailnet and the cluster end as found.
    order = [case[0] for case in matrix.build_cases("10191234", "FIX")]
    for change, undo in (("network-tailnet-device-set", "network-tailnet-device-restore"),
                         ("network-tailnet-dns-set", "network-tailnet-dns-restore"),
                         ("proxmox-database-create", "proxmox-delete-database")):
        assert order.index(change) < order.index(undo), (change, undo)
    # 23 Nov 2026: the database create now starts the guest, and a running guest is never deleted;
    # the run stops it in between.
    stop = order.index("proxmox-database-stop")
    assert order.index("proxmox-database-create") < stop < order.index("proxmox-delete-database")
    prompts = {case[0]: case[2] for case in matrix.build_cases("10191234", "FIX")}
    assert "{proxmox_database_vmid}" in prompts["proxmox-database-stop"]
    # Only fixtures the run itself made are revoked or removed, never a named production device.
    assert "{tailnet_matrix_key}" in prompts["network-tailnet-key-revoke"]
    assert "{tailnet_matrix_device}" in prompts["network-tailnet-device-remove"]
    context = {}
    matrix.record_created("proxmox_database_create", {"ok": True, "vmid": 995}, context)
    assert context == {"proxmox_database_vmid": 995}


def test_the_device_removal_case_is_skipped_without_a_named_disposable_device(monkeypatch):
    monkeypatch.delenv("ACCEPTANCE_TAILNET_DEVICE", raising=False)
    monkeypatch.setattr(matrix, "mint_tailnet_matrix_key", lambda tag: {"tailnet_matrix_key": "kMATRIX1CNTRL"})
    context = {"other_ticket": "X", "ticket_priority": "P", "service_desk": "S", "request_type": "R",
               "tailnet_lab_tag": "tag:fixture-lab"}
    matrix.discover_fixtures(context)
    assert context["tailnet_matrix_key"] == "kMATRIX1CNTRL" and "tailnet_matrix_device" not in context
    with pytest.raises(KeyError):
        "Remove the tailnet device {tailnet_matrix_device} from our tailnet.".format(**context)


def test_the_matrix_key_comes_from_the_backend_client_and_is_never_kept(monkeypatch):
    # The matrix is its own process: it must read the client the running AI uses (the backend .env),
    # mint one single-use key for the configured lab tag, and keep only its id.
    seen = {}

    class Key:
        key_id, key = "kMATRIX2CNTRL", "tskey-auth-kMATRIX2CNTRL-secret"

    class Service:
        def create_enrolment_key(self, **asked):
            seen.update(asked)
            return Key()

        def close(self):
            seen["closed"] = True

    import services.tailnet as tailnet
    monkeypatch.setattr(matrix, "dotenv_values", lambda path: {
        "TAILSCALE_CLIENT_ID": "id", "TAILSCALE_CLIENT_SECRET": "secret", "OTHER": "x"}
        if str(path).endswith("itsm_backend/.env") else {})
    monkeypatch.setattr(tailnet, "build_tailnet_service",
                        lambda settings: Service() if settings.tailscale_client_id == "id" else None)
    assert matrix.mint_tailnet_matrix_key("tag:fixture-lab") == {"tailnet_matrix_key": "kMATRIX2CNTRL"}
    assert seen["tag"] == "tag:fixture-lab" and seen["expiry_seconds"] == 1800 and seen["closed"] is True
    monkeypatch.setattr(matrix, "dotenv_values", lambda path: {})
    assert matrix.mint_tailnet_matrix_key("tag:fixture-lab") == {}


def test_created_guests_are_remembered_for_their_cleanup_cases():
    context = {}
    matrix.record_created("proxmox_guest_create", {"ok": True, "new_vmid": None, "vmid": 993,
                                                   "name": "matrix-a"}, context)
    matrix.record_created("proxmox_guest_clone", {"ok": True, "new_vmid": 994, "new_name": "matrix-b"}, context)
    matrix.record_created("proxmox_backup_now", {"ok": True, "volume": "local:backup/vzdump-lxc-993-x.tar.zst"},
                          context)
    matrix.record_created("proxmox_backup_restore", {"ok": True, "new_vmid": 995, "new_name": "matrix-c"}, context)
    assert context == {"proxmox_created_vmid": 993, "proxmox_clone_vmid": 994,
                       "proxmox_backup_volume": "local:backup/vzdump-lxc-993-x.tar.zst",
                       "proxmox_restored_vmid": 995}


def test_a_provider_that_is_not_set_up_is_reported_as_such_not_as_a_failure():
    message = "Proxmox VE is not set up on this Janus host. Missing settings: PROXMOX_BASE_URL."
    # Phoenix keeps only the error text of a failed job (no per-step result), so
    # the verdict needs both: readiness says the family is unset, and the job
    # failed with that provider's own setup message.
    unset = {"proxmox": ["PROXMOX_BASE_URL"]}
    failed = {"status": "failed", "error": message}
    assert matrix.provider_not_configured("proxmox_nodes", failed, unset) == message
    # A configured family, another failure, or a pass is never "not configured".
    assert matrix.provider_not_configured("network_dhcp_leases", failed, unset) is None
    assert matrix.provider_not_configured("proxmox_nodes", {"status": "failed", "error": "Proxmox refused the read (HTTP 403)."},
                                          unset) is None
    assert matrix.provider_not_configured("proxmox_nodes", {"status": "completed", "result": {}}, unset) is None
    result = matrix.acceptance_summary({"read": {"tool": "read_tool", "verdict": "not_configured"}},
                                       [CASE], registered_tools=("read_tool",), full_scope=True)
    assert result["overall"] == "INCOMPLETE" and result["exit_code"] == 2
    assert result["not_configured"] == 1 and result["all_registered_tools_passed"] is False


def test_unset_provider_families_come_from_integration_readiness():
    rows = [{"id": "proxmox", "state": "not_configured", "missing": ["PROXMOX_BASE_URL"]},
            {"id": "openwrt", "state": "configured", "missing": []}]
    assert matrix.unset_provider_families(rows) == {"proxmox": ["PROXMOX_BASE_URL"]}


REJECT_CASE = ("change", "change_tool", "Change a fixture", "reject")
REJECTION = {"approval_id": "approval-1", "protocol_status": "processed", "execution_status": "rejected",
             "approval_status": "rejected", "replayed": False, "result": None,
             "error": "Action rejected by the user. No tool was executed."}


def _rejecting_client(record, decisions):
    proposal = {"tool": "change_tool", "arguments": {"node": "n"}, "approval_id": "approval-1"}
    base = {"job_id": "a" * 32, "user_id": "u-1", "chat_id": "observed-chat", "conversation_id": "c-1",
            "message": REJECT_CASE[2], "attempts": 1, "selected_agent": "specialist", "proposed_tool": proposal}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def preflight(self):
            pass

        def login(self, *args):
            pass

        def create_chat(self, name):
            return "observed-chat"

        def create_job(self, **kwargs):
            return {"job_id": "a" * 32}

        def wait_for_terminal(self, job_id, poll_seconds):
            if not decisions:
                return {**base, "status": "waiting_approval",
                        "result": {"results": [{"status": "approval_required", "tool_result": None}]}}
            return {**base, "status": "denied", "error": record["error"],
                    "result": {"answer": record["error"], "approval_execution": record,
                               "results": [{"status": "approval_required", "tool_result": None}]}}

        def reject_job(self, job_id):
            decisions.append("reject")
            return {}

        def approve_job(self, job_id, confirm_name=None):
            decisions.append("approve")

        def get_history(self, chat_id):
            return {}

        def close(self):
            pass

    return Client


@pytest.mark.parametrize("record, passes", [(REJECTION, True),
                                            ({**REJECTION, "result": {"ok": True, "status": "executed"}}, False),
                                            ({**REJECTION, "execution_status": "succeeded"}, False)])
def test_a_rejected_proposal_passes_only_on_its_rejection_record_with_nothing_run(tmp_path, monkeypatch,
                                                                                 record, passes):
    # Live, 1 Dec 2026: the image download was proposed and rejected exactly as asked, yet the case
    # failed on "no structured tool result" -- a rejected proposal never has one. Its evidence is the
    # rejection itself: the job ends denied, the decision is on record for this proposal, nothing ran.
    decisions = []
    monkeypatch.setattr(matrix, "BrowserPathClient", _rejecting_client(record, decisions))
    monkeypatch.setattr(matrix, "_assert_history_roundtrip", lambda *args, **kwargs: None)
    monkeypatch.setattr(matrix, "source_identity", lambda: {"ai": {"head": "test-source"}})
    monkeypatch.setattr(matrix, "build_cases", lambda *args, **kwargs: [REJECT_CASE])
    monkeypatch.setattr(matrix, "dotenv_values", lambda *args: {
        "ACCEPTANCE_EMAIL": "operator@example.invalid", "ACCEPTANCE_PASSWORD": "fixture-only"})
    monkeypatch.setattr(matrix, "discover_fixtures", lambda *args: None)
    monkeypatch.setattr(matrix, "atlassian_admin_configured", lambda: False)
    path = tmp_path / "report.json"
    monkeypatch.setattr(matrix.sys, "argv", ["tool_matrix", "--report", str(path), "--only", "change"])
    assert matrix.main() == (0 if passes else 1)
    row = json.loads(path.read_text())["results"]["change"]
    assert row["verdict"] == ("pass" if passes else "fail")
    assert decisions == ["reject"]


def test_the_vm_profile_cases_take_their_image_and_profile_from_the_runs_own_read():
    # Live, 1 Dec 2026: "Create a network-dash VM" was refused because its image was not stored yet,
    # and a stored image can never be proposed for download. The read case runs first and names an
    # image the node lacks (the smallest) and a profile whose image is stored.
    cases = matrix.build_cases("10191234", "FIX")
    order = [case[0] for case in cases]
    prompts = {case[0]: case[2] for case in cases}
    assert order.index("proxmox-vm-profiles") < order.index("proxmox-image-download") \
        < order.index("proxmox-vm-create")
    assert "{proxmox_unstored_image}" in prompts["proxmox-image-download"]
    assert "{proxmox_ready_profile}" in prompts["proxmox-vm-create"]
    read = {"ok": True, "status": "success", "data": {
        "images": [{"image": "fedora-cloud-45", "stored": False, "size_bytes": 600},
                   {"image": "ubuntu-26.04-cloud", "stored": False, "size_bytes": 800},
                   {"image": "opnsense-26.7", "stored": True, "size_bytes": 500},
                   {"image": "kali-2026.3-installer", "stored": False, "size_bytes": 5000}],
        "profiles": [{"profile": "ai-server", "image": "fedora-cloud-45"},
                     {"profile": "network-dash", "image": "opnsense-26.7"}]}}
    context = {}
    matrix.record_created("proxmox_vm_profiles", read, context)
    assert context == {"proxmox_unstored_image": "fedora-cloud-45", "proxmox_ready_profile": "network-dash"}
    # Nothing stored: no profile can be created; everything stored: nothing can be downloaded. Each
    # missing value leaves its case skipped, never pointed at something else.
    for image in read["data"]["images"]:
        image["stored"] = False
    matrix.record_created("proxmox_vm_profiles", read, context)
    assert context == {"proxmox_unstored_image": "opnsense-26.7"}
    for image in read["data"]["images"]:
        image["stored"] = True
    matrix.record_created("proxmox_vm_profiles", read, context)
    assert context == {"proxmox_ready_profile": "ai-server"}


def test_proposals_only_turns_every_approval_into_a_rejection_and_keeps_reads():
    """Owner, 5 Dec 2026: every tool proven through the product path within the standing limits — reads run, each
    change is proposed (the right tool on the approval card) and then rejected, so nothing changes."""
    cases = [("read", "read_tool", "Read", None), ("change", "change_tool", "Change", True),
             ("auto", "process_exec", "Run pwd", "auto"), ("already", "vm_tool", "Make a VM", "reject")]
    assert matrix.proposals_only(cases) == [
        ("read", "read_tool", "Read", None), ("change", "change_tool", "Change", "reject"),
        ("auto", "process_exec", "Run pwd", "auto-reject"), ("already", "vm_tool", "Make a VM", "reject")]


def test_auto_reject_runs_what_policy_allows_and_rejects_what_it_would_ask(tmp_path, monkeypatch):
    """Live, 5 Dec 2026: "Run pwd" is allowed without approval, so a proposals-only run that demanded an approval
    card for it failed a working tool. "auto" stays policy's call; only an approval it asks for is rejected."""
    assert matrix.decision_after_first("auto-reject", "completed") is None
    assert matrix.decision_after_first("auto-reject", "waiting_approval") == "reject"
    assert matrix.decision_after_first("auto", "waiting_approval") is True
    assert matrix.decision_after_first("auto", "completed") is None
    assert matrix.decision_after_first("reject", "completed") == "reject"
    assert matrix.decision_after_first(None, "completed") is None


def test_proposals_only_is_a_cli_flag(tmp_path, monkeypatch):
    seen = {}

    def stop(cases, requested):
        seen["approvals"] = [case[3] for case in cases]
        raise ValueError("stop here")

    monkeypatch.setattr(matrix, "select_matrix_cases", stop)
    monkeypatch.setattr(matrix.sys, "argv", ["tool_matrix", "--report", str(tmp_path / "r.json"),
                                          "--proposals-only"])
    with pytest.raises(SystemExit):
        matrix.main()
    assert seen["approvals"] and True not in seen["approvals"] and "auto" not in seen["approvals"]
    assert "auto-reject" in seen["approvals"]


def test_proposals_only_mints_no_tailnet_key(monkeypatch):
    """Minting an enrolment key is a real change outside the approval path; a proposals-only run names a fixture
    id in the revoke request instead (the proposal is rejected, so the id is never used)."""
    minted = []
    monkeypatch.setattr(matrix, "mint_tailnet_matrix_key", lambda tag: minted.append(1) or {"tailnet_matrix_key": "k"})
    monkeypatch.setattr(matrix, "jira_admin_client", lambda: (_ for _ in ()).throw(AssertionError("no Jira read")))
    context = {"other_ticket": "SUP-1", "ticket_priority": "Low", "service_desk": "SUP", "request_type": "Help"}
    matrix.discover_fixtures(context, False)
    assert minted == [] and context["tailnet_matrix_key"] == "kMATRIXPROPOSAL1"


def test_a_proposal_refused_for_a_fixture_an_earlier_rejection_never_made_is_not_a_tool_failure():
    """Live, 5 Dec 2026: in a proposals-only run the "create project MX0602" and "create branch" cases are rejected,
    so the later rename/delete/switch of that fixture is refused before an approval card ("not found", "does not
    exist"). The tool did its job: it checked the target first. Such a case is "fixture_absent", not a failure."""
    first = {"status": "denied", "error": "The requested Jira resource was not found or is not accessible."}
    assert matrix.fixture_absent_in_proposals_only("reject", first) is True
    branch = {"status": "denied", "error": "Local Git branch 'matrix-1' does not exist."}
    assert matrix.fixture_absent_in_proposals_only("reject", branch) is True
    # A proposal-only run deliberately does not create the prerequisite state for these later cases.
    for error in (
        "There is no grant tag:lab -> tag:lab : 22 in the policy.",
        "There is no key kMATRIXPROPOSAL1 on the tailnet.",
        "router already has that setting; nothing would change.",
        "Git commit requires at least one staged change.",
    ):
        assert matrix.fixture_absent_in_proposals_only("auto-reject", {"status": "denied", "error": error})
    # Only in proposals-only runs (the approve value is "reject"), only for a refusal before the card, and only for
    # a missing target: any other refusal or failure is still a failure.
    assert matrix.fixture_absent_in_proposals_only(True, first) is False
    assert matrix.fixture_absent_in_proposals_only("reject", {"status": "failed", "error": first["error"]}) is False
    assert matrix.fixture_absent_in_proposals_only(
        "reject", {"status": "denied", "error": "Policy refused the request."}) is False


def test_an_existing_ticket_fixture_comes_from_the_environment(monkeypatch):
    """A proposals-only run rejects ticket_create, so its ticket cases name an existing test ticket instead
    (ACCEPTANCE_TICKET, live: SUP-27, the owner-approved test ticket); a created ticket still wins."""
    monkeypatch.setenv("ACCEPTANCE_TICKET", "SUP-27")
    assert matrix.environment_fixtures()["ticket"] == "SUP-27"
    monkeypatch.delenv("ACCEPTANCE_TICKET")
    assert matrix.environment_fixtures().get("ticket") is None


def test_an_existing_ticket_reads_its_own_fixtures_and_never_links_to_itself(monkeypatch):
    """Live, 5 Dec 2026, proposals-only with ACCEPTANCE_TICKET=SUP-27: "other_ticket" was the project's newest
    issue, SUP-27 itself ("A Jira issue cannot be linked to itself"), and the transition/assign cases skipped
    because only a ticket the run creates read its status. The named ticket now gets the same read-only lookups."""
    calls = []

    class Response:
        def __init__(self, status, body):
            self.status_code, self._body = status, body

        def json(self):
            return self._body

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, path, json):
            calls.append(json["jql"])
            keys = [] if "key !=" not in json["jql"] else [{"key": "SUP-26", "fields": {}}]
            return Response(200, {"issues": [{"key": "SUP-27", "fields": {}}] if not keys else keys})

        def get(self, path):
            return Response(200, {"fields": {}})

    monkeypatch.setattr(matrix, "jira_admin_client", Client)
    monkeypatch.setattr(matrix, "available_status", lambda key: "In Progress" if key == "SUP-27" else None)
    monkeypatch.setattr(matrix, "mint_tailnet_matrix_key", lambda tag: {})
    context = {"ticket": "SUP-27", "service_desk": "SUP", "request_type": "Help"}
    matrix.discover_fixtures(context, False)
    assert context["other_ticket"] == "SUP-26"
    assert any('key != "SUP-27"' in jql for jql in calls)
    assert context["status"] == "In Progress"
