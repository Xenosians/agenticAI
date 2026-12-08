"""The ``janus`` command line (owner, 8 Dec 2026: one CLI over the authenticated API, so the SRS 2.0 approval gates
always apply). Every API command goes through Phoenix's public routes as a signed-in account (cookie + CSRF), sends
a change once and reads the server's state back; local commands delegate to the reviewed scripts. No network: a fake
HTTP client records each request."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import janus  # noqa: E402


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeClient:
    """Stands in for httpx.Client; answers by (method, path) and records every request."""

    def __init__(self, answers, **kwargs):
        self.answers, self.kwargs, self.requests, self.closed = answers, kwargs, [], False

    def _answer(self, method, path, **kwargs):
        self.requests.append((method, path, kwargs))
        answer = self.answers.get((method, path))
        if isinstance(answer, Exception):
            raise answer
        return answer or FakeResponse(404, {"error": "not_found"})

    def post(self, path, json=None, headers=None):
        return self._answer("POST", path, json=json, headers=headers or {})

    def get(self, path, params=None):
        return self._answer("GET", path, params=params)

    def close(self):
        self.closed = True


BOARD = {"owner": True, "paused": None, "recent": [], "schedule": []}
API = "http://janus.example.test"


def run(argv, answers, capsys, login=None):
    clients = []

    def factory(**kwargs):
        clients.append(FakeClient(answers, **kwargs))
        return clients[-1]

    def session(api, email, password):
        return janus.ApiSession(api, email, password, client_factory=factory)

    # A reserved documentation address: the fake client never sends anything anywhere.
    code = janus.main(["--api", API] + (["--login", str(login)] if login else []) + argv, session_factory=session)
    out, err = capsys.readouterr()
    return code, (json.loads(out) if out.strip() else None), err, clients


@pytest.fixture
def login(tmp_path):
    path = tmp_path / "login.env"
    path.write_text("JANUS_EMAIL=owner@example.org\nJANUS_PASSWORD=not-a-real-password\n", encoding="utf-8")
    return path


def signed_in(extra):
    answers = {("POST", "/api/v1/auth/login"): FakeResponse(200, {"csrf_token": "csrf-1"}),
               ("POST", "/api/v1/auth/logout"): FakeResponse(200, {})}
    answers.update(extra)
    return answers


def test_models_list_reads_the_catalog_the_picker_shows_and_filters_like_it(capsys, login):
    rows = [{"name": "profiles/hub-main", "kind": "model", "base": None, "group": "profiles", "loadable": True},
            {"name": "runs/networking/n1", "kind": "adapter", "base": "Qwen2.5-0.5B", "group": "runs",
             "loadable": False}]
    code, out, _err, clients = run(["models", "list", "--loadable"],
                                   signed_in({("GET", "/api/v1/extensions"): FakeResponse(200, {"store_index": rows})}),
                                   capsys, login)
    assert code == 0 and out == {"count": 1, "models": [rows[0]]}
    code, out, _err, _ = run(["models", "list", "--query", "networking ADAPTER"],
                             signed_in({("GET", "/api/v1/extensions"): FakeResponse(200, {"store_index": rows})}),
                             capsys, login)
    assert [row["name"] for row in out["models"]] == ["runs/networking/n1"]
    # Signed in with the given account, signed out at the end; the base URL is the public API only.
    methods = [(method, path) for method, path, _ in clients[0].requests]
    assert methods == [("POST", "/api/v1/auth/login"), ("GET", "/api/v1/extensions"), ("POST", "/api/v1/auth/logout")]
    assert clients[0].requests[0][2]["json"] == {"email": "owner@example.org", "password": "not-a-real-password"}
    assert clients[0].kwargs["base_url"] == API and clients[0].closed


def test_a_pause_is_sent_once_with_the_csrf_token_and_the_board_is_read_back(capsys, login):
    answers = signed_in({("POST", "/api/v1/automation/pause"): FakeResponse(200, {"ok": True}),
                         ("GET", "/api/v1/automation"): FakeResponse(200, {**BOARD, "paused": {"reason": "trip"}})})
    code, out, _err, clients = run(["automation", "pause", "--reason", "trip"], answers, capsys, login)
    assert code == 0 and out["paused"] == {"reason": "trip"}
    sent = [(path, kwargs) for method, path, kwargs in clients[0].requests if path == "/api/v1/automation/pause"]
    assert len(sent) == 1
    assert sent[0][1]["json"] == {"reason": "trip"} and sent[0][1]["headers"] == {"x-csrf-token": "csrf-1"}


def test_a_lost_answer_is_reported_unconfirmed_and_never_resent(capsys, login):
    answers = signed_in({("POST", "/api/v1/automation/undo"): TimeoutError("read timed out")})
    code, out, err, clients = run(["automation", "undo", "ab12cd34ef56"], answers, capsys, login)
    assert code == 2 and out is None
    assert "unconfirmed" in err and "TimeoutError" in err
    assert sum(1 for _m, path, _k in clients[0].requests if path == "/api/v1/automation/undo") == 1
    assert clients[0].closed  # signed out even after the failure


def test_the_servers_refusal_is_passed_on_and_nothing_else_is_tried(capsys, login):
    answers = signed_in({("GET", "/api/v1/automation"): FakeResponse(403, {"error": "automation_owner_only"})})
    code, _out, err, clients = run(["automation", "board"], answers, capsys, login)
    assert code == 2 and "HTTP 403, automation_owner_only" in err
    assert [path for _m, path, _k in clients[0].requests] == [
        "/api/v1/auth/login", "/api/v1/automation", "/api/v1/auth/logout"]


def test_a_refused_sign_in_names_only_the_status_never_the_credentials(capsys, login):
    answers = {("POST", "/api/v1/auth/login"): FakeResponse(401, {"error": "invalid_credentials"})}
    code, _out, err, _clients = run(["train", "status"], answers, capsys, login)
    assert code == 2 and "sign-in refused (HTTP 401)" in err
    assert "not-a-real-password" not in err and "owner@example.org" not in err


def test_a_pause_without_a_reason_is_refused_before_anything_is_sent(capsys, login):
    answers = signed_in({})
    code, _out, err, clients = run(["automation", "pause", "--reason", "  "], answers, capsys, login)
    assert code == 2 and "needs a reason" in err
    assert all(path != "/api/v1/automation/pause" for _m, path, _k in clients[0].requests)


def test_no_credentials_is_a_plain_refusal(capsys, monkeypatch):
    for key in (*janus.EMAIL_KEYS, *janus.PASSWORD_KEYS):
        monkeypatch.delenv(key, raising=False)
    code, _out, err, clients = run(["automation", "board"], {}, capsys)
    assert code == 2 and "no credentials" in err and clients == []


def test_the_matrix_runs_proposals_only_through_the_reviewed_script(capsys, monkeypatch):
    calls = []

    class Done:
        returncode = 0

    monkeypatch.setattr(janus.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)) or Done())
    code, out, _err, clients = run(["matrix", "run", "/tmp/report.json", "--only", "ticket_get"], {}, capsys)
    assert code == 0 and out == {"exit_code": 0, "report": "/tmp/report.json"} and clients == []
    command = calls[0][0]
    assert command[2].endswith("scripts/tool_matrix.py") or command[2].endswith("scripts\\tool_matrix.py")
    assert "--proposals-only" in command and command[-2:] == ["--only", "ticket_get"]


def test_eval_cases_reads_a_specialists_held_out_cases(capsys):
    code, out, _err, _clients = run(["eval", "cases", "cli"], {}, capsys)
    assert code == 0 and out["specialist"] == "cli" and out["heldout_cases"] >= 1 and "cli_run" in out["tools"]
    code, _out, err, _ = run(["eval", "cases", "no-such-specialist"], {}, capsys)
    assert code == 2 and "no specialist config" in err


def test_the_cli_never_calls_the_ais_internal_routes_or_holds_its_token():
    source = (ROOT / "scripts" / "janus.py").read_text(encoding="utf-8")
    assert "/internal/" not in source and "INTERNAL_JOB_TOKEN" not in source and "x-internal-token" not in source
    # Approvals stay in the browser/API flow: the CLI has no approve command.
    assert "/approve" not in source
