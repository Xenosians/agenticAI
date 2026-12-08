"""``janus``: one command line for the owner's everyday operations (owner, 8 Dec 2026: "Wrap the scripts under one
unified ``janus`` CLI (models, automation, matrix, eval, train, backup) calling the authenticated API so SRS 2.0
approval gates are always enforced").

Every subcommand that reads or changes Janus goes through Phoenix's public API as a signed-in account, exactly like
the browser: the session cookie plus its CSRF token, so the server's checks (owner-only routes, approvals, typed
confirmations) apply unchanged. The CLI never calls the AI's internal routes, never holds the internal job token and
never approves anything by itself: a change it requests waits for the same approval as one made in the browser.

    janus [--api URL] [--login FILE] <group> <command> [options]

    models list [--loadable] [--query WORDS]     the model store index the picker shows
    automation board                            what Janus did on its own and what runs next (owner only)
    automation pause --reason TEXT | resume     every automatic action (owner only)
    automation undo ACTION_ID                   one ledger action that carries an undo (owner only)
    matrix run REPORT [--only CASE ...]         the live tool matrix, proposals only (delegates to scripts/tool_matrix.py)
    eval cases SPECIALIST                       a specialist's held-out cases (local file read)
    train status                                the learning view the browser shows (runs and preflight state)
    backup now --dest DIR                       a verified state archive (delegates to scripts/backup_state.py)

Credentials come from a dotenv file (``JANUS_EMAIL``/``JANUS_PASSWORD``, or the acceptance names) or the environment;
they are sent only to the API's login route and never printed. Output is JSON on stdout; errors go to stderr with a
non-zero exit.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API = "http://127.0.0.1:4000"
EMAIL_KEYS = ("JANUS_EMAIL", "ACCEPTANCE_EMAIL")
PASSWORD_KEYS = ("JANUS_PASSWORD", "ACCEPTANCE_PASSWORD")


class CliError(Exception):
    """A refusal or failure the user reads; never carries a credential."""


# ---- credentials and the API session ------------------------------------------------------------------------------

def read_credentials(login_file: str | None, environ: dict[str, str] | None = None) -> tuple[str, str]:
    values: dict[str, str] = {}
    if login_file:
        from dotenv import dotenv_values

        path = Path(login_file)
        if not path.is_file():
            raise CliError(f"login file not found: {path}")
        values = {key: value for key, value in dotenv_values(path).items() if value}
    env = os.environ if environ is None else environ
    email = next((values.get(k) or env.get(k) for k in EMAIL_KEYS if values.get(k) or env.get(k)), None)
    password = next((values.get(k) or env.get(k) for k in PASSWORD_KEYS if values.get(k) or env.get(k)), None)
    if not email or not password:
        raise CliError("no credentials: pass --login FILE with JANUS_EMAIL/JANUS_PASSWORD, or set them in the environment")
    return email, password


class ApiSession:
    """One signed-in browser-equivalent session against Phoenix: cookie + CSRF token, signed out on close."""

    def __init__(self, api: str, email: str, password: str, *, client_factory: Callable[..., Any] | None = None):
        import httpx

        factory = client_factory or httpx.Client
        self.client = factory(base_url=api.rstrip("/"), timeout=120, trust_env=False)
        signed = self.client.post("/api/v1/auth/login", json={"email": email, "password": password})
        if signed.status_code != 200:
            self.client.close()
            raise CliError(f"sign-in refused (HTTP {signed.status_code})")
        self.csrf = (signed.json() or {}).get("csrf_token") or ""

    def get(self, path: str, **params: Any) -> Any:
        response = self.client.get(path, params={k: v for k, v in params.items() if v is not None} or None)
        return self._json(response, "GET", path)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        """One change request, sent once: an unanswered request is reported as unconfirmed, never repeated."""
        try:
            response = self.client.post(path, json=body, headers={"x-csrf-token": self.csrf})
        except Exception as exc:  # noqa: BLE001 - the server may have acted; say so instead of retrying
            raise CliError(f"POST {path} is unconfirmed: the server did not answer ({type(exc).__name__}); "
                           "read the state before trying again") from None
        return self._json(response, "POST", path)

    @staticmethod
    def _json(response: Any, method: str, path: str) -> Any:
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code >= 400:
            reason = body.get("error") if isinstance(body, dict) else None
            raise CliError(f"{method} {path} refused (HTTP {response.status_code}"
                           + (f", {reason}" if isinstance(reason, str) else "") + ")")
        return body

    def close(self) -> None:
        try:
            self.client.post("/api/v1/auth/logout", headers={"x-csrf-token": self.csrf})
        except Exception:  # noqa: BLE001 - the session expires by itself
            pass
        self.client.close()


# ---- commands over the API ----------------------------------------------------------------------------------------

def models_list(session: ApiSession, args: argparse.Namespace) -> Any:
    catalog = session.get("/api/v1/extensions")
    rows = list((catalog or {}).get("store_index") or [])
    if args.loadable:
        rows = [row for row in rows if row.get("loadable")]
    if args.query:
        words = [word.lower() for word in args.query.split()]
        rows = [row for row in rows
                if all(word in " ".join(str(row.get(k, "")) for k in ("name", "base", "kind", "group")).lower()
                       for word in words)]
    return {"count": len(rows), "models": rows}


def automation_board(session: ApiSession, _args: argparse.Namespace) -> Any:
    return session.get("/api/v1/automation")


def automation_pause(session: ApiSession, args: argparse.Namespace) -> Any:
    reason = (args.reason or "").strip()
    if not reason:
        raise CliError("a pause needs a reason (--reason)")
    session.post("/api/v1/automation/pause", {"reason": reason})
    return session.get("/api/v1/automation")          # read back what the server holds


def automation_resume(session: ApiSession, _args: argparse.Namespace) -> Any:
    session.post("/api/v1/automation/resume", {})
    return session.get("/api/v1/automation")


def automation_undo(session: ApiSession, args: argparse.Namespace) -> Any:
    session.post("/api/v1/automation/undo", {"action_id": args.action_id})
    return session.get("/api/v1/automation")


def train_status(session: ApiSession, _args: argparse.Namespace) -> Any:
    return {"learning": session.get("/api/v1/learning"), "runs": session.get("/api/v1/learning/runs")}


# ---- commands that run a reviewed script --------------------------------------------------------------------------

def _python() -> str:
    return sys.executable or "python3"


def matrix_run(args: argparse.Namespace) -> Any:
    """The live tool matrix through the browser path, proposals only: every change is proposed and then rejected."""
    command = [_python(), "-u", str(ROOT / "scripts" / "tool_matrix.py"), "--report", args.report, "--proposals-only"]
    if args.only:
        command += ["--only", *args.only]
    return {"exit_code": subprocess.run(command, cwd=ROOT, check=False).returncode, "report": args.report}


def backup_now(args: argparse.Namespace) -> Any:
    command = [_python(), str(ROOT / "scripts" / "backup_state.py"), "--dest", args.dest]
    return {"exit_code": subprocess.run(command, cwd=ROOT, check=False).returncode, "dest": args.dest}


def eval_cases(args: argparse.Namespace) -> Any:
    path = ROOT / "learning" / "config" / "specialists" / f"{args.specialist}.json"
    if not path.is_file():
        raise CliError(f"no specialist config named {args.specialist!r}")
    config = json.loads(path.read_text(encoding="utf-8"))
    cases = config.get("heldout_cases") or config.get("eval_cases") or []
    return {"specialist": args.specialist, "heldout_cases": len(cases),
            "tools": sorted({case.get("expected_tool") for case in cases if case.get("expected_tool")})}


# ---- parser ---------------------------------------------------------------------------------------------------------

API_COMMANDS: dict[tuple[str, str], Callable[[ApiSession, argparse.Namespace], Any]] = {
    ("models", "list"): models_list,
    ("automation", "board"): automation_board,
    ("automation", "pause"): automation_pause,
    ("automation", "resume"): automation_resume,
    ("automation", "undo"): automation_undo,
    ("train", "status"): train_status,
}
LOCAL_COMMANDS: dict[tuple[str, str], Callable[[argparse.Namespace], Any]] = {
    ("matrix", "run"): matrix_run,
    ("backup", "now"): backup_now,
    ("eval", "cases"): eval_cases,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="janus", description="Janus operations through the authenticated API.")
    parser.add_argument("--api", default=os.environ.get("JANUS_API", DEFAULT_API), help="Phoenix base URL")
    parser.add_argument("--login", default=os.environ.get("JANUS_LOGIN_FILE"), help="dotenv file with credentials")
    groups = parser.add_subparsers(dest="group", required=True)

    models = groups.add_parser("models").add_subparsers(dest="command", required=True)
    listing = models.add_parser("list")
    listing.add_argument("--loadable", action="store_true")
    listing.add_argument("--query")

    automation = groups.add_parser("automation").add_subparsers(dest="command", required=True)
    automation.add_parser("board")
    pause = automation.add_parser("pause")
    pause.add_argument("--reason", required=True)
    automation.add_parser("resume")
    undo = automation.add_parser("undo")
    undo.add_argument("action_id")

    matrix = groups.add_parser("matrix").add_subparsers(dest="command", required=True)
    run = matrix.add_parser("run")
    run.add_argument("report")
    run.add_argument("--only", nargs="+")

    evaluation = groups.add_parser("eval").add_subparsers(dest="command", required=True)
    cases = evaluation.add_parser("cases")
    cases.add_argument("specialist")

    train = groups.add_parser("train").add_subparsers(dest="command", required=True)
    train.add_parser("status")

    backup = groups.add_parser("backup").add_subparsers(dest="command", required=True)
    now = backup.add_parser("now")
    now.add_argument("--dest", required=True)
    return parser


def main(argv: list[str] | None = None, *, session_factory: Callable[..., ApiSession] = ApiSession) -> int:
    args = build_parser().parse_args(argv)
    key = (args.group, args.command)
    try:
        if key in LOCAL_COMMANDS:
            result = LOCAL_COMMANDS[key](args)
        else:
            email, password = read_credentials(args.login)
            session = session_factory(args.api, email, password)
            try:
                result = API_COMMANDS[key](session, args)
            finally:
                session.close()
    except CliError as exc:
        print(f"janus: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if not isinstance(result, dict) or result.get("exit_code", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
