"""No AI unit test may name a live local service address (owner stack: Phoenix :4000, AI :8000, FE :8080).

Live, 5 Dec 2026: tests/unit/services/test_progress_agent.py gave its job scope the real Phoenix address, so every
full suite POSTed a fake job's inference metrics to the running backend (102 bursts of 401s in its log). Tests
that need an address use a reserved name (RFC 2606 ``.invalid``/``.test``/``example.*``) and capture the send.

A string that only *describes* a URL (a fixture reading of a health probe, a request object a test builds without
sending) is allowed by name in ALLOWED below, each with why.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LIVE = re.compile(r"https?://(?:127\.0\.0\.1|localhost):(?:4000|8000|8080|8888)\b")
# path relative to tests/ -> why the literal never reaches a live service
ALLOWED = {
    "unit/api/test_engineering_api.py": "a fixture health reading's URL field, never requested",
    "unit/services/test_engineering_observe.py": "a fixture health reading's URL field, never requested",
    "unit/scripts/test_tool_browser_e2e_selection.py": "a harness config object and a recorded request, never sent",
    "unit/services/directory/test_password_reset.py": "the send is captured by the test's fake transport",
    "unit/services/test_integration_readiness.py": "readiness derives from configuration only; nothing is requested",
    "unit/services/test_job_progress.py": "JobProgress itself is built only to check its URL; run is replaced",
    "unit/services/test_mailbox.py": "the send goes to httpx.MockTransport",
    "unit/services/test_notifications.py": "the send goes to httpx.MockTransport",
    "unit/services/test_operations.py": "health probes go to httpx.MockTransport",
    "unit/tools/operations/test_operations_tools.py": "Docker and health probes go to httpx.MockTransport",
    "unit/test_no_live_service_addresses.py": "this guard's own pattern and message",
}


def test_no_unit_test_names_a_live_local_service_address():
    offenders = []
    for path in sorted((ROOT / "tests").rglob("*.py")):
        relative = path.relative_to(ROOT / "tests").as_posix()
        if relative in ALLOWED:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if LIVE.search(text):
            offenders.append(relative)
    assert offenders == [], f"use a reserved address and capture the send: {offenders}"
