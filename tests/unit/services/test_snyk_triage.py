"""The local LLM reads Snyk's report and acts on it (owner, 6 Dec 2026: "the local LLM should be able to understand
snyk report and act upon it with automation (again this is just my proxmox and or machine case ...)").

Trusted code turns a scan's summaries into a worklist; the local model judges each code finding from the flagged
source lines; trusted code checks every verdict before it counts. Nothing is suppressed, pushed or changed.
"""
import asyncio
import json

import pytest

from learning.continual.automation.ledger import AutomationLedger
from services import snyk_triage
from services.snyk_triage import SnykTriage


def dependency(package, version, severity, *, fixed=(), direct=True, key=None):
    return {"key": key or f"SNYK-{package}|{package}", "id": f"SNYK-{package}", "package": package,
            "version": version, "severity": severity, "title": "Issue", "fixed_in": list(fixed), "direct": direct,
            "upgradable": False, "via": ""}


def finding(rule, file, line, level="error", *, key=None, test_file=False, flow=()):
    return {"key": key or f"{rule}|{file}|{line}", "rule": rule, "level": level, "file": file, "line": line,
            "message": f"{rule} at {file}", "cwe": ["CWE-78"], "test_file": test_file, "flow": list(flow)}


SUMMARIES = [
    {"kind": "open_source", "target": "mix.exs", "counts": {}, "keys": [], "issues": [
        dependency("phoenix", "1.8.13", "high", fixed=["1.5.16", "1.8.17"]),
        dependency("idna", "7.1.0", "medium", fixed=["8.0.0"], direct=False),
        dependency("pillow", "12.3.0", "critical"),
        dependency("oldlib", "2.0.0", "low", fixed=["1.9.0"]),          # only older lines are fixed
    ]},
    {"kind": "code", "target": ".", "counts": {}, "keys": [], "results": [
        finding("python/CommandInjection", "api/extensions.py", 6, flow=["api/extensions.py:3", "lib/run.py:4"]),
        finding("python/PT", "services/upload.py", 6, key="pt-1"),
        finding("python/NoHardcodedPasswords/test", "tests/test_x.py", 3, level="note", test_file=True),
        finding("python/Weak", "lib/hash.py", 2, level="warning", test_file=True),
    ]},
]

SOURCES = {
    "api/extensions.py": "import asyncio\n\nasync def run(model):\n    args = ['pi', '--model', model]\n"
                         "    # model checked by split_harness_model\n    await asyncio.create_subprocess_exec(*args)\n",
    "lib/run.py": "def go():\n    pass\n\n\ndef split(model):\n    return model\n",
    "services/upload.py": "import re\n\ndef upload_root(identity):\n    if not re.fullmatch(r'[a-f0-9]{32}', identity):\n"
                          "        raise ValueError('bad')\n    return ROOT / identity\n",
    "services/gate.py": "def handle(action, payload):\n    if action not in ACTIONS:\n        raise ValueError('unknown')\n"
                        "    if not re.fullmatch(r'[a-z]+', payload['model']):\n        raise ValueError('bad model')\n"
                        "    return run(payload['model'])\n",
}


def source(sha, path):
    return SOURCES.get(path)


class Model:
    """The local model: answers each prompt with the next scripted reply and records what it was shown."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    async def __call__(self, messages):
        self.prompts.append(messages)
        return self.replies.pop(0) if self.replies else "{}"


def triage(tmp_path, model, **kwargs):
    ledger = AutomationLedger(tmp_path / "automation")
    return SnykTriage(tmp_path / "snyk" / "triage", model=model, source=source, ledger=ledger, **kwargs), ledger


# ---- the worklist: rules, no model ----------------------------------------------------------------------------

def test_dependency_issues_get_a_fix_rule_from_their_versions_alone():
    plan = snyk_triage.dependency_plan(SUMMARIES[0]["issues"])
    by_package = {item["package"]: item for item in plan}
    assert by_package["phoenix"]["action"] == "upgrade" and by_package["phoenix"]["to"] == "1.8.17"
    assert by_package["idna"]["action"] == "transitive"            # comes in through another package
    assert by_package["pillow"]["action"] == "no_fix"
    assert by_package["oldlib"]["action"] == "no_fix"              # no fixed version above the installed one
    assert [item["package"] for item in plan] == ["pillow", "phoenix", "idna", "oldlib"]   # worst first


def test_several_advisories_of_one_package_make_one_upgrade_to_the_version_that_fixes_them_all():
    """Live 6 Dec 2026, first automatic triage: "18 to upgrade (pypdf 6.21.4 -> 7.0.0, pypdf 6.21.4 -> 7.1.1, ...)".
    One package is one upgrade: to the smallest version that fixes every advisory listed for it."""
    plan = snyk_triage.dependency_plan([
        dependency("pypdf", "6.21.4", "high", fixed=["7.0.0"], key="a|pypdf"),
        dependency("pypdf", "6.21.4", "high", fixed=["7.1.1"], key="b|pypdf"),
        dependency("pypdf", "6.21.4", "medium", fixed=["7.0.0"], key="c|pypdf"),
        dependency("httpx", "0.29.0", "high", key="d|httpx"),
    ])
    pypdf = [item for item in plan if item["package"] == "pypdf"]
    assert len(pypdf) == 1 and pypdf[0]["action"] == "upgrade" and pypdf[0]["to"] == "7.1.1"
    assert pypdf[0]["advisories"] == 3 and pypdf[0]["severity"] == "high"
    assert [item["package"] for item in plan] == ["httpx", "pypdf"]   # same severity: by name


def test_a_package_with_one_unfixed_advisory_upgrades_only_what_can_be_fixed():
    plan = snyk_triage.dependency_plan([
        dependency("lib", "1.0.0", "high", fixed=["1.2.0"], key="a|lib"),
        dependency("lib", "1.0.0", "critical", key="b|lib"),
    ])
    [lib] = plan
    assert (lib["action"], lib["to"], lib["severity"], lib["unfixed"]) == ("upgrade", "1.2.0", "critical", 1)


def test_only_errors_and_warnings_outside_tests_reach_the_model():
    worklist = snyk_triage.code_worklist(SUMMARIES[1]["results"])
    assert [item["key"] for item in worklist] == ["python/CommandInjection|api/extensions.py|6", "pt-1"]


# ---- the model judges, trusted code checks --------------------------------------------------------------------

def test_the_model_sees_the_flagged_lines_and_its_verdicts_are_recorded(tmp_path):
    model = Model(json.dumps({"verdict": "real", "reason": "the model id reaches the argument list",
                              "evidence_line": 6}),
                  json.dumps({"verdict": "false_positive", "reason": "the identity is fullmatched first",
                              "evidence_line": 4}))
    run, ledger = triage(tmp_path, model)
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    first_prompt = model.prompts[0][-1]["content"]
    assert "create_subprocess_exec" in first_prompt and "python/CommandInjection" in first_prompt
    assert "   6 |" in first_prompt and "--- lib/run.py" in first_prompt     # numbered lines and the flow's file
    verdicts = {item["key"]: item for item in result["code"]}
    assert verdicts["python/CommandInjection|api/extensions.py|6"]["verdict"] == "real"
    assert verdicts["pt-1"]["verdict"] == "false_positive" and verdicts["pt-1"]["evidence"].startswith("4:")
    row = ledger.recent()[0]
    assert row["action"] == "snyk_triage" and row["subject"] == f"ai {'a' * 12}"
    assert "1 real" in row["reason"] and "1 false positive" in row["reason"] and "1 to upgrade" in row["reason"]
    saved = json.loads((tmp_path / "snyk" / "triage" / "ai.json").read_text(encoding="utf-8"))
    assert saved["sha"] == "a" * 40 and len(saved["code"]) == 2 and len(saved["dependencies"]) == 4


@pytest.mark.parametrize("reply", [
    json.dumps({"verdict": "false_positive", "reason": "looks fine", "evidence_line": 2}),    # cites no guard
    json.dumps({"verdict": "false_positive", "reason": "guarded", "evidence_line": 99}),      # outside the lines
    json.dumps({"verdict": "false_positive", "reason": "guarded"}),                           # cites nothing
])
def test_a_false_positive_without_a_guard_on_its_cited_line_counts_as_unsure(tmp_path, reply):
    run, _ledger = triage(tmp_path, Model(reply, reply))
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    assert {item["verdict"] for item in result["code"]} == {"unsure"}


@pytest.mark.parametrize("cited,verdict", [(2, "unsure"), (4, "false_positive")])
def test_a_guard_counts_only_when_it_checks_the_value_that_reaches_the_sink(tmp_path, cited, verdict):
    """Live 6 Dec 2026: the hub called both api/extensions.py errors false positives citing `if action not in
    ACTIONS:`, a real guard on a different value than the model id that reaches create_subprocess_exec. A cited
    guard must share a name with the sink line (the flow's last step)."""
    reply = json.dumps({"verdict": "false_positive", "reason": "checked first", "evidence_line": cited})
    run, _ledger = triage(tmp_path, Model(reply))
    gate = finding("python/CommandInjection", "services/gate.py", 1, key="gate",
                   flow=["services/gate.py:1", "services/gate.py:6"])
    result = asyncio.run(run.triage("ai", "a" * 40, [{"kind": "code", "results": [gate]}], idle=lambda: True))
    assert result["code"][0]["verdict"] == verdict


def test_a_guard_on_a_value_derived_from_the_sinks_input_counts(tmp_path):
    """Live 6 Dec 2026 (kaggle_worker.py:329, TarSlip): `target = (destination / member.filename).resolve()` then
    `if root not in target.parents: raise`, then `bundle.extract(member, destination)`. The guard checks `target`,
    built from the sink's own `member` a line above: a real guard, which the name check alone missed."""
    sources = {"worker.py": ("def unpack(bundle, destination):\n    root = destination.resolve()\n"
                             "    for member in bundle.infolist():\n"
                             "        target = (destination / member.filename).resolve()\n"
                             "        if root not in target.parents:\n            raise ValueError('outside')\n"
                             "        bundle.extract(member, destination)\n")}
    reply = json.dumps({"verdict": "false_positive", "reason": "target is checked", "evidence_line": 5})
    model = Model(reply)
    ledger = AutomationLedger(tmp_path / "automation")
    run = SnykTriage(tmp_path / "t", model=model, source=lambda sha, path: sources.get(path), ledger=ledger)
    result = asyncio.run(run.triage("ai", "a" * 40, [{"kind": "code", "results": [
        finding("python/TarSlip", "worker.py", 7, key="tar")]}], idle=lambda: True))
    assert result["code"][0]["verdict"] == "false_positive"


def test_the_sinks_file_is_shown_even_when_the_flow_crosses_many_files(tmp_path):
    sources = {f"m{index}.py": f"def f{index}(value):\n    return value\n" for index in range(6)}
    sources["sink.py"] = "import subprocess\n\ndef go(value):\n    subprocess.run(value)\n"
    model = Model(json.dumps({"verdict": "real", "reason": "reaches run", "evidence_line": 4}))
    ledger = AutomationLedger(tmp_path / "automation")
    run = SnykTriage(tmp_path / "t", model=model, source=lambda sha, path: sources.get(path), ledger=ledger)
    flow = [f"m{index}.py:2" for index in range(6)] + ["sink.py:4"]
    asyncio.run(run.triage("ai", "a" * 40, [{"kind": "code", "results": [
        finding("python/CommandInjection", "m0.py", 1, flow=flow)]}], idle=lambda: True))
    assert "--- sink.py" in model.prompts[0][-1]["content"]


@pytest.mark.parametrize("reply", ["not json", "```json\n{\"verdict\": \"maybe\"}\n```", "[1, 2]",
                                   json.dumps({"verdict": "real", "reason": "x" * 5000})])
def test_an_unusable_answer_is_unsure_and_a_long_reason_is_cut(tmp_path, reply):
    run, _ledger = triage(tmp_path, Model(reply, reply))
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    for item in result["code"]:
        assert item["verdict"] in {"unsure", "real"} and len(item["reason"]) <= 300


def test_a_thinking_block_before_the_answer_is_skipped(tmp_path):
    reply = ("<think>The value {maybe} reaches the call; check {line 6}.</think>\n"
             + json.dumps({"verdict": "real", "reason": "reachable", "evidence_line": 6}))
    run, _ledger = triage(tmp_path, Model(reply, reply))
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    assert result["code"][0]["verdict"] == "real"


def test_a_finished_triage_is_marked_complete_so_a_restart_does_not_repeat_it(tmp_path):
    reply = json.dumps({"verdict": "real", "reason": "reachable", "evidence_line": 6})
    run, _ledger = triage(tmp_path, Model(reply, reply))
    asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    assert run.complete("ai", "a" * 40) and not run.complete("ai", "b" * 40) and not run.complete("backend", "a" * 40)


def test_a_fenced_json_answer_is_still_read(tmp_path):
    reply = "```json\n" + json.dumps({"verdict": "real", "reason": "reachable", "evidence_line": 6}) + "\n```"
    run, _ledger = triage(tmp_path, Model(reply, reply))
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    assert result["code"][0]["verdict"] == "real"


def test_a_finding_whose_source_is_not_on_this_machine_is_listed_not_judged(tmp_path):
    model = Model()
    run, _ledger = triage(tmp_path, model)
    result = asyncio.run(run.triage("backend", "b" * 40, [
        {"kind": "code", "target": ".", "results": [finding("elixir/XSS", "lib/web.ex", 9)]}], idle=lambda: True))
    assert model.prompts == [] and result["code"][0]["verdict"] == "not_judged"


def test_triage_yields_to_a_user_and_resumes_where_it_stopped(tmp_path):
    reply = json.dumps({"verdict": "real", "reason": "reachable", "evidence_line": 6})
    model = Model(reply, reply, reply)
    run, _ledger = triage(tmp_path, model)
    busy = iter([True, False])
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: next(busy, False)))
    assert result["outcome"] == "yielded" and len(model.prompts) == 1
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    assert result["outcome"] == "done" and len(model.prompts) == 2          # the judged finding is not asked again


def test_a_verdict_cut_short_for_a_user_is_not_recorded_and_is_asked_again(tmp_path):
    """Live 7 Dec 2026: owner background generations held the GPU while a user waited. Triage runs as background
    work: when a user needs the model the judging generation stops at its next decode step. The finding is not
    marked "not_judged" (the model did not fail), the triage yields, and the next pass asks it again."""
    from subagents.llm.runtime import background

    reply = json.dumps({"verdict": "real", "reason": "reachable", "evidence_line": 6})
    jobs = {}
    asked = []

    async def model(messages):
        asked.append(messages)
        if len(asked) == 1:
            jobs["user"] = object()                     # a user's job arrives while the first finding is judged
            assert background.must_yield()
            background.check_not_yielded()
        return reply

    run, _ledger = triage(tmp_path, model)
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: not jobs))
    assert result["outcome"] == "yielded" and result["code"] == []
    saved = run.latest("ai") or {}
    assert all(item.get("verdict") != "not_judged" for item in saved.get("code") or [])
    jobs.clear()
    result = asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: not jobs))
    assert result["outcome"] == "done" and len(asked) == 3       # the cut finding was asked again


def test_a_finding_judged_at_an_earlier_commit_is_not_asked_again(tmp_path):
    reply = json.dumps({"verdict": "real", "reason": "reachable", "evidence_line": 6})
    model = Model(reply, reply)
    run, _ledger = triage(tmp_path, model)
    asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True))
    asked = len(model.prompts)
    result = asyncio.run(run.triage("ai", "c" * 40, SUMMARIES, idle=lambda: True))
    # Both verdicts come back as judged at commit a: the PT finding cited line 6, which holds no guard -> unsure.
    assert len(model.prompts) == asked == 2
    assert {item["key"]: item["verdict"] for item in result["code"]} == {
        "python/CommandInjection|api/extensions.py|6": "real", "pt-1": "real"}


def test_paused_automation_triages_nothing(tmp_path):
    model = Model()
    run, ledger = triage(tmp_path, model)
    ledger.pause(by="owner", reason="test")
    assert asyncio.run(run.triage("ai", "a" * 40, SUMMARIES, idle=lambda: True)) == {"outcome": "paused"}
    assert model.prompts == []


def test_the_prompt_never_carries_a_secret_shaped_line(tmp_path):
    sources = dict(SOURCES)
    sources["api/extensions.py"] = SOURCES["api/extensions.py"].replace(
        "import asyncio", "API_TOKEN = 'sk-live-1234567890abcdef'\nimport asyncio")
    model = Model(json.dumps({"verdict": "real", "reason": "r", "evidence_line": 7}))
    ledger = AutomationLedger(tmp_path / "automation")
    run = SnykTriage(tmp_path / "t", model=model, source=lambda sha, path: sources.get(path), ledger=ledger)
    asyncio.run(run.triage("ai", "a" * 40, [SUMMARIES[1]], idle=lambda: True))
    assert "sk-live-1234567890abcdef" not in json.dumps(model.prompts)
