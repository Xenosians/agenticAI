"""The local CLI agent's sandboxed runner (owner, 6 Dec 2026: "if like user wanna do tool calling into like cli that
aren't really available ... the hub can ask this ai to do the job"; owner machine only).

Each run is one program with structured arguments, no shell, inside bubblewrap: no network, no /home or /mnt, a
read-only /usr, a small writable work folder, a cleared environment, resource limits and a timeout. Tests that need
the real sandbox are skipped where bubblewrap or user namespaces are missing (the CI VM, GitHub's runners).
"""
import shutil
import subprocess

import pytest

from services import cli_agent


def _sandbox_works() -> bool:
    if shutil.which("bwrap") is None:
        return False
    try:
        return subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                               "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--", "/usr/bin/true"],
                              capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


needs_sandbox = pytest.mark.skipif(not _sandbox_works(), reason="bubblewrap with user namespaces is not available")


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("CLI_AGENT_ENABLED", "1")


def test_without_the_owners_switch_nothing_runs(monkeypatch):
    monkeypatch.delenv("CLI_AGENT_ENABLED", raising=False)
    for result in (cli_agent.run("jq", ["-n", "1+1"]), cli_agent.find("json"), cli_agent.help_text("jq")):
        assert result["ok"] is False and result["error_code"] == "not_configured"


@pytest.mark.parametrize("program", ["/usr/bin/jq", "../jq", "jq;rm", "j q", "", "-jq", "a" * 65, "bash", "sh",
                                     "sudo", "env", "bwrap", "nsenter", "su", "dd", "rm", "curl", "ssh", "git"])
def test_a_program_must_be_a_plain_installed_name_that_is_not_a_shell_or_an_escalation(enabled, program):
    result = cli_agent.run(program, [])
    assert result["ok"] is False and result["status"] == "denied"


def test_arguments_are_a_bounded_list_of_strings(enabled):
    assert cli_agent.run("jq", "-n 1")["status"] == "denied"
    assert cli_agent.run("jq", [1])["status"] == "denied"
    assert cli_agent.run("jq", ["x"] * (cli_agent.MAX_ARGS + 1))["status"] == "denied"
    assert cli_agent.run("jq", ["x" * (cli_agent.MAX_ARG_CHARS + 1)])["status"] == "denied"
    assert cli_agent.run("jq", ["a\x00b"])["status"] == "denied"
    assert cli_agent.run("jq", ["-n"], stdin="x" * (cli_agent.MAX_STDIN_CHARS + 1))["status"] == "denied"
    assert cli_agent.run("jq", ["-n"], timeout_seconds=cli_agent.MAX_TIMEOUT_SECONDS + 1)["status"] == "denied"


def test_a_program_that_is_not_installed_is_reported_not_guessed(enabled, monkeypatch):
    monkeypatch.setattr(cli_agent, "_resolve", lambda program: None)
    result = cli_agent.run("frobnicate", ["--version"])
    assert result["ok"] is False and result["error_code"] == "not_installed"


def test_approval_is_needed_unless_the_program_and_its_first_argument_are_on_the_trusted_read_list():
    assert cli_agent.needs_approval("jq", ["-n", "1+1"]) is False
    assert cli_agent.needs_approval("bc", []) is False
    assert cli_agent.needs_approval("python3", ["--version"]) is False
    assert cli_agent.needs_approval("python3", ["script.py"]) is True
    assert cli_agent.needs_approval("java", ["-version"]) is False
    assert cli_agent.needs_approval("java", ["-jar", "x.jar"]) is True
    assert cli_agent.needs_approval("ffmpeg", ["-i", "a"]) is True


@pytest.mark.parametrize("program, args", [
    ("python3", ["-c", "import os\nwhile True: os.fork()"]),
    ("perl", ["-e", "fork while 1"]),
    ("awk", ["BEGIN { system(\"id\") }"]),
    ("sort", ["-S", "1K", "--compress-program=python3"]),
    ("sort", ["--co", "python3"]),
    ("java", ["-version", "-XX:OnError=sh -c id"]),
    ("python3", ["--version", "-c", "print(1)"]),
])
def test_an_interpreter_running_code_is_never_a_trusted_read(program, args):
    """Security review, 15 Dec 2026: python3 -c, perl -e and awk ran without approval as 'trusted reads', but they
    run arbitrary code (a fork bomb, awk's system()); so do sort's compressor and java's OnError command. They now
    need the owner's approval like any other run; a version query alone stays a read."""
    assert cli_agent.needs_approval(program, args) is True
    assert cli_agent.needs_approval("perl", ["--version"]) is False
    assert cli_agent.needs_approval("sort", ["-n", "-r"]) is False


@needs_sandbox
def test_a_trusted_program_runs_in_the_sandbox_and_its_json_comes_back_structured(enabled):
    result = cli_agent.run("jq", ["-c", "{sum: (.n | add)}"], stdin='{"n": [1, 2, 3]}')
    assert result["ok"] is True and result["exit_code"] == 0
    assert result["json"] == {"sum": 6}
    assert result["program"] == "jq" and result["sandbox"] == "bwrap"


@needs_sandbox
def test_the_sandbox_has_no_network_no_home_and_a_read_only_system(enabled):
    probe = ("import os, socket\n"
             "print(os.path.exists('/home'), os.path.exists('/mnt'), os.access('/usr', os.W_OK))\n"
             "s = socket.socket(); s.settimeout(2)\n"
             "try:\n    s.connect(('1.1.1.1', 53)); print('net')\n"
             "except OSError:\n    print('no-net')\n"
             "print(sorted(k for k in os.environ if k not in ('PATH', 'HOME', 'LANG', 'TMPDIR', 'PWD')))\n")
    result = cli_agent.run("python3", ["-c", probe])
    assert result["ok"] is True, result
    assert result["stdout"].split("\n")[:3] == ["False False False", "no-net", "[]"]


@needs_sandbox
def test_a_run_that_writes_too_much_or_too_long_is_stopped(enabled):
    big = cli_agent.run("python3", ["-c", "open('big', 'wb').write(b'0' * (200 * 1024 * 1024))"])
    assert big["ok"] is False
    slow = cli_agent.run("python3", ["-c", "import time; time.sleep(30)"], timeout_seconds=2)
    assert slow["ok"] is False and slow["status"] == "timeout"


@needs_sandbox
def test_a_run_cannot_start_more_than_the_process_cap(enabled):
    """Security review, 15 Dec 2026: MAX_PROCESSES was defined but never applied, so a fork bomb in an approved run
    could exhaust the service user's processes and take the AI, Phoenix or SurrealDB down with it. The probe stops
    itself at 200 children, so the test is harmless even without the cap."""
    probe = ("import os, time\n"
             "n = 0\n"
             "for _ in range(200):\n"
             "    try:\n"
             "        pid = os.fork()\n"
             "    except OSError:\n"
             "        break\n"
             "    if pid == 0:\n"
             "        time.sleep(3)\n"
             "        os._exit(0)\n"
             "    n += 1\n"
             "print(n)\n")
    result = cli_agent.run("python3", ["-c", probe], timeout_seconds=30)
    assert result["exit_code"] == 0, result
    assert 0 < int(result["stdout"].strip()) < cli_agent.MAX_PROCESSES


@needs_sandbox
def test_binary_output_is_reported_by_size_instead_of_as_garbled_text(enabled):
    result = cli_agent.run("gzip", ["-c"], stdin="hello world")
    assert result["ok"] is True and result["exit_code"] == 0
    assert result["binary_output"] is True and result["stdout"] == ""
    assert 20 < result["stdout_bytes"] < 60
    text = cli_agent.run("date", ["-u", "+%Y"])
    assert text["binary_output"] is False and text["stdout_bytes"] == len(text["stdout"].encode())


def test_a_binary_run_reads_back_as_its_size():
    from tools.cli.presentation import format_cli_run_result

    text = format_cli_run_result({"ok": True, "program": "gzip", "exit_code": 0, "stdout": "", "stderr": "",
                                  "binary_output": True, "stdout_bytes": 31})
    assert text == "gzip ran (exit code 0).\nIt wrote 31 bytes of binary output, not shown as text."


@needs_sandbox
def test_output_is_capped(enabled):
    result = cli_agent.run("python3", ["-c", "print('x' * 100000)"])
    assert result["ok"] is True and len(result["stdout"]) <= cli_agent.MAX_OUTPUT_CHARS + 40
    assert result["truncated"] is True


def _programs(monkeypatch, tmp_path, names):
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in names:
        program = folder / name
        program.write_text("#!/bin/sh\n", encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setattr(cli_agent, "PROGRAM_FOLDERS", (folder,))
    return folder


def test_find_matches_installed_programs_by_name_and_manual_summary(enabled, monkeypatch, tmp_path):
    _programs(monkeypatch, tmp_path, ["jq", "ffmpeg", "convert", "bash"])
    summaries = {"jq": "Command-line JSON processor", "ffmpeg": "video converter",
                 "convert": "convert between image formats"}
    monkeypatch.setattr(cli_agent, "_summaries", lambda names: {n: summaries[n] for n in names if n in summaries})
    monkeypatch.setattr(cli_agent, "_registry", lambda: [])
    result = cli_agent.find("convert a video")
    assert result["ok"] is True and result["complete"] is True and result["unmatched"] == []
    assert [item["program"] for item in result["installed"]] == ["ffmpeg"]     # the only one matching both words
    assert all(item["program"] != "bash" for item in result["installed"])      # never offered
    partial = cli_agent.find("convert a spreadsheet")
    assert partial["complete"] is False and partial["unmatched"] == ["spreadsheet"]
    assert {item["program"] for item in partial["installed"]} == {"ffmpeg", "convert"}
    assert cli_agent.find("json")["installed"][0] == {"program": "jq", "summary": "Command-line JSON processor",
                                                      "approval": "not_needed"}


def test_find_also_lists_cli_hub_entries_that_are_not_installed(enabled, monkeypatch, tmp_path):
    _programs(monkeypatch, tmp_path, [])
    monkeypatch.setattr(cli_agent, "_summaries", lambda names: {})
    monkeypatch.setattr(cli_agent, "_registry", lambda: [
        {"name": "drawio", "description": "Diagram editing and export", "entry_point": "cli-anything-drawio",
         "category": "design", "install_cmd": "pip install x"},
        {"name": "gimp", "description": "Raster image editing", "entry_point": "cli-anything-gimp",
         "category": "image", "install_cmd": "pip install y"}])
    result = cli_agent.find("export a diagram")
    assert result["installed"] == []
    assert result["installable"] == [{"name": "drawio", "entry_point": "cli-anything-drawio",
                                      "summary": "Diagram editing and export", "source": "CLI-Hub"}]


def test_a_wanted_word_that_begins_a_program_name_finds_it(enabled, monkeypatch, tmp_path):
    _programs(monkeypatch, tmp_path, ["sha256sum", "c_rehash"])
    monkeypatch.setattr(cli_agent, "_summaries", lambda names: {"c_rehash": "create links named by hash values"})
    monkeypatch.setattr(cli_agent, "_registry", lambda: [])
    assert [item["program"] for item in cli_agent.find("sha256 of this text")["installed"]] == ["sha256sum"]


def test_a_partial_match_on_a_common_word_alone_is_not_offered(enabled, monkeypatch, tmp_path):
    names = [f"tool{index}" for index in range(12)] + ["vlc-cli"]
    _programs(monkeypatch, tmp_path, names)
    summaries = {name: "convert addresses" for name in names[:12]} | {"vlc-cli": "play a video stream"}
    monkeypatch.setattr(cli_agent, "_summaries", lambda wanted: {n: summaries[n] for n in wanted if n in summaries})
    monkeypatch.setattr(cli_agent, "_registry", lambda: [])
    result = cli_agent.find("convert a video")
    assert [item["program"] for item in result["installed"]] == ["vlc-cli"] and result["complete"] is False


def test_find_needs_words_to_search_for(enabled):
    assert cli_agent.find("")["status"] == "denied"
    assert cli_agent.find("x" * (cli_agent.MAX_NEED_CHARS + 1))["status"] == "denied"


@needs_sandbox
def test_help_is_the_programs_own_help_text_read_in_the_sandbox(enabled):
    result = cli_agent.help_text("jq")
    assert result["ok"] is True and "jq" in result["text"].lower() and result["program"] == "jq"
    assert cli_agent.help_text("bash")["status"] == "denied"


def test_the_run_policy_lets_a_trusted_read_through_and_asks_approval_for_anything_else(enabled, monkeypatch):
    monkeypatch.setattr(cli_agent, "_resolve", lambda program: f"/usr/bin/{program}")
    read = cli_agent.evaluate_run_policy("jq", ["-n", "1+1"])
    assert read == {"ok": True, "status": "allowed", "risk": "read", "requires_approval": False}
    change = cli_agent.evaluate_run_policy("ffmpeg", ["-i", "a.mp4", "b.webm"])
    assert change == {"ok": True, "status": "allowed", "risk": "low", "requires_approval": True}
    # The policy hands back no execution arguments: the model's call runs exactly as proposed (or approved).
    assert "execution_arguments" not in read and "execution_arguments" not in change


def test_the_run_policy_refuses_before_any_approval_is_created(enabled, monkeypatch):
    monkeypatch.setattr(cli_agent, "_resolve", lambda program: None)
    assert cli_agent.evaluate_run_policy("frobnicate", [])["error_code"] == "not_installed"
    assert cli_agent.evaluate_run_policy("bash", ["-c", "id"])["status"] == "denied"
    monkeypatch.delenv("CLI_AGENT_ENABLED")
    assert cli_agent.evaluate_run_policy("jq", [])["error_code"] == "not_configured"


def test_the_run_policy_takes_only_the_arguments_a_user_would_name(enabled, monkeypatch):
    """Gateway pitfall (skill): a policy gets exactly the call's arguments; omitted optionals must not break it."""
    monkeypatch.setattr(cli_agent, "_resolve", lambda program: f"/usr/bin/{program}")
    assert cli_agent.evaluate_run_policy(program="jq")["ok"] is True
    assert cli_agent.evaluate_run_policy(program="jq", args=["."], stdin="{}")["ok"] is True
