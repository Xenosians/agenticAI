"""The owner's local CLI agent: find, read the help of, and run installed command-line programs in a sandbox.

Owner direction (6 Dec 2026): "if like user wanna do tool calling into like cli that aren't really available inside the
whole environment, the hub can ask this ai to do the job ... (but all of this is local meaning my machine only not the
actual janus platform)". Off unless the MCP server's environment has ``CLI_AGENT_ENABLED=1``, which the owner's
``start_stack.py`` sets only while ``~/.config/janus-live/cli-agent`` exists; elsewhere every call refuses with
``not_configured``.

One run is ONE program with structured arguments, never a shell, inside bubblewrap: every namespace unshared (no
network), no /home, /mnt, /root or /srv (keys, repositories and the owner's files are out of reach), /usr read-only,
a curated read-only /etc, a 64 MiB tmpfs work folder, a cleared environment, CPU/memory/process/file-size limits set in
the child before exec, a timeout, and capped output. A program printing JSON gets it back parsed.
"""
from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

ENABLE_VARIABLE = "CLI_AGENT_ENABLED"
MAX_ARGS = 32
MAX_ARG_CHARS = 2000
MAX_STDIN_CHARS = 64_000
MAX_OUTPUT_CHARS = 16_000
DEFAULT_TIMEOUT_SECONDS = 20
MAX_TIMEOUT_SECONDS = 60
WORK_BYTES = 64 * 1024 * 1024
TMP_BYTES = 16 * 1024 * 1024
MEMORY_BYTES = 1024 * 1024 * 1024
MAX_PROCESSES = 64
CPU_SECONDS = 60

# The only folders a program may come from; /usr/local and the owner's CLI venv are added when present.
PROGRAM_FOLDERS = (Path("/usr/bin"), Path("/usr/local/bin"), Path.home() / ".local/share/janus-cli/venv/bin")
# Shells, interpreters of arbitrary scripts by default, escalation, namespace and network tools never run: a shell
# would turn one structured call into anything, and the rest reach outside the sandbox or exist to escape one.
NEVER = frozenset({
    "sh", "bash", "dash", "zsh", "fish", "ksh", "csh", "tcsh", "busybox", "env", "xargs", "nohup", "timeout", "nice",
    "sudo", "su", "doas", "pkexec", "runuser", "setpriv", "capsh", "chroot", "unshare", "nsenter", "bwrap",
    "systemd-run", "systemctl", "machinectl", "mount", "umount", "dd", "rm", "mv", "chmod", "chown", "ln", "kill",
    "pkill", "killall", "shutdown", "reboot", "curl", "wget", "ssh", "scp", "sftp", "rsync", "nc", "ncat", "socat",
    "telnet", "ftp", "git", "docker", "podman", "kubectl", "apt", "apt-get", "dpkg", "pip", "pip3", "npm", "gdb",
    "strace", "ltrace", "script", "expect", "screen", "tmux", "watch", "crontab", "at",
})
# A program (and the first argument it needs) whose run only computes on its arguments and stdin inside the sandbox:
# no approval. Every other run is approval-gated. None as the first argument means any arguments. A program that can
# run code it is given is never a read (python3 -c, perl -e, awk's system(), sort's --compress-program, java's
# -XX:OnError): the code could fork without end or start other programs, so it needs the owner's approval like any
# other run. Their version queries stay reads, as the only argument.
TRUSTED_READS: dict[str, frozenset[str] | None] = {
    "jq": None, "bc": None, "sha256sum": None, "sha1sum": None, "md5sum": None, "base64": None, "wc": None,
    "sort": None, "uniq": None, "date": None, "cut": None, "tr": None, "expr": None, "factor": None,
    "seq": None, "column": None, "numfmt": None, "openssl": frozenset({"dgst", "version", "rand", "base64"}),
    "python3": frozenset({"--version"}), "perl": frozenset({"-v", "--version"}),
    "java": frozenset({"-version", "--version"}), "file": None, "iconv": None, "xxd": None, "od": None,
}
# Trusted programs whose first argument is a version query: the query must be the only argument (java still runs the
# -XX:OnError command given after -version).
VERSION_QUERIES = frozenset({"python3", "perl", "java"})
# Arguments with which a trusted read starts another program. Prefixes, since GNU getopt accepts any unambiguous
# abbreviation: sort --co=python3 runs python3 on the data being sorted.
STARTS_PROGRAMS: dict[str, tuple[str, ...]] = {"sort": ("--co",)}
# Sets the process cap inside the sandbox (see _sandbox_command).
PRLIMIT = Path("/usr/bin/prlimit")
_PROGRAM = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
MAX_NEED_CHARS = 200
MAX_FOUND = 8
# A pinned local copy of CLI-Anything's CLI-Hub registry (github.com/HKUDS/CLI-Anything registry.json), written by the
# owner's machine, never fetched by a model. Missing = no installable suggestions.
REGISTRY_FILE = Path.home() / ".local/share/janus-cli/cli-hub-registry.json"
_WORD = re.compile(r"[a-z0-9][a-z0-9+.-]*")
_STOP = frozenset("a an and any are as at be by can could do does for from how i if in into is it its me my of on or "
                  "please run show that the this to tool use using what which with you your cli program command "
                  "some something need want".split())
_ETC_KEEP = ("ld.so.cache", "ld.so.conf", "ld.so.conf.d", "alternatives", "ssl", "ca-certificates", "localtime",
             "timezone", "nsswitch.conf", "mime.types", "magic", "magic.mime")


def enabled() -> bool:
    """True only on the owner's machine (``start_stack.py`` sets the variable from the switch file)."""
    return os.environ.get(ENABLE_VARIABLE, "").strip() == "1"


def _refusal(status: str, code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "status": status, "error_code": code, "error": message}


def _off() -> dict[str, Any]:
    return _refusal("error", "not_configured",
                    "The local CLI agent is not enabled on this deployment (owner machine only).")


def _resolve(program: str) -> Path | None:
    """The program's real path when it comes from an allowed folder, else None."""
    for folder in PROGRAM_FOLDERS:
        candidate = folder / program
        try:
            real = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        allowed = any(real.is_relative_to(base.resolve()) for base in (Path("/usr"), *PROGRAM_FOLDERS)
                      if base.exists())
        if allowed and real.is_file() and os.access(real, os.X_OK):
            return candidate
    return None


def needs_approval(program: str, args: list[str]) -> bool:
    """False only for a program (and first argument) on the trusted read list that cannot start other code."""
    if program not in TRUSTED_READS:
        return True
    if any(arg.startswith(prefix) for arg in args for prefix in STARTS_PROGRAMS.get(program, ())):
        return True
    first = TRUSTED_READS[program]
    if first is None:
        return False
    if not args or args[0] not in first:
        return True
    return program in VERSION_QUERIES and len(args) > 1


def _check(program: Any, args: Any, stdin: Any, timeout_seconds: Any) -> dict[str, Any] | None:
    if not isinstance(program, str) or not _PROGRAM.fullmatch(program) or program in NEVER:
        return _refusal("denied", "program_not_allowed",
                        "program must be one installed program's plain name; shells, escalation, network and "
                        "file-removal tools are never run.")
    if not isinstance(args, list) or len(args) > MAX_ARGS or not all(
            isinstance(arg, str) and len(arg) <= MAX_ARG_CHARS and "\x00" not in arg for arg in args):
        return _refusal("denied", "invalid_arguments",
                        f"args must be a list of at most {MAX_ARGS} strings of at most {MAX_ARG_CHARS} characters.")
    if stdin is not None and (not isinstance(stdin, str) or len(stdin) > MAX_STDIN_CHARS or "\x00" in stdin):
        return _refusal("denied", "invalid_stdin", f"stdin must be text of at most {MAX_STDIN_CHARS} characters.")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not (
            1 <= timeout_seconds <= MAX_TIMEOUT_SECONDS):
        return _refusal("denied", "invalid_timeout", f"timeout_seconds must be 1 to {MAX_TIMEOUT_SECONDS}.")
    return None


def evaluate_run_policy(program: str, args: list[str] | None = None, stdin: str | None = None,
                        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
    """The gateway's trusted decision for one ``cli_run`` call, made before any approval exists.

    A refused call never reaches an approval card. A program and first argument on the trusted read list runs as a
    read; anything else needs the owner's approval. No execution argument is added or changed.
    """
    if not enabled():
        return _off()
    args = [] if args is None else args
    refused = _check(program, args, stdin, timeout_seconds)
    if refused is not None:
        return refused
    if _resolve(program) is None:
        return _refusal("error", "not_installed",
                        f"'{program}' is not installed on this machine; cli_lookup lists what is.")
    approval = needs_approval(program, args)
    return {"ok": True, "status": "allowed", "risk": "low" if approval else "read", "requires_approval": approval}


def _sandbox_command(path: Path, args: list[str]) -> list[str]:
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME", "/work",
               "--setenv", "LANG", "C.UTF-8", "--setenv", "TMPDIR", "/tmp",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/sbin", "/sbin", "--dir", "/etc"]
    for name in _ETC_KEEP:
        if Path("/etc", name).exists():
            command += ["--ro-bind", f"/etc/{name}", f"/etc/{name}"]
    for java in sorted(Path("/etc").glob("java-*")):
        command += ["--ro-bind", str(java), str(java)]
    venv = Path.home() / ".local/share/janus-cli/venv"
    if path.is_relative_to(venv) and venv.is_dir():
        command += ["--ro-bind", str(venv), str(venv)]
    # The process cap is set inside the sandbox, after bubblewrap made its user namespace, so it counts only the
    # sandbox's own processes. Set before bubblewrap it would count every process of the service user and stop
    # the sandbox from starting at all.
    command += ["--proc", "/proc", "--dev", "/dev", "--size", str(TMP_BYTES), "--tmpfs", "/tmp",
                "--size", str(WORK_BYTES), "--tmpfs", "/work", "--chdir", "/work",
                "--", str(PRLIMIT), f"--nproc={MAX_PROCESSES}", "--", str(path), *args]
    return command


def _limits() -> None:
    """Runs in the child before exec: limits the sandbox cannot raise again (the process cap: _sandbox_command)."""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (WORK_BYTES, WORK_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _bounded(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text, False
    return text[:MAX_OUTPUT_CHARS] + f"\n[... {len(text) - MAX_OUTPUT_CHARS} more characters cut]", True


def run(program: str, args: list[str] | None = None, stdin: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Run one installed program in the sandbox and return its exit code, output and parsed JSON (if any)."""
    if not enabled():
        return _off()
    args = [] if args is None else args
    refused = _check(program, args, stdin, timeout_seconds)
    if refused is not None:
        return refused
    path = _resolve(program)
    if path is None:
        return _refusal("error", "not_installed",
                        f"'{program}' is not installed on this machine; cli_lookup lists what is.")
    if shutil.which("bwrap") is None:
        return _refusal("error", "sandbox_unavailable", "bubblewrap is not installed; nothing was run.")
    if not PRLIMIT.is_file():
        return _refusal("error", "sandbox_unavailable", "prlimit (util-linux) is not installed; nothing was run.")
    started = time.monotonic()
    try:
        completed = subprocess.run(_sandbox_command(path, args), input=(stdin or "").encode("utf-8"),
                                   capture_output=True, timeout=timeout_seconds, shell=False, check=False,
                                   preexec_fn=_limits, env={"PATH": "/usr/bin:/bin"})
    except subprocess.TimeoutExpired:
        return {**_refusal("timeout", "timeout", f"'{program}' did not finish within {timeout_seconds} s."),
                "program": program, "args": args}
    except OSError as error:
        return _refusal("error", "launch_failed", f"The sandbox could not start: {error.strerror or error}.")
    # Binary output (an archive, an image) is reported by its size; as text it would only be garbled bytes.
    binary = _is_binary(completed.stdout)
    stdout, cut_out = _bounded("" if binary else completed.stdout.decode("utf-8", errors="replace"))
    stderr, cut_err = _bounded(completed.stderr.decode("utf-8", errors="replace"))
    parsed = None
    if not cut_out and stdout.strip()[:1] in ("{", "["):
        try:
            parsed = json.loads(stdout)
        except ValueError:
            parsed = None
    return {"ok": completed.returncode == 0, "status": "success" if completed.returncode == 0 else "error",
            "program": program, "args": args, "exit_code": completed.returncode, "stdout": stdout, "stderr": stderr,
            "json": parsed, "truncated": cut_out or cut_err, "binary_output": binary,
            "stdout_bytes": len(completed.stdout), "sandbox": "bwrap",
            "duration_ms": int((time.monotonic() - started) * 1000)}


def _is_binary(data: bytes) -> bool:
    """Output that is not UTF-8 text, or that carries NUL or other control bytes text does not use."""
    if not data:
        return False
    if b"\x00" in data:
        return True
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    controls = sum(1 for char in text if ord(char) < 32 and char not in "\n\r\t\f\b\x1b")
    return controls > max(2, len(text) // 100)


def _words(text: str) -> set[str]:
    """Search words: lower-cased, stop words dropped, light suffixes cut ("converter" and "videos" match)."""
    words = set()
    for word in _WORD.findall(text.casefold()):
        if word in _STOP or len(word) < 2:
            continue
        for suffix in ("ing", "er", "ed", "es", "s"):
            if len(word) > len(suffix) + 3 and word.endswith(suffix) and not word.endswith(("ss", "sses")):
                word = word[:-len(suffix)]
                break
        words.add(word)
    return words


def _summaries(programs: list[str]) -> dict[str, str]:
    """Each program's one-line manual summary from one batched ``whatis`` call (outside the sandbox: it only reads
    the local manual index); a program without a manual page has none."""
    whatis = shutil.which("whatis")
    found: dict[str, str] = {}
    if whatis is None:
        return found
    for index in range(0, len(programs), 400):
        try:
            completed = subprocess.run([whatis, "--", *programs[index:index + 400]], capture_output=True, text=True,
                                       timeout=20, check=False, errors="replace")
        except (OSError, subprocess.SubprocessError):
            return found
        batch = programs[index:index + 400]
        # whatis answers in the order asked, one line per program it knows, sometimes under the page's own name
        # (Ubuntu's "gnusha256sum (1)" for sha256sum): pair each line with the next asked program it can stand for.
        pending = list(batch)
        for line in completed.stdout.splitlines():
            name, _sep, summary = line.partition(" - ")
            page = name.split(" (", 1)[0].strip()
            match = next((program for program in pending if page == program or page.endswith(program)), None)
            if summary and match is not None:
                found[match] = summary.strip()[:160]
                pending = pending[pending.index(match) + 1:]
    return found


def _registry() -> list[dict]:
    try:
        data = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = data.get("clis") if isinstance(data, dict) else None
    return [entry for entry in entries or [] if isinstance(entry, dict)]


def _installed_programs() -> list[str]:
    names = set()
    for folder in PROGRAM_FOLDERS:
        try:
            for entry in folder.iterdir():
                if _PROGRAM.fullmatch(entry.name) and entry.name not in NEVER and os.access(entry, os.X_OK):
                    names.add(entry.name)
        except OSError:
            continue
    return sorted(names)


def find(need: str) -> dict[str, Any]:
    """Installed programs (and CLI-Hub entries not installed yet) whose name or manual summary matches the need,
    most matched words first."""
    if not enabled():
        return _off()
    if not isinstance(need, str) or not need.strip() or len(need) > MAX_NEED_CHARS or not _words(need):
        return _refusal("denied", "invalid_need", f"need must be 1 to {MAX_NEED_CHARS} characters naming the job.")
    wanted = _words(need)
    raw_wanted = {word for word in _WORD.findall(need.casefold()) if word not in _STOP}
    programs = _installed_programs()
    summaries = _summaries(programs)
    texts = {}
    for program in programs:
        names = _words(program.replace("-", " ").replace("_", " ")) | {program.casefold()}
        # A wanted word that begins a program's name is a name match ("sha256" for sha256sum, "pdf" for pdftotext).
        names |= {word for word in wanted if len(word) >= 3 and program.casefold().startswith(word)}
        summary = summaries.get(program, "")
        texts[program] = (names, _words(summary), set(_WORD.findall(summary.casefold())))
    frequency = {word: sum(1 for names, stems, _raw in texts.values() if word in names or word in stems)
                 for word in wanted}
    scored = []
    for program, (names, stems, raw) in texts.items():
        matched = wanted & (names | stems)
        if not matched:
            continue
        # Rarer words weigh more ("video" over "convert"), a match in the name counts double, and the user's exact
        # word form in the summary ("compress", not "compressed") beats a shared stem.
        weight = sum((2.0 if word in names else 1.5 if raw & raw_wanted and word in _words(" ".join(raw & raw_wanted))
                      else 1.0) / frequency[word] for word in matched)
        scored.append((-len(matched), -weight, program))
    scored.sort()
    # Only programs matching as many wanted words as the best one: "file" alone is noise beside a program that
    # matches "hash" and "file". A need of several words that no program covers by more than one word lists only
    # programs matching one of its rarer words (at most a few pages use it): "convert a video" otherwise lists
    # every page that says "convert" and none about video.
    best = -scored[0][0] if scored else 0
    scored = [item for item in scored if -item[0] == best]
    if best == 1 and len(wanted) > 1:
        rare = {word for word, count in frequency.items() if 0 < count <= MAX_FOUND}
        scored = [item for item in scored if wanted & rare & (texts[item[2]][0] | texts[item[2]][1])]
    installed = [{"program": program, "summary": summaries.get(program, ""),
                  "approval": "not_needed" if program in TRUSTED_READS and TRUSTED_READS[program] is None
                  else "per_call" if program in TRUSTED_READS else "needed"}
                 for _matched, _weight, program in scored[:MAX_FOUND]]
    unmatched = sorted(word for word, count in frequency.items() if count == 0)
    have = set(programs)
    hub = []
    for entry in _registry():
        name, point = str(entry.get("name", "")), str(entry.get("entry_point", ""))
        text = " ".join(str(entry.get(key, "")) for key in ("name", "display_name", "description", "category"))
        score = len(wanted & _words(text))
        if score and point and point not in have and _PROGRAM.fullmatch(point):
            hub.append((-score, name, point, str(entry.get("description", ""))[:160]))
    hub.sort()
    return {"ok": True, "status": "success", "need": need.strip(), "installed": installed,
            # complete: one installed program matches every word of the need; unmatched: words no program matches.
            "complete": bool(installed) and best == len(wanted), "unmatched": unmatched,
            "installable": [{"name": name, "entry_point": point, "summary": summary, "source": "CLI-Hub"}
                            for _score, name, point, summary in hub[:MAX_FOUND]]}


def help_text(program: str) -> dict[str, Any]:
    """The program's own ``--help`` (or ``-h``) text, read inside the sandbox; nothing else runs."""
    if not enabled():
        return _off()
    refused = _check(program, [], None, 10)
    if refused is not None:
        return refused
    for flag in ("--help", "-h", "--version"):
        result = run(program, [flag], timeout_seconds=10)
        text = (result.get("stdout") or "") + (result.get("stderr") or "")
        if result.get("error_code") in ("not_installed", "sandbox_unavailable", "launch_failed"):
            return result
        if text.strip() and result.get("status") != "timeout":
            bounded, cut = _bounded(text)
            return {"ok": True, "status": "success", "program": program, "flag": flag, "text": bounded,
                    "truncated": cut}
    return _refusal("error", "no_help", f"'{program}' printed no help text.")
