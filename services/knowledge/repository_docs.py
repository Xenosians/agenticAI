"""Janus's own documentation as reference knowledge (owner, 6 Dec 2026: "RAG too can search like... non destructive
files, safe and trusted source to implement").

Owner-only automation on the owner's machine (the continual service builds it only where self-learning is on). For
each configured Git repository, the Markdown documentation committed at HEAD is read with ``git ls-tree`` and ``git
show``: never the working tree, never a file outside the repository, never a write to it. Every file passes the dataset
store's credential and personal-data check on its own, so one file cannot block the rest, and each part of the text is
headed by its path so a retrieved passage names its file. Documentation often shows an example that only looks like a
credential ("Authorization: Bearer <token>"): the shared sanitizer redacts such spans first, and a file is kept when its
redacted text passes the check (the redactions are counted per file); a file still refused after redaction stays out. One reference dataset is kept per repository and replaced
only when its documentation changed. It is retrieved like any other dataset (cited, owner-scoped) and never trains a
model: purpose ``rag``, and nothing is appended to the licensed training text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import subprocess

from learning.evidence.sanitizer import sanitize_text
from services.extensions.retrieval import PASSAGE_CHUNKING
from services.extensions.store import sensitive_content

MAX_FILE_BYTES = 200_000                # one document larger than this is left out
MAX_TOTAL_BYTES = 1_900_000             # one repository's dataset (the store admits at most 2,000,000 bytes)
MAX_FILES = 400
NAME_SUFFIX = " documentation (read automatically)"
LICENSE = "Reference only: the owner's own repository documentation, committed at HEAD"
_DOCUMENT = re.compile(r"(?:^|/)[^/]+\.(?:md|markdown)$", re.IGNORECASE)
_REDACTION = re.compile(r"<redacted[^>]*>")
_GIT_TIMEOUT = 30


@dataclass
class RepositoryDocs:
    commit: str = ""
    paths: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    redacted: dict[str, int] = field(default_factory=dict)       # path -> example spans the sanitizer redacted
    text: str = ""


def _git(root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                                   timeout=_GIT_TIMEOUT, check=False, errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def collect_docs(root: Path) -> RepositoryDocs:
    """The repository's committed Markdown at HEAD, each file admitted on its own; empty when it is no repository."""
    root = Path(root)
    commit = (_git(root, "rev-parse", "--verify", "HEAD^{commit}") or "").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return RepositoryDocs()
    listing = _git(root, "ls-tree", "-r", "-l", "-z", commit) or ""
    candidates: list[tuple[str, int]] = []
    for entry in listing.split("\0"):
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if len(parts) != 4 or parts[1] != "blob" or not _DOCUMENT.search(path) or ".." in path.split("/"):
            continue
        try:
            size = int(parts[3])
        except ValueError:
            continue
        if size <= MAX_FILE_BYTES:
            candidates.append((path, size))
    docs = RepositoryDocs(commit=commit)
    pieces: list[str] = []
    total = 0
    for path, _size in sorted(candidates)[:MAX_FILES]:
        content = _git(root, "show", f"{commit}:{path}")
        if content is None or not content.strip():
            continue
        if sensitive_content(content) is not None:
            cleaned = sanitize_text(content)
            spans = len(_REDACTION.findall(cleaned)) - len(_REDACTION.findall(content))
            if spans <= 0 or sanitize_text(cleaned) != cleaned or sensitive_content(cleaned) is not None:
                docs.skipped.append(path)
                continue
            content = cleaned
            docs.redacted[path] = spans
        piece = f"===== {path} =====\n{content.strip()}\n"
        size = len(piece.encode())
        if total + size > MAX_TOTAL_BYTES:
            break
        pieces.append(piece)
        docs.paths.append(path)
        total += size
    docs.text = "\n".join(pieces)
    return docs


def refresh_repository_docs(repositories: dict[str, str], *, store, owner: str, ledger=None) -> dict[str, str]:
    """Keep one reference dataset per repository current; returns each repository's outcome.

    Outcomes: ``saved`` (new or changed), ``unchanged``, ``empty`` (no admissible documentation) or ``unreadable``
    (not a Git repository). A store refusal is reported as ``refused``; nothing here raises.
    """
    outcomes: dict[str, str] = {}
    for key in sorted(repositories):
        docs = collect_docs(Path(repositories[key]))
        if not docs.commit:
            outcomes[key] = "unreadable"
            continue
        if not docs.text:
            outcomes[key] = "empty"
            continue
        digest = hashlib.sha256(docs.text.encode()).hexdigest()
        previous = store.repository_docs_dataset(owner, key)
        # Unchanged docs already cut into the current passages are left alone; the same docs cut the older way are
        # saved again so they are searched by their sections (structured passages, 6 Dec 2026).
        if previous is not None and previous.get("sha256") == digest \
                and previous.get("chunking", PASSAGE_CHUNKING) == PASSAGE_CHUNKING:
            outcomes[key] = "unchanged"
            continue
        try:
            store.dataset(owner, name=f"{key}{NAME_SUFFIX}"[:120], text=docs.text,
                          source=f"git:{key}@{docs.commit[:12]}", license=LICENSE, purpose="rag", reviewed=True,
                          replaces=previous["id"] if previous else None,
                          crawl={"automatic": True, "repository": key, "commit": docs.commit, "sha256": digest,
                                 "paths": docs.paths, "skipped": docs.skipped, "redacted": docs.redacted})
        except ValueError:
            outcomes[key] = "refused"
            continue
        outcomes[key] = "saved"
        if ledger is not None:
            skipped = f", {len(docs.skipped)} left out (possible credentials)" if docs.skipped else ""
            ledger.record("repository_docs_read", subject=key,
                          reason=f"{len(docs.paths)} committed Markdown files kept as reference{skipped}")
    return outcomes
