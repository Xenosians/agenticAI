"""Janus's own documentation as reference knowledge (owner, 6 Dec 2026: "RAG too can search like... non destructive
files, safe and trusted source to implement").

Owner-only automation on the owner's machine. Each configured repository's committed Markdown documentation is read at
its HEAD commit with ``git show`` (never the working tree, never a file outside the repository, never a write), admitted
through the dataset store's credential/personal-data check, and kept as one reference dataset per repository that is
replaced only when that documentation changed. Retrieval cites it like any other dataset; it never trains a model.
"""
import subprocess

import pytest

from services.knowledge import repository_docs
from services.knowledge.repository_docs import collect_docs, refresh_repository_docs


def git(path, *args):
    subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "ai"
    (root / "docs" / "development").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "README.md").write_text("# Janus AI\n\nThe hub routes each request to one specialist.\n", encoding="utf-8")
    (root / "docs" / "proxmox.md").write_text("# Proxmox\n\nGuests start only after approval.\n", encoding="utf-8")
    (root / "docs" / "development" / "README.md").write_text("# Developing\n\nRun the gate first.\n", encoding="utf-8")
    (root / "src" / "app.py").write_text("print('code is not documentation')\n", encoding="utf-8")
    (root / "notes.txt").write_text("not markdown\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "docs")
    return root


def test_only_committed_markdown_at_head_is_read(repo):
    (repo / "docs" / "draft.md").write_text("# Draft\n\nUncommitted, never read.\n", encoding="utf-8")
    (repo / "README.md").write_text("# Changed on disk, not committed\n", encoding="utf-8")
    docs = collect_docs(repo)
    assert docs.paths == ["README.md", "docs/development/README.md", "docs/proxmox.md"]
    assert "The hub routes each request" in docs.text and "Changed on disk" not in docs.text
    assert "Uncommitted" not in docs.text and "code is not documentation" not in docs.text
    assert "===== README.md =====" in docs.text                          # each file is cited by its path
    assert len(docs.commit) == 40 and docs.skipped == []


def test_a_file_with_a_credential_is_left_out_and_named(repo, monkeypatch):
    monkeypatch.setattr(repository_docs, "sensitive_content", lambda text: "secret" if "approval" in text else None)
    docs = collect_docs(repo)
    assert docs.paths == ["README.md", "docs/development/README.md"] and docs.skipped == ["docs/proxmox.md"]


def test_a_doc_whose_examples_only_look_like_credentials_is_kept_with_those_spans_redacted(repo):
    """Live 6 Dec 2026: 11 of the 65 committed docs were left out whole for one example such as
    "Authorization: Bearer <token>". The shared sanitizer redacts such spans; a doc whose redacted text then passes
    the admission check is kept, and the redaction is counted. A doc still refused after redaction stays out."""
    (repo / "docs" / "api.md").write_text("# API\n\nSend `Authorization: Bearer abcdefghijklmnop` with each call.\n"
                                          "Jobs are durable.\n", encoding="utf-8")
    (repo / "docs" / "keys.md").write_text("# Keys\n\npassword = hunter2-the-real-one\n", encoding="utf-8")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "more docs")
    docs = collect_docs(repo)
    assert "docs/api.md" in docs.paths and "docs/keys.md" in docs.skipped
    assert "Jobs are durable." in docs.text and "abcdefghijklmnop" not in docs.text and "hunter2" not in docs.text
    assert docs.redacted == {"docs/api.md": 1}


def test_large_files_and_large_totals_are_bounded(repo, monkeypatch):
    monkeypatch.setattr(repository_docs, "MAX_FILE_BYTES", 40)
    docs = collect_docs(repo)
    assert "docs/development/README.md" in docs.paths and "README.md" not in docs.paths   # README is longer
    monkeypatch.setattr(repository_docs, "MAX_FILE_BYTES", 10_000)
    monkeypatch.setattr(repository_docs, "MAX_TOTAL_BYTES", 120)
    assert len(collect_docs(repo).text.encode()) <= 120


def test_a_folder_that_is_not_a_repository_reads_nothing(tmp_path):
    docs = collect_docs(tmp_path)
    assert docs.paths == [] and docs.text == "" and docs.commit == ""


class Store:
    def __init__(self):
        self.saved = []

    def dataset(self, owner, **fields):
        self.saved.append((owner, fields))
        return {"id": f"d{len(self.saved)}", "sha256": "x"}

    def repository_docs_dataset(self, owner, key):
        matching = [{"id": f"d{index + 1}", "sha256": fields["crawl"]["sha256"]}
                    for index, (saved_owner, fields) in enumerate(self.saved)
                    if saved_owner == owner and fields["crawl"]["repository"] == key]
        return matching[-1] if matching else None


class Ledger:
    def __init__(self):
        self.rows = []

    def record(self, action, *, subject, reason, undo=None, details=None):
        self.rows.append((action, subject, reason))


def test_each_repository_becomes_one_reference_dataset_replaced_only_when_its_docs_change(repo):
    store, ledger = Store(), Ledger()
    first = refresh_repository_docs({"ai": str(repo), "missing": "/nowhere"}, store=store, owner="owner-1",
                                    ledger=ledger)
    assert first == {"ai": "saved", "missing": "unreadable"}
    [(owner, fields)] = store.saved
    assert owner == "owner-1" and fields["purpose"] == "rag" and fields["reviewed"] is True
    assert fields["name"] == "ai documentation (read automatically)" and fields["replaces"] is None
    assert fields["crawl"]["repository"] == "ai" and fields["crawl"]["paths"] == [
        "README.md", "docs/development/README.md", "docs/proxmox.md"]
    assert ledger.rows == [("repository_docs_read", "ai", "3 committed Markdown files kept as reference")]
    # Unchanged documentation is not saved again.
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1", ledger=ledger) == {
        "ai": "unchanged"}
    assert len(store.saved) == 1
    (repo / "docs" / "proxmox.md").write_text("# Proxmox\n\nGuests stop after their lease.\n", encoding="utf-8")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "docs 2")
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1", ledger=ledger) == {"ai": "saved"}
    assert store.saved[1][1]["replaces"] == "d1"


def test_the_real_store_keeps_one_current_dataset_per_repository_and_searches_it(repo, tmp_path):
    from services.extensions.store import ExtensionStore

    store = ExtensionStore(tmp_path / "store")
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1") == {"ai": "saved"}
    current = store.repository_docs_dataset("owner-1", "ai")
    assert current is not None and current["purpose"] == "rag" and current["crawl"]["repository"] == "ai"
    assert store.repository_docs_dataset("owner-2", "ai") is None              # another owner never sees it
    assert store.repository_docs_dataset("owner-1", "backend") is None
    hits = store.search_reference("owner-1", "Do guests start only after approval?")
    assert hits and "Guests start only after approval" in hits[0]["content"]
    assert hits[0]["source"].startswith("git:ai@")                          # the citation names the repository
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1") == {"ai": "unchanged"}
    (repo / "README.md").write_text("# Janus AI\n\nThe hub asks one question when a value is missing.\n",
                                    encoding="utf-8")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "docs 3")
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1") == {"ai": "saved"}
    newest = store.repository_docs_dataset("owner-1", "ai")
    assert newest["version"] == 2 and newest["previous_id"] == current["id"]


def test_unchanged_docs_cut_the_older_way_are_saved_again_as_structured_passages(repo, tmp_path):
    """Live 6 Dec 2026: the docs were first saved with passage chunking v1, which cut hard-wrapped lists apart; the
    next refresh re-saves the same text as a new version with the current chunking, once."""
    import json

    from services.extensions.retrieval import PASSAGE_CHUNKING, PASSAGE_CHUNKING_V1
    from services.extensions.store import ExtensionStore

    store = ExtensionStore(tmp_path / "store")
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1") == {"ai": "saved"}
    first = store.repository_docs_dataset("owner-1", "ai")
    stored = store.get("owner-1", first["id"])
    stored["chunking"] = PASSAGE_CHUNKING_V1
    stored.pop("credential_configured")
    with store.connect() as db:
        db.execute("UPDATE resource SET data=? WHERE owner=? AND id=?", (json.dumps(stored), "owner-1", first["id"]))
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1") == {"ai": "saved"}
    newest = store.repository_docs_dataset("owner-1", "ai")
    assert newest["chunking"] == PASSAGE_CHUNKING and newest["previous_id"] == first["id"]
    assert newest["sha256"] == first["sha256"]
    assert refresh_repository_docs({"ai": str(repo)}, store=store, owner="owner-1") == {"ai": "unchanged"}
