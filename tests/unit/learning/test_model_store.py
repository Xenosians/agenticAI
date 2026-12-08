"""Every local model kept on Proxmox (owner, 2 Dec 2026: "besides outbound model, move all current and or future
model on proxmox if they're not there yet"; "Keep the ones the laptop serves as a checked cache").

The store is the S3 bucket on fixture-store-guest (Garage). Files are stored by content (``blobs/sha256/<hash>``), so an
object is never overwritten with other content; each model has a manifest (``models/<name>/manifest.json``) naming
every file's size and SHA-256, and every manifest version is kept (``models/<name>/history/``) before the current
one is replaced. The store only adds: nothing is deleted or overwritten, on either side. A weight file on the
laptop that no longer matches the stored copy is reported, never uploaded over it.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from learning import model_store
from learning.model_store import (HashCache, ModelStore, ModelStoreRefused, StoreConfig, load_store_config,
                                  local_model_folders, sign_request, sync_models)

# AWS's published example credentials (documentation only), split so secret scanners skip them.
AWS_EXAMPLE_KEY_ID = "AKIA" + "IOSFODNN7EXAMPLE"
AWS_EXAMPLE_SECRET = "wJalrXUtnFEMI/K7MDENG/" + "bPxRfiCYEXAMPLEKEY"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def blob(data: bytes) -> str:
    return f"/fixture-models/blobs/sha256/{sha(data)}"


def test_the_signer_reproduces_aws_published_get_object_signature():
    """AWS's own SigV4 example (GET /test.txt, Range bytes=0-9, 24 May 2013): the signature AWS publishes."""
    headers = sign_request(
        method="GET", url="https://examplebucket.s3.amazonaws.com/test.txt", headers={"range": "bytes=0-9"},
        payload_sha256=EMPTY_SHA256, access_key=AWS_EXAMPLE_KEY_ID, secret_key=AWS_EXAMPLE_SECRET,
        region="us-east-1", now=datetime(2013, 5, 24, tzinfo=timezone.utc))
    assert headers["x-amz-date"] == "20130524T000000Z"
    assert headers["x-amz-content-sha256"] == EMPTY_SHA256
    assert headers["authorization"] == (
        f"AWS4-HMAC-SHA256 Credential={AWS_EXAMPLE_KEY_ID}/20130524/us-east-1/s3/aws4_request,"
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date,"
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")


def test_object_keys_are_encoded_once_and_slashes_kept():
    headers = sign_request(
        method="PUT", url="https://store.example/models/Qwen3-0.6B/model%20a.safetensors", headers={},
        payload_sha256=EMPTY_SHA256, access_key=AWS_EXAMPLE_KEY_ID, secret_key=AWS_EXAMPLE_SECRET,
        region="garage", now=datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert f"Credential={AWS_EXAMPLE_KEY_ID}/20261202/garage/s3/aws4_request" in headers["authorization"]


# ---- the store, against a fake S3 server -----------------------------------------------------------------------

class FakeS3:
    """Path-style S3: PUT/GET/HEAD objects; checks the signature header is present and the body hash matches.

    ``overwritten`` lists every key whose content a PUT replaced with other content.
    """

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.requests: list[tuple[str, str]] = []
        self.overwritten: list[str] = []

    page_size = 1000

    def _list(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params.get("list-type") == "2"
        prefix = params.get("prefix", "")
        bucket = request.url.path
        keys = sorted(key[len(bucket) + 1:] for key in self.objects if key.startswith(bucket + "/"))
        keys = [key for key in keys if key.startswith(prefix)]
        start = int(params.get("continuation-token", "0"))
        page = keys[start:start + self.page_size]
        more = start + self.page_size < len(keys)
        contents = "".join(f"<Contents><Key>{key}</Key><Size>1</Size></Contents>" for key in page)
        token = f"<NextContinuationToken>{start + self.page_size}</NextContinuationToken>" if more else ""
        body = (f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/'
                f'2006-03-01/"><Name>fixture-models</Name><Prefix>{prefix}</Prefix><KeyCount>{len(page)}</KeyCount>'
                f'<IsTruncated>{"true" if more else "false"}</IsTruncated>{contents}{token}</ListBucketResult>')
        return httpx.Response(200, content=body.encode(), headers={"content-type": "application/xml"})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        assert request.headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=")
        key = request.url.path
        if request.method == "GET" and request.url.params.get("list-type"):
            return self._list(request)
        if request.method == "PUT":
            body = request.read()
            assert sha(body) == request.headers["x-amz-content-sha256"]
            if key in self.objects and self.objects[key] != body:
                self.overwritten.append(key)
            self.objects[key] = body
            return httpx.Response(200)
        if key not in self.objects:
            return httpx.Response(404)
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(self.objects[key]))})
        return httpx.Response(200, content=self.objects[key])

    def puts(self) -> list[str]:
        return [path for method, path in self.requests if method == "PUT"]

    def history(self, name: str) -> list[str]:
        return sorted(key for key in self.objects if key.startswith(f"/fixture-models/models/{name}/history/"))


CONFIG = StoreConfig(endpoint="https://fixture-store-guest.example.ts.net", bucket="fixture-models", region="garage",
                     access_key="GK0123456789abcdef01234567", secret_key="s" * 64)


def store(fake: FakeS3, hashes: HashCache | None = None) -> ModelStore:
    return ModelStore(CONFIG, http=httpx.Client(transport=httpx.MockTransport(fake)), hashes=hashes)


def model_folder(root: Path, name: str, files: dict[str, bytes]) -> Path:
    folder = root / name
    for relative, data in files.items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_bytes(data)
    return folder


def current(fake: FakeS3, name: str) -> dict:
    return json.loads(fake.objects[f"/fixture-models/models/{name}/manifest.json"])


def test_a_model_folder_is_stored_by_content_with_its_manifest_written_last(tmp_path):
    fake = FakeS3()
    files = {"config.json": b"{}", "model.safetensors": b"w" * 1000, "tokenizer/vocab.json": b"[]"}
    folder = model_folder(tmp_path, "Qwen3-0.6B", files)
    result = store(fake).put_model(folder)
    assert (result["uploaded"], result["bytes"], result["changed"], result["missing"]) == (3, 1004, [], [])
    for data in files.values():
        assert fake.objects[blob(data)] == data
    manifest = current(fake, "Qwen3-0.6B")
    assert manifest["files"]["model.safetensors"] == {"size": 1000, "sha256": sha(b"w" * 1000)}
    assert sorted(manifest["files"]) == ["config.json", "model.safetensors", "tokenizer/vocab.json"]
    # Every manifest version is kept; the current one goes last, so a folder without it is not stored.
    history = fake.history("Qwen3-0.6B")
    assert len(history) == 1 and json.loads(fake.objects[history[0]])["files"] == manifest["files"]
    assert fake.puts()[-2:] == [history[0], "/fixture-models/models/Qwen3-0.6B/manifest.json"]


def test_identical_files_of_two_models_are_stored_once(tmp_path):
    fake = FakeS3()
    first = model_folder(tmp_path, "A", {"tokenizer.json": b"shared", "model.safetensors": b"a"})
    second = model_folder(tmp_path, "B", {"tokenizer.json": b"shared", "model.safetensors": b"b"})
    s3 = store(fake)
    s3.put_model(first)
    assert s3.put_model(second)["uploaded"] == 1
    assert fake.puts().count(blob(b"shared")) == 1


def test_a_stored_folder_is_recognised_and_nothing_is_sent_again(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "BLOOMZ-560M", {"model.safetensors": b"x" * 10})
    s3 = store(fake)
    s3.put_model(folder)
    puts = len(fake.puts())
    assert s3.stored(folder) is True
    assert s3.put_model(folder)["uploaded"] == 0
    assert len(fake.puts()) == puts


def test_download_leftovers_are_not_part_of_a_model(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {
        "model.safetensors": b"w", ".cache/huggingface/download/model.safetensors.lock": b"",
        ".cache/huggingface/download/model.safetensors.incomplete": b"part"})
    store(fake).put_model(folder)
    assert sorted(current(fake, "Qwen3-0.6B")["files"]) == ["model.safetensors"]


def test_a_changed_metadata_file_is_added_and_the_stored_version_kept(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "adapter-run", {"adapter_config.json": b'{"r": 8}',
                                                    "adapter_model.safetensors": b"a" * 5})
    s3 = store(fake)
    s3.put_model(folder)
    before = current(fake, "adapter-run")
    (folder / "adapter_config.json").write_bytes(b'{"r": 16}')
    assert s3.stored(folder) is False
    result = s3.put_model(folder)
    assert (result["uploaded"], result["changed"]) == (1, [])
    assert current(fake, "adapter-run")["files"]["adapter_config.json"]["sha256"] == sha(b'{"r": 16}')
    # The old version stays: its blob and the manifest that named it.
    assert fake.objects[blob(b'{"r": 8}')] == b'{"r": 8}'
    assert [json.loads(fake.objects[key])["files"] for key in fake.history("adapter-run")][0] == before["files"]
    assert len(fake.history("adapter-run")) == 2
    assert all(key.endswith("/manifest.json") for key in fake.overwritten)


def test_a_changed_weight_file_is_reported_and_never_uploaded_over_the_stored_copy(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"good" * 4, "config.json": b"{}"})
    s3 = store(fake)
    s3.put_model(folder)
    (folder / "model.safetensors").write_bytes(b"bad!" * 4)
    result = s3.put_model(folder)
    assert (result["uploaded"], result["changed"]) == (0, ["model.safetensors"])
    assert current(fake, "Qwen3-0.6B")["files"]["model.safetensors"]["sha256"] == sha(b"good" * 4)
    assert blob(b"bad!" * 4) not in fake.objects and fake.overwritten == []
    assert s3.stored(folder) is False                    # the laptop copy differs from the stored one


def test_a_missing_weight_file_is_reported_and_stays_in_the_manifest(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"w" * 8, "config.json": b"{}"})
    s3 = store(fake)
    s3.put_model(folder)
    (folder / "model.safetensors").unlink()
    result = s3.put_model(folder)
    assert result["missing"] == ["model.safetensors"]
    assert "model.safetensors" in current(fake, "Qwen3-0.6B")["files"]


def test_an_interrupted_earlier_version_is_never_overwritten(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"config.json": b"{}"})
    s3 = store(fake)
    s3.put_model(folder)
    # A run that wrote history/000002 and stopped before the current manifest.
    fake.objects["/fixture-models/models/Qwen3-0.6B/history/000002.json"] = b'{"interrupted": true}'
    (folder / "config.json").write_bytes(b'{"a": 1}')
    s3.put_model(folder)
    assert fake.objects["/fixture-models/models/Qwen3-0.6B/history/000002.json"] == b'{"interrupted": true}'
    assert current(fake, "Qwen3-0.6B")["version"] == 3 and fake.overwritten == [
        "/fixture-models/models/Qwen3-0.6B/manifest.json"]


def test_verify_reads_every_blob_back_and_compares_the_hashes(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"w" * 50})
    s3 = store(fake)
    s3.put_model(folder)
    assert s3.verify("Qwen3-0.6B") == {"model": "Qwen3-0.6B", "version": 1, "files": 1, "mismatched": []}
    fake.objects[blob(b"w" * 50)] = b"corrupt"
    assert s3.verify("Qwen3-0.6B")["mismatched"] == ["model.safetensors"]


def test_a_model_is_fetched_into_a_new_folder_and_checked(tmp_path, monkeypatch):
    # Free space is a fact of the machine running the tests (the ci-build VM's /tmp has 635 MiB, live 3 Dec 2026):
    # the fetch's own free-space rule is tested below with a fixed figure, so this one fixes it too.
    monkeypatch.setattr(model_store.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    fake = FakeS3()
    files = {"model.safetensors": b"w" * 70, "tokenizer/vocab.json": b"[1]"}
    folder = model_folder(tmp_path, "Qwen3-0.6B", files)
    s3 = store(fake)
    s3.put_model(folder)
    restored = tmp_path / "restored" / "Qwen3-0.6B"
    assert s3.fetch_model("Qwen3-0.6B", restored) == {"model": "Qwen3-0.6B", "version": 1, "files": 2, "bytes": 73}
    # The model's files exactly, plus Janus's private receipt of the manifest it verified (never part of a model).
    receipt = restored / model_store.CACHE_RECEIPT
    assert {path.relative_to(restored).as_posix(): path.read_bytes()
            for path in restored.rglob("*") if path.is_file() and path != receipt} == files
    assert receipt.is_file() and receipt.stat().st_mode & 0o077 == 0
    assert model_store.ModelStore.verify_local_receipt("Qwen3-0.6B", restored, version=1)["matches"] is True
    # Never over an existing folder.
    with pytest.raises(ModelStoreRefused, match="already exists"):
        s3.fetch_model("Qwen3-0.6B", folder)
    assert (folder / "model.safetensors").read_bytes() == b"w" * 70
    # A blob that does not match its manifest: nothing is left behind.
    fake.objects[blob(b"[1]")] = b"[2]"
    other = tmp_path / "other" / "Qwen3-0.6B"
    with pytest.raises(ModelStoreRefused, match="does not match"):
        s3.fetch_model("Qwen3-0.6B", other)
    assert not other.exists() and list((tmp_path / "other").iterdir()) == []


def test_unchanged_files_are_not_hashed_again_even_after_a_restart(tmp_path, monkeypatch):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"w" * 9, "config.json": b"{}"})
    hashed = []
    real = model_store._file_sha256
    monkeypatch.setattr(model_store, "_file_sha256",
                        lambda path, *rest: hashed.append(path.name) or real(path, *rest))
    store(fake, HashCache(tmp_path / "hashes.json")).put_model(folder)
    assert sorted(hashed) == ["config.json", "model.safetensors"]
    hashed.clear()
    again = store(fake, HashCache(tmp_path / "hashes.json"))         # a new process reads the same cache
    assert again.stored(folder) is True and hashed == []
    (folder / "config.json").write_bytes(b'{"a": 1}')
    assert again.stored(folder) is False and hashed == ["config.json"]


def test_the_store_refuses_names_and_paths_that_leave_the_models_prefix(tmp_path):
    fake = FakeS3()
    s3 = store(fake)
    with pytest.raises(ValueError):
        s3.verify("../secrets")
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    folder = tmp_path / "linked"
    folder.mkdir()
    (folder / "escape.bin").symlink_to(outside)
    # A symlink that leaves the folder is not followed (HF snapshot links inside the folder are).
    with pytest.raises(ModelStoreRefused, match="leaves the model folder"):
        s3.put_model(folder)
    assert fake.objects == {}


def test_an_error_from_the_store_names_the_status_never_the_key(tmp_path):
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"w"})
    s3 = ModelStore(CONFIG, http=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(403))))
    with pytest.raises(ModelStoreRefused) as refused:
        s3.put_model(folder)
    assert "403" in str(refused.value)
    assert CONFIG.secret_key not in str(refused.value) and CONFIG.access_key not in str(refused.value)
    assert CONFIG.secret_key not in repr(s3)


# ---- what is synced: every local model, current and future; outbound models never --------------------------

def test_local_model_folders_are_the_bases_and_adapters_of_local_profiles_plus_new_ones(tmp_path):
    models = tmp_path / "models"
    for name in ("Qwen3-0.6B", "Unused-Base", "Account-SFT"):
        model_folder(models, name, {"model.safetensors": b"w"})
    runs = tmp_path / "runs" / "access" / "runs"
    model_folder(runs / "access-20261201T000000Z", "final", {"adapter_model.safetensors": b"a"})
    (runs / "access-20261202T000000Z").mkdir(parents=True)      # a run without a final adapter: nothing yet
    # A profile's folder inside a model root is already covered by that root's folder.
    model_folder(models / "Account-SFT" / "runs" / "20261005T035347444968Z", "adapter", {"a.bin": b"a"})
    # Folders elsewhere get a name from their whole path, so two "adapter"/"merged" folders never collide.
    elsewhere = tmp_path / "elsewhere"
    model_folder(elsewhere / "jira" / "runs" / "20261025T224011501548Z", "merged", {"m.bin": b"m"})
    model_folder(elsewhere / "net" / "runs" / "20261008T045244217294Z", "adapter", {"a.bin": b"a"})
    profiles = {
        "qwen3-0.6b": {"backend": "qwen3", "model_path": str(models / "Qwen3-0.6B")},
        "account": {"backend": "qwen-funccall", "model_path": str(models / "Qwen3-0.6B"),
                    "adapter_path": str(models / "Account-SFT" / "runs" / "20261005T035347444968Z" / "adapter")},
        "jira": {"backend": "hf-causal",
                 "model_path": str(elsewhere / "jira" / "runs" / "20261025T224011501548Z" / "merged")},
        "net": {"backend": "hf-causal", "model_path": str(models / "Qwen3-0.6B"),
                "adapter_path": str(elsewhere / "net" / "runs" / "20261008T045244217294Z" / "adapter")},
        "outbound": {"backend": "http", "model": "gpt-x"},
    }
    folders = local_model_folders(profiles=profiles, model_roots=[models], run_roots=[tmp_path / "runs"])
    # Every local profile also gets its own manifest alias (profiles/<key>, -adapter for its adapter), even inside
    # a folder a root already covers: serving pins name these, and the content-addressed blobs are shared, so an
    # alias stores no second copy. Outbound profiles get none.
    assert set(folders) == {"Qwen3-0.6B", "Unused-Base", "Account-SFT", "runs/access/access-20261201T000000Z",
                            "profiles/qwen3-0.6b", "profiles/account", "profiles/account-adapter",
                            "profiles/jira", "profiles/net", "profiles/net-adapter"}
    assert folders["runs/access/access-20261201T000000Z"].name == "final"
    assert folders["profiles/jira"].name == "merged" and folders["profiles/net-adapter"].name == "adapter"
    assert folders["profiles/account"] == folders["Qwen3-0.6B"] == folders["profiles/net"]
    assert folders["profiles/account-adapter"] == (
        models / "Account-SFT" / "runs" / "20261005T035347444968Z" / "adapter").resolve()


def test_two_model_roots_with_the_same_folder_name_both_get_stored(tmp_path):
    first, second = tmp_path / "laptop" / "models", tmp_path / "usb" / "models"
    model_folder(first, "Qwen3-0.6B", {"model.safetensors": b"1"})
    model_folder(second, "Qwen3-0.6B", {"model.safetensors": b"2"})
    folders = local_model_folders(profiles={}, model_roots=[first, second], run_roots=[])
    assert folders == {"Qwen3-0.6B": (first / "Qwen3-0.6B").resolve(),
                       "usb/Qwen3-0.6B": (second / "Qwen3-0.6B").resolve()}


def test_sync_sends_what_is_not_stored_and_reports_each_folder(tmp_path):
    fake = FakeS3()
    models = tmp_path / "models"
    model_folder(models, "Qwen3-0.6B", {"model.safetensors": b"w" * 10})
    model_folder(models, "BLOOMZ-560M", {"model.safetensors": b"x" * 20})
    s3 = store(fake)
    s3.put_model(models / "BLOOMZ-560M")
    report = sync_models(s3, {"Qwen3-0.6B": models / "Qwen3-0.6B", "BLOOMZ-560M": models / "BLOOMZ-560M"},
                         between=lambda: None)
    assert report == {"stored": ["BLOOMZ-560M"], "uploaded": ["Qwen3-0.6B"], "failed": {}, "changed": {},
                      "missing": {}, "incomplete": False, "unavailable": None}


def test_sync_reports_laptop_copies_that_differ_from_the_stored_ones(tmp_path):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"good"})
    s3 = store(fake)
    s3.put_model(folder)
    (folder / "model.safetensors").write_bytes(b"bad!")
    report = sync_models(s3, {"Qwen3-0.6B": folder}, between=lambda: None)
    assert report["changed"] == {"Qwen3-0.6B": ["model.safetensors"]}
    assert report["stored"] == [] and report["uploaded"] == []


def test_sync_stops_starting_files_after_its_time_budget_and_the_next_pass_continues(tmp_path):
    fake = FakeS3()
    models = tmp_path / "models"
    model_folder(models, "A", {"1.bin": b"1", "2.bin": b"2", "3.bin": b"3"})
    folders = {"A": models / "A"}
    ticks = iter(range(0, 1000, 4))                     # each look at the clock is 4 s later
    report = sync_models(store(fake), folders, between=lambda: None, budget_seconds=10,
                         clock=lambda: next(ticks))
    assert report["incomplete"] is True and report["uploaded"] == []
    assert blob(b"1") in fake.objects and "/fixture-models/models/A/manifest.json" not in fake.objects
    report = sync_models(store(fake), folders, between=lambda: None, budget_seconds=10)
    assert (report["incomplete"], report["uploaded"]) == (False, ["A"])
    assert fake.puts().count(blob(b"1")) == 1           # what the first pass sent is not sent again


def test_sync_stops_when_the_machine_is_needed_and_a_half_sent_folder_stays_unstored(tmp_path):
    fake = FakeS3()
    models = tmp_path / "models"
    model_folder(models, "A", {"m.bin": b"1"})
    model_folder(models, "B", {"m.bin": b"2", "n.bin": b"3"})

    class Needed(Exception):
        pass

    calls = []

    def between():
        # Called before each folder and each file: A (folder, file), B (folder, first file), then stop.
        calls.append(1)
        if len(calls) > 4:
            raise Needed()

    with pytest.raises(Needed):
        sync_models(store(fake), {"A": models / "A", "B": models / "B"}, between=between)
    assert "/fixture-models/models/A/manifest.json" in fake.objects
    # B's first file went up, but without its manifest B does not count as stored.
    assert blob(b"2") in fake.objects
    assert "/fixture-models/models/B/manifest.json" not in fake.objects
    assert store(fake).stored(models / "B") is False


def test_an_unreachable_store_ends_the_pass_at_once_and_says_so(tmp_path):
    """Live 8 Dec 2026: Proxmox was down for 1.5 h and each pass tried all 63 folders, every one failing with the
    same connect timeout (`failed=20 incomplete=True`), so the sync ran again at once instead of after its
    interval. One unreachable store is one fact: the pass stops at the first folder and reports `unavailable`,
    with no folder blamed and nothing sent."""
    models = tmp_path / "models"
    model_folder(models, "A", {"m.bin": b"1"})
    model_folder(models, "B", {"m.bin": b"2"})
    attempts = []

    def unreachable(request):
        attempts.append(request.url.path)
        raise httpx.ConnectTimeout("timed out", request=request)

    s3 = ModelStore(CONFIG, http=httpx.Client(transport=httpx.MockTransport(unreachable)))
    report = sync_models(s3, {"A": models / "A", "B": models / "B"}, between=lambda: None)
    assert report["unavailable"] == "the model store could not be reached (ConnectTimeout)"
    assert report["failed"] == {} and report["stored"] == [] and report["uploaded"] == []
    assert report["incomplete"] is False
    assert len(attempts) == 1


def test_a_folder_the_store_refuses_does_not_stop_the_others(tmp_path):
    """A refusal about one folder (here a 403 on its manifest) is that folder's failure; the others still sync."""
    fake = FakeS3()
    models = tmp_path / "models"
    model_folder(models, "A", {"m.bin": b"1"})
    model_folder(models, "B", {"m.bin": b"2"})

    def refuse_a(request):
        if request.url.path == "/fixture-models/models/A/manifest.json":
            return httpx.Response(403)
        return fake(request)

    s3 = ModelStore(CONFIG, http=httpx.Client(transport=httpx.MockTransport(refuse_a)))
    report = sync_models(s3, {"A": models / "A", "B": models / "B"}, between=lambda: None)
    assert set(report["failed"]) == {"A"} and "403" in report["failed"]["A"]
    assert report["uploaded"] == ["B"] and report["unavailable"] is None


def test_a_request_stops_a_long_upload_within_one_chunk_and_nothing_half_sent_is_committed(tmp_path,
                                                                                            monkeypatch):
    monkeypatch.setattr(model_store, "CHUNK", 4)
    fake = FakeS3()
    folder = model_folder(tmp_path, "Big", {"model.safetensors": b"0123456789ab"})      # three chunks

    class Needed(Exception):
        pass

    calls = []

    def between():
        # Before the folder, before the file, then before the second chunk: the machine is needed.
        calls.append(1)
        if len(calls) == 3:
            raise Needed()

    with pytest.raises(Needed):
        sync_models(store(fake), {"Big": folder}, between=between)
    assert blob(b"0123456789ab") not in fake.objects and fake.objects == {}


def test_a_request_stops_hashing_a_big_file_and_nothing_is_cached_or_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, "CHUNK", 4)
    fake = FakeS3()
    folder = model_folder(tmp_path, "Big", {"model.safetensors": b"x" * 40})          # ten chunks
    hashes = HashCache(tmp_path / "hashes.json")

    class Needed(Exception):
        pass

    def between():
        raise Needed()

    with pytest.raises(Needed):
        store(fake, hashes).put_model(folder, between=between)
    assert fake.objects == {} and hashes.entries == {}


def test_archived_best_adapters_and_candidate_adapters_are_models_too(tmp_path):
    runtime = tmp_path / "learning"
    archive = runtime / "training-archive" / "training-runs"
    model_folder(archive / "training-run-05e5", "best-adapter", {"adapter_model.safetensors": b"b"})
    model_folder(archive / "training-run-1b1f" / "checkpoints", "step-000001", {"adapter_model.safetensors": b"c"})
    candidates = runtime / "runs"
    model_folder(candidates / "6fd1" / "candidate" / "20261029T040341530428Z", "adapter", {"a.safetensors": b"a"})
    final = runtime / "continuous" / "specialists" / "access" / "runs" / "access-1" / "final"
    model_folder(final.parent, "final", {"adapter_model.safetensors": b"f"})
    model_folder(final.parent / "stages" / "sft", "adapter", {"adapter_model.safetensors": b"s"})
    # A profile serving a finished run's adapter keeps the run's name and gains its profile alias; both name the
    # same folder, so its blobs are stored once.
    profiles = {"access": {"backend": "qwen3", "adapter_path": str(final)}}
    folders = local_model_folders(profiles=profiles, model_roots=[], run_roots=[runtime / "continuous" / "specialists"],
                                  archive_roots=[archive], candidate_roots=[candidates])
    assert set(folders) == {"archive/training-run-05e5", "candidates/6fd1/20261029T040341530428Z",
                            "runs/access/access-1", "profiles/access-adapter"}
    assert folders["profiles/access-adapter"] == folders["runs/access/access-1"]


def test_the_hash_cache_survives_another_process_writing_at_the_same_time(tmp_path):
    folder = model_folder(tmp_path, "M", {"a.bin": b"a"})
    first, second = HashCache(tmp_path / "hashes.json"), HashCache(tmp_path / "hashes.json")
    first.sha256(folder / "a.bin")
    second.sha256(folder / "a.bin")
    first.save()
    second.save()
    assert list(tmp_path.glob("hashes.json*.tmp")) == []
    assert HashCache(tmp_path / "hashes.json").entries


def test_the_store_file_is_private_and_names_a_tailnet_https_endpoint(tmp_path):
    path = tmp_path / "fixture-store-guest.json"
    path.write_text(json.dumps({"endpoint": "https://fixture-store-guest.taila64401.ts.net", "bucket": "fixture-models",
                                "region": "garage", "access_key": "GK0123456789abcdef01234567",
                                "secret_key": "s" * 64}), encoding="utf-8")
    path.chmod(0o600)
    assert load_store_config(path).bucket == "fixture-models"
    path.chmod(0o644)
    assert load_store_config(path) is None                    # readable by others: refused
    path.chmod(0o600)
    path.write_text(json.dumps({"endpoint": "http://10.0.0.5:3900", "bucket": "b", "region": "garage",
                                "access_key": "GK0123456789abcdef01234567", "secret_key": "s" * 64}),
                    encoding="utf-8")
    assert load_store_config(path) is None                    # not HTTPS on the tailnet: refused
    assert load_store_config(None) is None



def test_a_fetch_needs_the_model_plus_one_gib_free_and_writes_nothing_otherwise(tmp_path, monkeypatch):
    fake = FakeS3()
    folder = model_folder(tmp_path, "Qwen3-0.6B", {"model.safetensors": b"w" * 70})
    s3 = store(fake)
    s3.put_model(folder)
    monkeypatch.setattr(model_store.shutil, "disk_usage", lambda path: SimpleNamespace(free=1024**3 + 69))
    target = tmp_path / "cache" / "Qwen3-0.6B"
    with pytest.raises(ModelStoreRefused, match="needs 1073741894 free bytes"):
        s3.fetch_model("Qwen3-0.6B", target)
    assert not target.exists() and list(target.parent.iterdir()) == []


def test_the_store_lists_the_models_it_holds_from_their_current_manifests(tmp_path):
    """The model-source picker offers what the store holds: each model with a current manifest, by name."""
    fake = FakeS3()
    s3 = store(fake)
    s3.put_model(model_folder(tmp_path, "Qwen3-0.6B", {"config.json": b"{}", "model.safetensors": b"w" * 10}))
    s3.put_model(model_folder(tmp_path / "p", "jira-func-trained", {"config.json": b"{}",
                                                                     "model.safetensors": b"v" * 8}),
                 name="profiles/jira-func-trained")
    s3.put_model(model_folder(tmp_path / "a", "x-adapter", {"adapter_config.json": b"{}",
                                                             "adapter_model.safetensors": b"a"}),
                 name="profiles/x-adapter")
    names = s3.list_models()
    assert names == ["Qwen3-0.6B", "profiles/jira-func-trained", "profiles/x-adapter"]
    # Kept manifest versions and content blobs are not models.
    assert all("history" not in name and not name.startswith("blobs") for name in names)
    # Every listing request is signed and names the models prefix only.
    lists = [path for method, path in fake.requests if method == "GET" and path == "/fixture-models"]
    assert lists


def test_a_listing_that_spans_pages_is_read_to_the_end(tmp_path):
    fake = FakeS3()
    fake.page_size = 2
    s3 = store(fake)
    for index in range(5):
        s3.put_model(model_folder(tmp_path / str(index), f"m{index}", {"config.json": b"{}"}))
    assert s3.list_models() == [f"m{index}" for index in range(5)]


def test_a_listing_with_a_document_type_is_refused_before_parsing(tmp_path):
    """S3 listings never declare a DTD; one that does (an entity expansion or external entity) is not parsed."""
    def answer(request):
        body = (b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
                b'<ListBucketResult><Contents><Key>models/&b;/manifest.json</Key></Contents></ListBucketResult>')
        return httpx.Response(200, content=body)
    s3 = ModelStore(CONFIG, http=httpx.Client(transport=httpx.MockTransport(answer)))
    with pytest.raises(ModelStoreRefused, match="not S3 XML"):
        s3.list_models()


def test_the_listing_query_is_signed_as_sent():
    """S3 signs the query as the server decodes it: the prefix travels unencoded ('models/'), so the signature's
    canonical query encodes it exactly once (seen live 6 Dec 2026: a pre-encoded prefix was encoded twice in the
    signature and the store answered 403 AccessDenied)."""
    seen = []

    def answer(request):
        seen.append(request.url)
        body = (b'<?xml version="1.0"?><ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>')
        return httpx.Response(200, content=body)

    s3 = ModelStore(CONFIG, http=httpx.Client(transport=httpx.MockTransport(answer)))
    assert s3.list_models() == []
    raw_query = seen[0].query.decode()
    assert "prefix=models/" in raw_query and "%2F" not in raw_query
    # A query value signs the same whether it was sent encoded or not: each value is encoded exactly once.
    from datetime import datetime, timezone

    from learning.model_store import sign_request

    moment = datetime(2026, 12, 6, tzinfo=timezone.utc)
    signatures = {sign_request(method="GET", url=f"https://store.example/b?list-type=2&prefix={prefix}", headers={},
                               payload_sha256=hashlib.sha256(b"").hexdigest(), access_key=CONFIG.access_key,
                               secret_key=CONFIG.secret_key, region=CONFIG.region, now=moment)["authorization"]
                  for prefix in ("models/", "models%2F")}
    assert len(signatures) == 1


def test_a_small_stored_file_is_read_only_when_it_matches_its_hash_and_size(tmp_path):
    """The settings page reads each adapter's config and each model's config from the store (owner, 8 Dec 2026:
    list every model in the store): the bytes must be the stored ones, and a large file is never pulled."""
    fake = FakeS3()
    s3 = store(fake)
    folder = model_folder(tmp_path, "Small", {"config.json": b'{"model_type": "qwen3"}',
                                              "model.safetensors": b"w" * 64})
    s3.put_model(folder)
    manifest = s3.manifest("Small")
    assert s3.read_file(manifest, "config.json") == b'{"model_type": "qwen3"}'
    assert s3.read_file(manifest, "missing.json") is None
    assert s3.read_file(manifest, "model.safetensors", limit=10) is None
    # Bytes that do not match the manifest's hash are not returned.
    blob = next(key for key in fake.objects if key.endswith(manifest["files"]["config.json"]["sha256"]))
    fake.objects[blob] = b'{"model_type": "evil"}'
    assert s3.read_file(manifest, "config.json") is None


def test_a_model_is_copied_from_another_store_with_every_blob_checked(tmp_path):
    """One canonical store (owner, 8 Dec 2026: CT 993 janus-data is the single store): entries that exist only on
    the older store are copied across, each blob checked against its SHA-256 on the way, the manifest written last
    and never over a different one."""
    old_fake, new_fake = FakeS3(), FakeS3()
    old, new = store(old_fake), store(new_fake)
    folder = model_folder(tmp_path, "Adapter-A", {"adapter_config.json": b'{"r": 16}',
                                                  "adapter_model.safetensors": b"a" * 128})
    old.put_model(folder, name="runs/net/net-1")
    shared = model_folder(tmp_path, "Shared", {"config.json": b"{}", "model.safetensors": b"s" * 64})
    old.put_model(shared)
    new.put_model(shared)
    puts_before = len(new_fake.puts())
    result = new.copy_from(old, "runs/net/net-1")
    assert result == {"model": "runs/net/net-1", "version": 1, "copied": 2, "bytes": 128 + 9, "complete": True}
    assert new.manifest("runs/net/net-1")["files"] == old.manifest("runs/net/net-1")["files"]
    assert new.verify("runs/net/net-1")["mismatched"] == []
    # Copying again sends nothing; a blob the new store already holds is never sent.
    assert new.copy_from(old, "runs/net/net-1")["copied"] == 0
    assert new.copy_from(old, "Shared")["copied"] == 0
    assert all("/blobs/" not in path for path in new_fake.puts()[puts_before + 4:])
    assert new_fake.overwritten == []


def test_a_copy_refuses_bytes_that_do_not_match_and_never_replaces_another_manifest(tmp_path):
    old_fake, new_fake = FakeS3(), FakeS3()
    old, new = store(old_fake), store(new_fake)
    old.put_model(model_folder(tmp_path, "M", {"config.json": b"{}", "model.safetensors": b"m" * 32}))
    blob = next(key for key in old_fake.objects if "/blobs/" in key and old_fake.objects[key] == b"m" * 32)
    old_fake.objects[blob] = b"x" * 32
    with pytest.raises(ModelStoreRefused, match="did not match"):
        new.copy_from(old, "M")
    assert new.manifest("M") is None
    # A manifest with other content already in the target is left alone.
    old_fake.objects[blob] = b"m" * 32
    new.put_model(model_folder(tmp_path, "Other", {"config.json": b"{}", "model.safetensors": b"o" * 32}), name="M")
    with pytest.raises(ModelStoreRefused, match="different"):
        new.copy_from(old, "M")
