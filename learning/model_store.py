"""Every local model kept on Proxmox (owner, 2 Dec 2026): "besides outbound model, move all current and or future
model on proxmox if they're not there yet"; the laptop keeps the copies it serves as a checked cache.

The store is an S3 bucket on janus-data (Garage, owner decision 23 Nov 2026), reached by its HTTPS tailnet name
only. Files are stored by content under ``blobs/sha256/<hash>``, so an object is never overwritten with other
content and identical files of two models are stored once. Each model has a manifest
(``models/<name>/manifest.json``) naming every file's size and SHA-256; every manifest version is also kept
(``models/<name>/history/<version>.json``) before the current one is replaced, and the current one goes last: a
model counts as stored only when its current manifest matches the folder on disk.

The store only adds. Nothing is deleted or overwritten, on either side: removing a model copy is the owner's
decision. A weight file on the laptop that no longer matches the stored copy is reported and never uploaded over
it (the stored copy is the reference the laptop cache is checked against). Outbound models (``http``, ``pi``,
``opencode`` backends) have no weights here and are never touched. Serving keeps using the copy on the GPU
machine (owner decision 25 Nov: the GPU stays at the edge).

Requests are signed with AWS Signature Version 4 (the S3 API Garage implements) and cross the Lua connection
boundary like every other HTTP request. The key pair lives in a private file (mode 0600) and never appears in a
URL, a log line, an error or a repr.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping
from urllib.parse import quote, urlsplit

import httpx

MANIFEST = "manifest.json"
PREFIX = "models"
BLOBS = "blobs/sha256"
CHUNK = 8 * 1024 * 1024
# Weight files: a changed copy on the laptop is reported, never uploaded over the stored one.
WEIGHTS = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".h5", ".msgpack", ".onnx")
# Hugging Face download leftovers (locks, partial files, per-folder metadata): not part of a model.
SKIPPED_DIRS = frozenset({".cache", "__pycache__"})
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}(/[A-Za-z0-9][A-Za-z0-9._-]{0,127}){0,3}$")
BUCKET = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
REGION = re.compile(r"^[a-z0-9-]{1,32}$")
ACCESS_KEY = re.compile(r"^[A-Za-z0-9]{16,128}$")


class ModelStoreRefused(RuntimeError):
    """The store refused a request or the folder cannot be stored; never carries a key or a URL with one."""


@dataclass(frozen=True)
class StoreConfig:
    endpoint: str
    bucket: str
    region: str
    access_key: str
    secret_key: str = field(repr=False)

    def __repr__(self) -> str:
        return f"StoreConfig(endpoint={self.endpoint!r}, bucket={self.bucket!r}, region={self.region!r})"


def load_store_config(path: Path | None) -> StoreConfig | None:
    """The store file janus-data's first boot writes, or None when absent, readable by others, or not the shape.

    The endpoint must be HTTPS on a tailnet name (``*.ts.net``): the store is reached over the tailnet only.
    """
    if path is None:
        return None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size > 4096:
                return None
            data = json.loads(handle.read())
        config = StoreConfig(endpoint=str(data["endpoint"]).rstrip("/"), bucket=str(data["bucket"]),
                             region=str(data["region"]), access_key=str(data["access_key"]),
                             secret_key=str(data["secret_key"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    parts = urlsplit(config.endpoint)
    if parts.scheme != "https" or not (parts.hostname or "").endswith(".ts.net") or parts.path not in ("", "/") \
            or parts.query or parts.username or parts.password:
        return None
    if not (BUCKET.match(config.bucket) and REGION.match(config.region) and ACCESS_KEY.match(config.access_key)
            and 16 <= len(config.secret_key) <= 256):
        return None
    return config


# ---- AWS Signature Version 4 (S3, header-based, single chunk) ---------------------------------------------------

def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


def sign_request(*, method: str, url: str, headers: Mapping[str, str], payload_sha256: str, access_key: str,
                 secret_key: str, region: str, now: datetime | None = None) -> dict[str, str]:
    """The headers to add so S3 accepts the request: ``authorization``, ``x-amz-date``, ``x-amz-content-sha256``.

    ``url`` carries the object key already percent-encoded once (as sent); the canonical path is that path.
    """
    now = now or datetime.now(timezone.utc)
    stamp, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    signed = {name.lower(): " ".join(str(value).split()) for name, value in headers.items()}
    signed.update({"host": host, "x-amz-content-sha256": payload_sha256, "x-amz-date": stamp})
    names = sorted(signed)
    query = "&".join(sorted(f"{quote(k, safe='-_.~')}={quote(v, safe='-_.~')}"
                            for k, _, v in (item.partition("=") for item in parts.query.split("&") if item)))
    canonical = "\n".join([method, parts.path or "/", query, "".join(f"{name}:{signed[name]}\n" for name in names),
                           ";".join(names), payload_sha256])
    scope = f"{day}/{region}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = _hmac(_hmac(_hmac(_hmac(f"AWS4{secret_key}".encode(), day), region), "s3"), "aws4_request")
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return {"authorization": f"AWS4-HMAC-SHA256 Credential={access_key}/{scope},SignedHeaders={';'.join(names)},"
                             f"Signature={signature}",
            "x-amz-date": stamp, "x-amz-content-sha256": payload_sha256}


# ---- the store ------------------------------------------------------------------------------------------------

def _file_sha256(path: Path, between: Callable[[], None] | None = None) -> str:
    """SHA-256 of a file; ``between`` runs every 8 chunks (64 MiB), so hashing a big file also yields."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        count = 0
        while chunk := handle.read(CHUNK):
            if between is not None and count and count % 8 == 0:
                between()
            count += 1
            digest.update(chunk)
    return digest.hexdigest()


class HashCache:
    """SHA-256 of files by path, size and modification time, kept in a JSON file so a restart does not read
    tens of GiB again. A file whose size or time changed is hashed again."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.entries: dict[str, list] = {}
        if path is not None:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.entries = {key: value for key, value in data.items()
                                    if isinstance(value, list) and len(value) == 3}
            except (OSError, ValueError):
                self.entries = {}
        self._dirty = False

    def sha256(self, path: Path, between: Callable[[], None] | None = None) -> str:
        info = path.stat()
        key = str(path.resolve())
        entry = self.entries.get(key)
        if entry and entry[0] == info.st_size and entry[1] == info.st_mtime_ns:
            return entry[2]
        digest = _file_sha256(path, between)
        self.entries[key] = [info.st_size, info.st_mtime_ns, digest]
        self._dirty = True
        return digest

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        target = Path(self.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        staged.write_text(json.dumps(self.entries, sort_keys=True), encoding="utf-8")
        os.replace(staged, target)
        self._dirty = False


def _folder_files(folder: Path) -> dict[str, Path]:
    """Every file under the folder by its relative POSIX path; a symlink must stay inside the folder.

    Hugging Face snapshots link to blobs inside the cache folder, so links are followed when they stay in it.
    Download leftovers (``.cache``) are not part of a model.
    """
    root = folder.resolve()
    files: dict[str, Path] = {}
    for dirpath, dirs, names in os.walk(folder):
        dirs[:] = [name for name in dirs if name not in SKIPPED_DIRS]
        for name in names:
            path = Path(dirpath) / name
            target = path.resolve()
            if not target.is_relative_to(root):
                raise ModelStoreRefused(f"{path.relative_to(folder).as_posix()} leaves the model folder")
            if target.is_file():
                files[path.relative_to(folder).as_posix()] = path
    return dict(sorted(files.items()))


def _is_weight(relative: str) -> bool:
    return relative.lower().endswith(WEIGHTS)


def _chunks(handle, between: Callable[[], None] | None):
    """A file's bytes for an upload; ``between`` runs before every chunk after the first, so a request that
    needs the machine stops a long upload within one chunk (the unfinished object is never committed)."""
    first = True
    while chunk := handle.read(CHUNK):
        if not first and between is not None:
            between()
        first = False
        yield chunk


class ModelStore:
    """One bucket on janus-data: put a model folder, tell whether it is stored, verify it, fetch it back."""

    def __init__(self, config: StoreConfig, *, http=None, hashes: HashCache | None = None):
        self.config = config
        if http is None:
            from services.lua_adapters.http_clients import client as lua_http_client

            http = lua_http_client(timeout=httpx.Timeout(600.0, connect=30.0), follow_redirects=False,
                                   trust_env=False)
        self.http = http
        self.hashes = hashes or HashCache()

    def __repr__(self) -> str:
        return f"ModelStore(endpoint={self.config.endpoint!r}, bucket={self.config.bucket!r})"

    @staticmethod
    def _checked(name: str) -> str:
        if not isinstance(name, str) or not NAME.match(name) or ".." in name.split("/"):
            raise ValueError("a model name is letters, digits, '.', '_', '-' (up to 4 path parts)")
        return name

    def _url(self, key: str) -> str:
        return f"{self.config.endpoint}/{self.config.bucket}/{quote(key, safe='/-_.~')}"

    def _send(self, method: str, key: str, *, body: bytes | None = None, payload_sha256: str | None = None,
              stream=None, length: int | None = None) -> httpx.Response:
        url = self._url(key)
        digest = payload_sha256 or hashlib.sha256(body or b"").hexdigest()
        headers = sign_request(method=method, url=url, headers={}, payload_sha256=digest,
                               access_key=self.config.access_key, secret_key=self.config.secret_key,
                               region=self.config.region)
        if length is not None:
            headers["content-length"] = str(length)
        try:
            return self.http.request(method, url, headers=headers, content=stream if stream is not None else body)
        except httpx.TransportError as error:
            raise ModelStoreRefused(f"the model store could not be reached ({type(error).__name__})") from None

    def _expect(self, response: httpx.Response, action: str, *allowed: int) -> httpx.Response:
        if response.status_code not in (allowed or (200,)):
            raise ModelStoreRefused(f"the model store refused {action} with HTTP {response.status_code}")
        return response

    def _exists(self, key: str, size: int | None = None) -> bool:
        response = self._send("HEAD", key)
        if response.status_code == 404:
            return False
        self._expect(response, "a presence check")
        return size is None or response.headers.get("content-length") == str(size)

    def manifest(self, name: str) -> dict | None:
        response = self._send("GET", f"{PREFIX}/{self._checked(name)}/{MANIFEST}")
        if response.status_code == 404:
            return None
        self._expect(response, f"reading the manifest of {name}")
        try:
            data = json.loads(response.content)
        except ValueError:
            return None
        return data if isinstance(data, dict) and isinstance(data.get("files"), dict) else None

    def _local_files(self, files: Mapping[str, Path], between: Callable[[], None] | None = None) -> dict:
        return {relative: {"size": path.stat().st_size, "sha256": self.hashes.sha256(path, between)}
                for relative, path in files.items()}

    def stored(self, folder: Path, *, name: str | None = None) -> bool:
        """True when the store's manifest for the folder matches every file on disk (size and SHA-256)."""
        name = self._checked(name or folder.name)
        remote = self.manifest(name)
        if remote is None:
            return False
        try:
            return remote.get("files") == self._local_files(_folder_files(folder))
        finally:
            self.hashes.save()

    def put_model(self, folder: Path, *, name: str | None = None, between: Callable[[], None] | None = None,
                  deadline: Callable[[], bool] | None = None) -> dict:
        """Store what the store lacks: each new file as a blob, then a kept manifest version, then the current one.

        ``between`` runs before each file and may raise to stop; ``deadline`` returning True stops starting new
        files (the folder is then left without a new manifest and continues on the next pass). A weight file
        that differs from the stored copy is reported in ``changed`` and the stored entry kept; a stored file
        missing on disk is reported in ``missing`` and kept in the manifest.
        """
        name = self._checked(name or folder.name)
        try:
            files = _folder_files(folder)
            local = self._local_files(files, between)
        finally:
            self.hashes.save()
        remote = self.manifest(name)
        remote_files = (remote or {}).get("files") or {}
        if remote is not None and remote_files == local:
            return {"model": name, "uploaded": 0, "bytes": 0, "changed": [], "missing": [], "complete": True}
        changed = sorted(relative for relative, entry in local.items()
                         if relative in remote_files and remote_files[relative] != entry and _is_weight(relative))
        missing = sorted(relative for relative in remote_files if relative not in local)
        entries = {relative: remote_files[relative] for relative in missing}
        entries.update({relative: (remote_files[relative] if relative in changed else entry)
                        for relative, entry in local.items()})
        uploaded = sent = 0
        for relative, entry in sorted(entries.items()):
            if relative in changed or relative in missing:
                continue
            if deadline is not None and deadline():
                return {"model": name, "uploaded": uploaded, "bytes": sent, "changed": changed, "missing": missing,
                        "complete": False}
            if between is not None:
                between()
            key = f"{BLOBS}/{entry['sha256']}"
            if self._exists(key, entry["size"]):
                continue
            with files[relative].open("rb") as handle:
                self._expect(self._send("PUT", key, payload_sha256=entry["sha256"],
                                        stream=_chunks(handle, between), length=entry["size"]),
                             f"storing {name}/{relative}")
            uploaded += 1
            sent += entry["size"]
        if remote is not None and remote_files == entries:
            return {"model": name, "uploaded": uploaded, "bytes": sent, "changed": changed, "missing": missing,
                    "complete": True}
        version = int((remote or {}).get("version") or 0) + 1
        while self._exists(f"{PREFIX}/{name}/history/{version:06d}.json"):
            version += 1                          # an interrupted earlier run kept this version: never overwrite
        manifest = {"schema": "janus-model-store.v2", "model": name, "version": version,
                    "written_at": datetime.now(timezone.utc).isoformat(), "files": entries}
        body = json.dumps(manifest, indent=1, sort_keys=True).encode()
        self._expect(self._send("PUT", f"{PREFIX}/{name}/history/{version:06d}.json", body=body),
                     f"keeping manifest version {version} of {name}")
        self._expect(self._send("PUT", f"{PREFIX}/{name}/{MANIFEST}", body=body), f"storing the manifest of {name}")
        return {"model": name, "uploaded": uploaded, "bytes": sent, "changed": changed, "missing": missing,
                "complete": True}

    def verify(self, name: str) -> dict:
        """Read every blob of the current manifest back and compare its SHA-256."""
        name = self._checked(name)
        manifest = self.manifest(name)
        if manifest is None:
            raise ModelStoreRefused(f"{name} has no manifest in the store")
        mismatched = []
        for relative, entry in sorted(manifest["files"].items()):
            digest = hashlib.sha256()
            ok = self._stream_blob(entry, digest.update)
            if not ok or digest.hexdigest() != entry.get("sha256"):
                mismatched.append(relative)
        return {"model": name, "files": len(manifest["files"]), "mismatched": mismatched}

    def _stream_blob(self, entry: Mapping, sink: Callable[[bytes], object]) -> bool:
        sha = str(entry.get("sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            return False
        url = self._url(f"{BLOBS}/{sha}")
        headers = sign_request(method="GET", url=url, headers={}, payload_sha256=hashlib.sha256(b"").hexdigest(),
                               access_key=self.config.access_key, secret_key=self.config.secret_key,
                               region=self.config.region)
        try:
            with self.http.stream("GET", url, headers=headers) as response:
                if response.status_code != 200:
                    return False
                for chunk in response.iter_bytes(CHUNK):
                    sink(chunk)
        except httpx.TransportError as error:
            raise ModelStoreRefused(f"the model store could not be reached ({type(error).__name__})") from None
        return True

    def fetch_model(self, name: str, target: Path) -> dict:
        """Download a stored model into a new folder, checking every file's SHA-256; never over an existing one.

        Files are written to a staging folder beside the target and moved into place only when all match.
        """
        name = self._checked(name)
        target = Path(target)
        if target.exists():
            raise ModelStoreRefused(f"{target.name} already exists; a fetch never writes over a folder")
        manifest = self.manifest(name)
        if manifest is None:
            raise ModelStoreRefused(f"{name} has no manifest in the store")
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
        try:
            total = 0
            for relative, entry in sorted(manifest["files"].items()):
                parts = Path(relative)
                if parts.is_absolute() or ".." in parts.parts:
                    raise ModelStoreRefused(f"{relative} leaves the model folder")
                path = staging / parts
                path.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with path.open("wb") as handle:
                    def sink(chunk: bytes) -> None:
                        digest.update(chunk)
                        handle.write(chunk)
                    ok = self._stream_blob(entry, sink)
                if not ok or digest.hexdigest() != entry.get("sha256") or path.stat().st_size != entry.get("size"):
                    raise ModelStoreRefused(f"{name}/{relative} does not match its manifest")
                total += entry["size"]
            os.replace(staging, target)
            return {"model": name, "files": len(manifest["files"]), "bytes": total}
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


# ---- what is synced ---------------------------------------------------------------------------------------------

def local_model_folders(*, profiles: Mapping[str, Mapping], model_roots: Iterable[Path],
                        run_roots: Iterable[Path], archive_roots: Iterable[Path] = (),
                        candidate_roots: Iterable[Path] = ()) -> dict[str, Path]:
    """Every local model folder by its store name: current and future, outbound models never.

    - each folder directly under a model root (bases, merged models, adapters kept there; new ones too);
    - each finished specialist run's ``final`` adapter under a run root, named ``runs/<specialist>/<job>``;
    - each archived training run's ``best-adapter``, named ``archive/<run>``;
    - each candidate adapter (``<id>/candidate/<time>/adapter``), named ``candidates/<id>/<time>``;
    - each local profile's base and adapter folder that none of those holds, named ``profiles/<profile key>``
      (``-adapter`` for its adapter): one name per profile, never a bare ``merged`` or ``adapter``.
    Training checkpoints and intermediate stage adapters are not models and are not stored.
    """
    from services.extensions.context import OUTBOUND_BACKENDS

    folders: dict[str, Path] = {}

    def add(name: str, path: Path) -> None:
        if NAME.match(name) and path.is_dir():
            folders.setdefault(name, path)

    roots = [Path(root).resolve() for root in model_roots if Path(root).is_dir()]
    for root in roots:
        for child in sorted(root.iterdir()):
            if child.is_dir() and NAME.match(child.name):
                # A second root holding the same folder name keeps it under its parent's name: never skipped.
                add(child.name if child.name not in folders else f"{root.parent.name}/{child.name}", child)
    for root in (Path(root) for root in run_roots):
        if root.is_dir():
            for final in sorted(root.glob("*/runs/*/final")):
                add(f"runs/{final.parent.parent.parent.name}/{final.parent.name}", final)
    for root in (Path(root) for root in archive_roots):
        if root.is_dir():
            for best in sorted(root.glob("*/best-adapter")):
                add(f"archive/{best.parent.name}", best)
    for root in (Path(root) for root in candidate_roots):
        if root.is_dir():
            for adapter in sorted(root.glob("*/candidate/*/adapter")):
                add(f"candidates/{adapter.parent.parent.parent.name}/{adapter.parent.name}", adapter)
    covered = [path.resolve() for path in folders.values()]
    for key, profile in sorted(profiles.items()):
        if str(profile.get("backend")) in OUTBOUND_BACKENDS:
            continue
        for field_name, suffix in (("model_path", ""), ("adapter_path", "-adapter")):
            value = profile.get(field_name)
            if not value or not Path(value).is_dir():
                continue
            path = Path(value).resolve()
            if any(path == held or path.is_relative_to(held) for held in covered):
                continue
            name = f"profiles/{key}{suffix}"
            if NAME.match(name):
                folders.setdefault(name, path)
                covered.append(path)
    return folders


def sync_models(store: ModelStore, folders: Mapping[str, Path], *, between: Callable[[], None],
                budget_seconds: float | None = None, clock: Callable[[], float] = time.monotonic) -> dict:
    """Put every folder the store does not hold; ``between`` runs before each folder and each file and may
    raise to stop (the machine is needed). One folder failing never stops the others.

    With ``budget_seconds`` no new file is started after the budget: the pass reports ``incomplete`` and the
    next one continues where it stopped (blobs already sent are not sent again).
    """
    report: dict = {"stored": [], "uploaded": [], "failed": {}, "changed": {}, "missing": {}, "incomplete": False}
    end = None if budget_seconds is None else clock() + budget_seconds

    def deadline() -> bool:
        return end is not None and clock() >= end

    for name, folder in folders.items():
        if deadline():
            report["incomplete"] = True
            break
        between()
        try:
            result = store.put_model(folder, name=name, between=between, deadline=deadline)
        except ModelStoreRefused as refused:
            report["failed"][name] = str(refused)[:200]
            continue
        if result["changed"]:
            report["changed"][name] = result["changed"]
        if result["missing"]:
            report["missing"][name] = result["missing"]
        if not result["complete"]:
            report["incomplete"] = True
            break
        if result["changed"] or result["missing"]:
            continue
        (report["stored"] if result["uploaded"] == 0 else report["uploaded"]).append(name)
    return report
