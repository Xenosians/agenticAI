"""Which crawled pages may become training material (owner answer 7, 2 Dec 2026).

"Training data too, where the licence allows it": a page counts only when the page itself declares one
licence on a strict allow-list, read from its markup (<link rel="license">, <a rel="license">,
<meta name="license"> / dcterms.license) or, for a plain-text page, an SPDX identifier in its first lines.
Prose that mentions a licence is not a declaration. A non-commercial or no-derivatives licence, two different
declarations, or none at all leave the page RAG-only. Each kept page records its address and licence.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from learning.paths import RUNTIME_LEARNING_ROOT

TRAINABLE = frozenset({"CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "CC-BY-SA-3.0", "CC0-1.0", "MIT", "Apache-2.0",
                       "BSD-2-Clause", "BSD-3-Clause"})

_CC = re.compile(r"creativecommons\.org/(?:licenses/(by|by-sa)/(\d\.\d)|publicdomain/zero/1\.0)(?:/|$)")
_SPDX_LINE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.+-]+)")
_OSI = {"mit": "MIT", "apache-2-0": "Apache-2.0", "apache-2.0": "Apache-2.0", "bsd-2-clause": "BSD-2-Clause",
        "bsd-3-clause": "BSD-3-Clause"}
_NAMES = {name.lower(): name for name in TRAINABLE} | {"apache 2.0": "Apache-2.0", "cc0": "CC0-1.0"}
SPDX_LINES = 20


def normalize(declared: str) -> str | None:
    """One declared licence (an address or a name) as its SPDX identifier when it is on the allow-list."""
    value = (declared or "").strip()
    if not value:
        return None
    cc = _CC.search(value.lower())
    if cc:
        if cc.group(1) is None:
            return "CC0-1.0"
        spdx = f"CC-{cc.group(1).upper()}-{cc.group(2)}"
        return spdx if spdx in TRAINABLE else None
    lowered = value.lower().rstrip("/")
    osi = re.search(r"opensource\.org/licen[cs]es?/([a-z0-9.-]+?)(?:\.php|\.html)?$", lowered)
    if osi:
        return _OSI.get(osi.group(1))
    return _NAMES.get(lowered)


def page_licence(declarations: list[str], *, text: str = "") -> str | None:
    """The page's one allow-listed licence, or None when it has none, an unlisted one, or several."""
    found = {normalize(item) for item in declarations if (item or "").strip()}
    if not declarations and text:
        head = "\n".join(text.splitlines()[:SPDX_LINES])
        found = {normalize(match) for match in _SPDX_LINE.findall(head)}
    if len(found) != 1:
        return None
    (licence,) = found
    return licence


def trainable_pages(pages) -> list[dict]:
    """The pages whose licence allows training, each with its address and licence."""
    return [{"source": page.url, "license": page.licence, "title": page.title, "text": page.text}
            for page in pages if getattr(page, "licence", None) in TRAINABLE]


# The continual corpus's licensed crawl text (config/continual_corpus_registry.json: source
# "crawl-licensed-pages", a local `text` source for the hub). Append-only; each page once.
TRAINING_TEXT = RUNTIME_LEARNING_ROOT / "continuous" / "crawl-licensed.txt"
_HEADER = "===== Janus licensed page {digest} =====\nSource: {source} | License: {licence} | Title: {title}\n\n"


def append_trainable(path: Path, pages) -> int:
    """Append each page whose licence allows training and that is not there yet; returns how many were added."""
    path = Path(path)
    known = set()
    if path.is_file():
        known = set(re.findall(r"^===== Janus licensed page ([0-9a-f]{64}) =====$",
                               path.read_text(encoding="utf-8"), re.M))
    added = []
    for item in trainable_pages(pages):
        digest = hashlib.sha256(f"{item['source']}\n{item['text']}".encode("utf-8")).hexdigest()
        if digest in known:
            continue
        known.add(digest)
        title = re.sub(r"\s+", " ", item["title"])[:200]
        added.append(_HEADER.format(digest=digest, source=item["source"], licence=item["license"], title=title)
                     + item["text"].strip() + "\n\n")
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write("".join(added))
    return len(added)
