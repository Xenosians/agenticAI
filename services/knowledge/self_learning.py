"""Idle self-learning from the internet (owner, 3 Dec 2026).

Owner (verbatim): "the model... well constantly search the internet (if idle) then if they found something that
they don't understand yet that are beneficial to the ITSM stuff, code, Network, DBM, Server, CI/CD or even pentest
all of it safely ofc, they can learn it themselves and well corpusing words too ... with underfit and or overfit
guard but isn't too rigid in answering stuff". Answer 1, ~16:20 WIB: "Its own private SearXNG search on Blackhawk
... robots.txt respected; licensed pages may train, the rest stays RAG only (your 2 Dec rule)".

What one idle pass does, every step bounded and recorded:
1. **Find a gap.** Janus's own vocabulary (``vocabulary.json``: every term it has met in its corpus, with counts)
   is compared with a seed list of terms per domain (ITSM, code, networking, databases, servers, CI/CD, pentest)
   plus terms seen in recently read pages. A term is a gap while Janus has met it fewer than ``KNOWN_AT`` times.
   The domain least recently studied goes first, so no domain is starved and none dominates (a curriculum, not
   one topic over and over).
2. **Search.** One query for that term on the private SearXNG (127.0.0.1 only; no model writes the query: it is
   the gap term plus its domain's fixed context words).
3. **Read.** Up to ``PAGES_PER_PASS`` result pages through the existing crawler: HTTPS only, robots.txt honoured,
   private addresses refused, each page's credentials/personal-data admission applied. Hosts on the deny list
   (social media, paste sites, link shorteners) are skipped; one page per host per pass.
4. **Keep.** Every page is reference knowledge (RAG) for the machine; a page that declares an allow-listed licence
   itself is appended to the licensed training text (``services/knowledge/licences.py``), exactly the 2 Dec rule.
5. **Corpus words.** Terms of every kept page grow the vocabulary (with the page's domain), so the next gap search
   moves on to what is still unknown.
Nothing here trains a model directly: licensed text enters the existing hub corpus (``crawl-licensed-pages``, max
16 records per cycle), whose training keeps its own held-out gate, stage gate and overfit/underfit guard
(``learning/continual/automation/guard.py``). Answers stay flexible: retrieval only adds passages; nothing here
changes routing words or tool triggers.

Owner, 6 Dec 2026: "about the training can the LLM actually like search for what it needs itself ... RAG too can
search like... non destructive files, safe and trusted source". Two rules since then:
- **Needs first.** Before the seed curriculum, a pass studies what Janus's own records show it lacks: Snyk code
  findings judged real or unsure (by rule), high or critical dependency advisories (package and title) and products
  the lab scan saw (name and version). Trusted code writes each query from those records' fields, so no model text
  and no page Janus read ever steers what it searches next.
- **Trusted sources only.** A result is read only when its host is a documentation, standards or vulnerability
  site (``TRUSTED_HOSTS``); with none among the results, one more search asks the domain's reference site.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
from urllib.parse import urlsplit
import uuid

from services.extensions.store import sensitive_content
from services.knowledge.crawler import CrawlLimits, crawl as crawl_site
from services.knowledge.errors import CrawlError
from services.knowledge.licences import TRAINING_TEXT, append_trainable
from services.knowledge.sites import CrawlAccess, origin_of

SEARCH_URL = "http://127.0.0.1:8888/search"
PAGES_PER_PASS = 3                # search results read per pass
PAGES_PER_SITE = 2                # pages read beneath each result (the result page and one below it)
KNOWN_AT = 5                      # a term met this often in Janus's own corpus is no longer a gap
MAX_VOCABULARY = 50_000
MAX_QUERY_CHARS = 120

DOMAINS: dict[str, dict] = {
    "itsm": {"context": "IT service management",
             "seeds": ["incident management", "problem management", "change advisory board", "service level agreement",
                       "known error database", "configuration management database", "service request fulfilment",
                       "major incident", "post-incident review", "ITIL 4 value stream", "escalation matrix",
                       "operational level agreement"]},
    "code": {"context": "software engineering",
             "seeds": ["dependency injection", "idempotent API", "race condition", "property-based testing",
                       "static type checking", "semantic versioning", "refactoring", "memory leak",
                       "structured logging", "backward compatibility"]},
    "networking": {"context": "computer networking",
                   "seeds": ["BGP route reflector", "VLAN trunking", "OSPF area", "MTU path discovery", "NAT traversal",
                             "DNSSEC", "DHCP relay", "spanning tree protocol", "IPv6 neighbor discovery", "WireGuard"]},
    "databases": {"context": "database administration",
                  "seeds": ["write-ahead log", "MVCC", "index selectivity", "point-in-time recovery",
                            "replication lag", "query planner", "connection pooling", "deadlock detection",
                            "vacuum and bloat", "sharding"]},
    "servers": {"context": "Linux server administration",
                "seeds": ["systemd unit hardening", "cgroups v2", "kernel OOM killer", "ZFS scrub", "LVM thin pool",
                          "KVM ballooning", "cloud-init", "SELinux policy", "log rotation", "NTP drift"]},
    "cicd": {"context": "continuous integration and delivery",
             "seeds": ["reproducible builds", "artifact signing", "canary deployment", "blue-green deployment",
                       "pipeline caching", "flaky test quarantine", "SBOM", "supply chain security",
                       "trunk-based development", "rollback strategy"]},
    "pentest": {"context": "defensive security testing",
                "seeds": ["CVE severity scoring", "attack surface reduction", "service enumeration",
                          "TLS misconfiguration", "privilege escalation hardening", "vulnerability disclosure",
                          "CIS benchmark", "network segmentation", "least privilege", "security baseline"]},
}

# The only hosts a self-learning pass reads (owner, 6 Dec 2026: "safe and trusted source"): reference works,
# standards bodies, vulnerability databases and the official documentation of software Janus runs. A host matches
# when it is one of these names or a subdomain of one (never a look-alike such as "evil-wikipedia.org").
TRUSTED_HOSTS = frozenset({
    # reference works and standards
    "wikipedia.org", "rfc-editor.org", "ietf.org", "w3.org", "nist.gov", "iso.org", "axelos.com",
    # vulnerability databases and advisories
    "owasp.org", "mitre.org", "cve.org", "cisa.gov", "first.org", "snyk.io", "osv.dev",
    # operating systems, kernels and manuals
    "man7.org", "kernel.org", "ubuntu.com", "debian.org", "redhat.com", "archlinux.org", "freebsd.org",
    "openbsd.org", "openssh.com", "openssh.org",
    # languages and toolchains
    "python.org", "pypi.org", "nodejs.org", "hexdocs.pm", "elixir-lang.org", "erlang.org", "nim-lang.org",
    "rust-lang.org", "go.dev", "git-scm.com", "docker.com", "kubernetes.io", "gnu.org",
    # infrastructure and services Janus works with
    "proxmox.com", "openwrt.org", "samba.org", "tailscale.com", "wireguard.com", "postgresql.org", "mysql.com",
    "mariadb.org", "sqlite.org", "surrealdb.com", "nginx.org", "apache.org", "isc.org", "nlnetlabs.nl",
    "atlassian.com", "learn.microsoft.com", "docs.github.com", "cloud.google.com", "docs.aws.amazon.com",
})
# The reference site asked with ``site:`` when a search returned nothing trusted, per domain.
FALLBACK_SITE = {"pentest": "owasp.org"}
DEFAULT_FALLBACK_SITE = "wikipedia.org"
NEED_RETRY_SECONDS = 7 * 86400

# Hosts whose pages are not reference material (social, paste, short links, content farms that block reading).
DENIED_HOSTS = re.compile(r"(^|\.)(facebook|instagram|tiktok|twitter|x|reddit|pinterest|linkedin|youtube|pastebin|"
                          r"bit|tinyurl|t|medium|quora)\.(com|ly|co|net|org)$")
TERM = re.compile(r"[A-Za-z][A-Za-z0-9+#./-]{2,40}")
STOP = frozenset("""about above after again against also among another because before being below between both
could does doing during each either every first from further have having here into itself just like many more
most much must never only other over same should since some such than that their them then there these they
this those through under until upon very want were what when where which while whose will with within without
would your yours using used uses use also make made makes may might one two three can how why who the and for
are but not you all any its our out was has had his her him she get got via per see new""".split())


@dataclass(frozen=True)
class Gap:
    domain: str
    term: str
    query: str
    source: str = "curriculum"          # "need": from Janus's own findings; "curriculum": a seed term


def trusted_host(host: str) -> bool:
    """True for a trusted name itself or any subdomain of it; never for a look-alike or an embedded name."""
    host = (host or "").lower().rstrip(".")
    return bool(host) and any(host == name or host.endswith("." + name) for name in TRUSTED_HOSTS)


_RULE_WORD = re.compile(r"(?<=[a-z])(?=[A-Z])|[^A-Za-z0-9]+")
_PRODUCT = re.compile(r"[A-Za-z][A-Za-z0-9._+-]{1,40}(?: [0-9][0-9A-Za-z._+-]{0,20})?")


def _clean(text: str, limit: int = MAX_QUERY_CHARS) -> str:
    """Letters, digits and a few separators only, lower-cased, one line: a query trusted code can stand behind."""
    words = re.findall(r"[a-z0-9][a-z0-9.+-]*", (text or "").lower())
    return " ".join(words)[:limit].strip()


# Snyk Code rule names that are abbreviations, spelled out (live 6 Dec 2026: "python/PT" searched "pt python" and
# read an unrelated package's page). A name of three letters or fewer that is not listed here makes no query.
_RULE_ABBREVIATIONS = {
    "pt": "path traversal", "xss": "cross site scripting", "sqli": "sql injection", "redos": "regular expression "
    "denial of service", "ssrf": "server side request forgery", "xxe": "xml external entity", "csrf": "cross site "
    "request forgery", "dos": "denial of service", "rce": "remote code execution", "idor": "insecure direct object "
    "reference", "nosqli": "nosql injection", "lfi": "local file inclusion", "jwt": "json web token validation",
}


def _rule_topic(rule: str) -> str:
    """``python/CommandInjection`` -> ``command injection python`` (a Snyk Code rule id, split into words)."""
    language, _, name = str(rule or "").partition("/")
    if not name:
        return ""
    spelled = _RULE_ABBREVIATIONS.get(name.lower())
    if spelled is None and len(name) <= 3:
        return ""
    words = spelled.split() if spelled else [word for word in _RULE_WORD.split(name) if word]
    return _clean(" ".join(words + [language]))


def needs_from_records(state: Path) -> list[Gap]:
    """What Janus's own findings show it lacks, as queries trusted code writes (most pressing first).

    ``state`` is the continual state folder (``snyk/triage/*.json``, ``scans/findings.json``). Missing or
    unreadable records mean no needs, never an error.
    """
    state = Path(state)
    needs: list[Gap] = []
    seen: set[str] = set()

    def add(term: str, query: str) -> None:
        query = _clean(query)
        if term and query and query not in seen:
            seen.add(query)
            needs.append(Gap(domain="pentest", term=term[:80], query=query, source="need"))

    for path in sorted((state / "snyk" / "triage").glob("*.json")):
        try:
            triage = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(triage, dict):
            continue
        for finding in triage.get("code") or []:
            if not isinstance(finding, dict) or finding.get("verdict") not in {"real", "unsure"} \
                    or finding.get("level") not in {"error", "warning"} \
                    or re.search(r"(^|/)tests?/|(^|/)test_", str(finding.get("file") or "")):
                continue
            topic = _rule_topic(finding.get("rule"))
            if topic:
                add(topic, f"{topic} security")
        for advisory in triage.get("dependencies") or []:
            if not isinstance(advisory, dict) or advisory.get("severity") not in {"critical", "high"}:
                continue
            package, title = _clean(str(advisory.get("package") or ""), 40), _clean(str(advisory.get("title") or ""), 70)
            if package and title:
                add(f"{package}: {title}", f"{package} {title} vulnerability")
    try:
        scans = json.loads((state / "scans" / "findings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        scans = {}
    for finding in (scans.values() if isinstance(scans, dict) else []):
        product = str((finding or {}).get("product") or "") if isinstance(finding, dict) else ""
        match = _PRODUCT.match(product.strip())
        if match and match.group(0) == product.strip()[:len(match.group(0))] and not re.search(r"[<>\"'`]", product):
            add(match.group(0), f"{match.group(0)} security advisories")
    return needs

def _words(text: str) -> list[str]:
    words = [word.lower().strip("./-") for word in TERM.findall(text or "")]
    return [word for word in words if len(word) > 2 and word not in STOP]


def terms_of(text: str) -> Counter:
    """Words and short phrases (bigrams) of a text, lower-cased, stop words out."""
    words = _words(text)
    counts = Counter(words)
    counts.update(f"{first} {second}" for first, second in zip(words, words[1:]))
    return counts


def term_keys(term: str) -> list[str]:
    """The corpus entries a term is counted by: the word itself, or every two-word phrase of a longer term
    (normalized exactly as a page's text is, so a seed like "change advisory board" can become known)."""
    words = _words(term)
    if len(words) <= 1:
        return words
    return [f"{first} {second}" for first, second in zip(words, words[1:])]


class Vocabulary:
    """Janus's own word corpus: every term met, how often, and in which domain; saved atomically."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self.counts: Counter = Counter({key: int(value) for key, value in (data.get("counts") or {}).items()
                                        if isinstance(value, int)})
        self.studied: dict[str, float] = {key: float(value) for key, value in (data.get("studied") or {}).items()}
        self.gaps_tried: dict[str, float] = {key: float(value) for key, value in (data.get("gaps_tried") or {}).items()}

    def known(self, term: str) -> bool:
        keys = term_keys(term)
        return bool(keys) and min(self.counts.get(key, 0) for key in keys) >= KNOWN_AT

    def learn(self, text: str) -> int:
        """Add a kept page's terms; returns how many terms were new."""
        found = terms_of(text)
        new = sum(1 for term in found if term not in self.counts)
        self.counts.update(found)
        if len(self.counts) > MAX_VOCABULARY:
            self.counts = Counter(dict(self.counts.most_common(MAX_VOCABULARY)))
        return new

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps({"counts": dict(self.counts.most_common()), "studied": self.studied,
                                         "gaps_tried": self.gaps_tried}, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.path)

    def next_gap(self, *, now: float, retry_after: float = 7 * 86400, needs: list[Gap] | None = None) -> Gap | None:
        """Janus's own first need not studied this week, else the least recently studied domain's first term Janus
        does not know yet (not tried in the last week)."""
        for need in needs or []:
            tried = self.gaps_tried.get(f"need:{need.query}")
            if tried is None or now - tried >= NEED_RETRY_SECONDS:
                return need
        for domain in sorted(DOMAINS, key=lambda name: (self.studied.get(name, 0.0), name)):
            spec = DOMAINS[domain]
            for term in spec["seeds"]:
                key = f"{domain}:{term.lower()}"
                if self.known(term) or (key in self.gaps_tried and now - self.gaps_tried[key] < retry_after):
                    continue
                query = f"{term} {spec['context']}"[:MAX_QUERY_CHARS]
                return Gap(domain=domain, term=term, query=query)
        return None

    def mark_studied(self, gap: Gap, *, now: float) -> None:
        if gap.source == "need":
            self.gaps_tried[f"need:{gap.query}"] = now
            return
        self.studied[gap.domain] = now
        self.gaps_tried[f"{gap.domain}:{gap.term.lower()}"] = now


def search_urls(payload: dict, *, limit: int = PAGES_PER_PASS) -> list[str]:
    """HTTPS result URLs of a SearXNG JSON answer: deny-listed hosts out, one per host, at most ``limit``."""
    chosen, hosts = [], set()
    for result in payload.get("results") or []:
        url = str(result.get("url") or "")
        try:
            parts = urlsplit(url)
        except ValueError:
            continue
        host = (parts.hostname or "").lower()
        if parts.scheme != "https" or not host or parts.username or parts.password or DENIED_HOSTS.search(host) \
                or not trusted_host(host) or host in hosts or parts.query or len(url) > 500:
            continue
        hosts.add(host)
        chosen.append(f"https://{host}{parts.path or '/'}")
        if len(chosen) >= limit:
            break
    return chosen


def _payload(answer: Any) -> dict:
    return answer if isinstance(answer, dict) else {}


def search_private(query: str, *, timeout: float = 30.0) -> dict:
    """One JSON query to Janus's private SearXNG (loopback only); raises OSError when it does not answer."""
    import httpx

    if not query or len(query) > MAX_QUERY_CHARS:
        raise ValueError("a search query is one short line")
    try:
        response = httpx.get(SEARCH_URL, params={"q": query, "format": "json", "safesearch": 1},
                             timeout=timeout, trust_env=False)
    except httpx.HTTPError as error:
        raise OSError(f"the private search did not answer ({type(error).__name__})") from None
    if response.status_code != 200:
        raise OSError(f"the private search answered {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise OSError("the private search answered something that is not JSON") from None


class SelfLearner:
    """One idle self-learning pass at a time (the controller decides when; this decides what and how)."""

    def __init__(self, directory: Path, *, store, ledger, owner: str,
                 search: Callable[[str], dict] = search_private,
                 crawl: Callable[..., Any] = crawl_site, training_text: Path = TRAINING_TEXT,
                 clock: Callable[[], float] = time.time, records: Path | None = None):
        self.directory = Path(directory)
        self.store, self.ledger, self.owner = store, ledger, owner
        self.search, self.crawl, self.training_text, self.clock = search, crawl, Path(training_text), clock
        # The continual state folder whose findings say what Janus needs (None: the seed curriculum only).
        self.records = Path(records) if records is not None else None
        self.vocabulary = Vocabulary(self.directory / "vocabulary.json")

    def _trusted_urls(self, gap: Gap) -> list[str]:
        """Trusted result pages for the gap: the plain query, then once more on the domain's reference site."""
        urls = search_urls(_payload(self.search(gap.query)))
        if urls:
            return urls
        site = FALLBACK_SITE.get(gap.domain, DEFAULT_FALLBACK_SITE)
        return search_urls(_payload(self.search(f"{gap.query[:MAX_QUERY_CHARS - 6 - len(site)]} site:{site}")))

    async def learn_once(self) -> dict:
        if self.ledger.paused() is not None:
            return {"outcome": "paused"}
        now = self.clock()
        needs = needs_from_records(self.records) if self.records is not None else []
        gap = self.vocabulary.next_gap(now=now, needs=needs)
        if gap is None:
            return {"outcome": "nothing_to_learn"}
        base = {"domain": gap.domain, "term": gap.term, "source": gap.source}
        try:
            urls = self._trusted_urls(gap)
        except (OSError, ValueError) as error:
            # Not studied: the same gap is tried again when the search answers.
            return {**base, "outcome": "search_unavailable", "reason": str(error)[:200]}
        kept, skipped, texts = [], 0, []
        limits = CrawlLimits(max_pages=PAGES_PER_SITE, max_depth=1, max_page_bytes=600_000,
                             max_total_bytes=900_000, request_timeout=15.0, total_timeout=45.0)
        for url in urls:
            try:
                origin = origin_of(urlsplit(url))
                if origin is None:
                    raise ValueError("not a web address")
                # Each result is read on its own site only, through the crawler's robots.txt, address policy and
                # size rules; public internet addresses only.
                crawled = await self.crawl(url, CrawlAccess(origins=frozenset({origin})), limits)
                # The crawler hands each page's stored text to the admission (as auto_crawl does).
                crawled.withhold(lambda stored: sensitive_content(stored) is None)
            except (CrawlError, OSError, ValueError):
                skipped += 1
                continue
            if not crawled.pages:
                skipped += 1
                continue
            kept.append((url, crawled))
            texts.append(crawled.corpus())
        self.vocabulary.mark_studied(gap, now=now)
        origin = "need: " if gap.source == "need" else ""
        if not kept:
            self.vocabulary.save()
            self.ledger.record("self_learning_pass", subject=f"{gap.domain}: {gap.term}",
                               reason=f"{origin}searched; no trusted page could be read ({skipped} skipped)")
            return {**base, "outcome": "nothing_read", "pages": 0, "skipped": skipped}
        text = "\n\n".join(texts)
        new_terms = self.vocabulary.learn(text)
        self.vocabulary.save()
        trainable = append_trainable(self.training_text, [page for _url, crawled in kept for page in crawled.pages])
        self.store.dataset(self.owner, name=f"{gap.term} (self-learning, {gap.domain})"[:120], text=text,
                           source=kept[0][0], license="Reference only: read by Janus's idle self-learning within "
                                                       "each site's robots.txt",
                           purpose="rag", reviewed=True,
                           crawl={"automatic": True, "self_learning": True, "domain": gap.domain, "term": gap.term,
                                  "need": gap.source == "need", "pages": [url for url, _ in kept]})
        self.ledger.record("self_learning_pass", subject=f"{gap.domain}: {gap.term}",
                           reason=f"{origin}{len(kept)} pages kept as reference, {trainable} licensed for training, "
                                  f"{new_terms} new terms, {skipped} skipped")
        return {**base, "outcome": "learned", "pages": len(kept), "skipped": skipped, "new_terms": new_terms,
                "trainable": trainable}
