"""Idle self-learning from the internet (owner, 3 Dec 2026: "constantly search the internet (if idle) then if they
found something that they don't understand yet that are beneficial to the ITSM stuff, code, Network, DBM, Server,
CI/CD or even pentest all of it safely ofc, they can learn it themselves and well corpusing words too"; answer 1:
"Its own private SearXNG search on Blackhawk ... robots.txt respected; licensed pages may train, the rest stays RAG
only (your 2 Dec rule)").

One pass: find the next gap in Janus's own vocabulary (least recently studied domain first), search the private
SearXNG for it, read a few HTTPS result pages through the existing crawler (robots.txt, address policy, sensitive
content admission), keep them as reference knowledge, append only licensed pages to the training text, grow the
vocabulary, and record it in the automation ledger. Nothing comes from a model."""
import asyncio
import json

import pytest

from learning.continual.automation.ledger import AutomationLedger
from services.knowledge import self_learning
from services.knowledge.self_learning import DOMAINS, KNOWN_AT, SelfLearner, Vocabulary, search_urls, terms_of


def test_terms_are_words_and_two_word_phrases_without_stop_words():
    counts = terms_of("The change advisory board approves a normal change.")
    assert counts["change"] == 2 and counts["advisory board"] == 1 and "the" not in counts


def test_the_next_gap_comes_from_the_least_recently_studied_domain_and_skips_what_janus_knows(tmp_path):
    vocabulary = Vocabulary(tmp_path / "vocabulary.json")
    first = vocabulary.next_gap(now=1000.0)
    assert first.domain in DOMAINS and first.term == DOMAINS[first.domain]["seeds"][0]
    vocabulary.mark_studied(first, now=1000.0)
    second = vocabulary.next_gap(now=1001.0)
    assert second.domain != first.domain                     # every domain gets its turn
    for _ in range(KNOWN_AT):
        vocabulary.learn(DOMAINS[second.domain]["seeds"][0])
    assert vocabulary.next_gap(now=1001.0).term != DOMAINS[second.domain]["seeds"][0]


def test_a_gap_tried_this_week_is_not_searched_again(tmp_path):
    vocabulary = Vocabulary(tmp_path / "vocabulary.json")
    gap = vocabulary.next_gap(now=1000.0)
    vocabulary.mark_studied(gap, now=1000.0)
    for other in DOMAINS:                                    # every other domain studied later: gap's is next
        if other != gap.domain:
            vocabulary.studied[other] = 2000.0
    again = vocabulary.next_gap(now=3000.0)
    assert again.domain == gap.domain and again.term == DOMAINS[gap.domain]["seeds"][1]
    week_later = vocabulary.next_gap(now=1000.0 + 7 * 86400 + 1)
    assert (week_later.domain, week_later.term) == (gap.domain, gap.term)


def test_a_term_of_three_words_can_become_known(tmp_path):
    vocabulary = Vocabulary(tmp_path / "vocabulary.json")
    for _ in range(KNOWN_AT):
        vocabulary.learn("The change advisory board meets weekly.")
    assert vocabulary.known("change advisory board") and not vocabulary.known("major incident")


def test_the_vocabulary_survives_a_restart(tmp_path):
    vocabulary = Vocabulary(tmp_path / "vocabulary.json")
    assert vocabulary.learn("Point-in-time recovery restores a database to a moment.") > 0
    vocabulary.save()
    again = Vocabulary(tmp_path / "vocabulary.json")
    assert again.counts == vocabulary.counts


def test_search_results_keep_https_pages_one_per_host_and_never_social_paste_or_short_links():
    payload = {"results": [
        {"url": "https://en.wikipedia.org/wiki/Incident_management"},
        {"url": "https://en.wikipedia.org/wiki/Problem_management"},  # same host: skipped
        {"url": "http://man7.org/linux/man-pages/man8/ip.8.html"},     # not HTTPS
        {"url": "https://www.reddit.com/r/sysadmin/x"},              # social
        {"url": "https://pastebin.com/abc"},                         # paste
        {"url": "https://bit.ly/xyz"},                               # short link
        {"url": "https://user:pw@cwe.mitre.org/"},                   # credentials in the address
        {"url": "https://docs.python.org/3/library?id=4"},           # a query: not a stable page
        {"url": "https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html"},
        {"url": "https://cwe.mitre.org/data/definitions/78.html"},
        {"url": "https://www.rfc-editor.org/rfc/rfc4033"},
    ]}
    assert search_urls(payload, limit=3) == [
        "https://en.wikipedia.org/wiki/Incident_management",
        "https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html",
        "https://cwe.mitre.org/data/definitions/78.html"]


# ---- trusted sources only (owner, 6 Dec 2026: "safe and trusted source") ------------------------------------

def test_only_documentation_standards_and_vulnerability_sites_are_read():
    payload = {"results": [
        {"url": "https://www.scribd.com/document/1/escalation-matrix"},     # a document dump
        {"url": "https://www.brocent.com/blog/escalation-matrix"},          # a vendor blog
        {"url": "https://evil-wikipedia.org/wiki/x"},                        # looks alike, is not
        {"url": "https://wikipedia.org.attacker.example/wiki/x"},           # trusted name inside another host
        {"url": "https://nvd.nist.gov/vuln/detail/CVE-2025-1"},
        {"url": "https://ubuntu.com/security/notices/USN-1"},
        {"url": "https://www.openssh.com/releasenotes.html"},
    ]}
    assert search_urls(payload, limit=5) == ["https://nvd.nist.gov/vuln/detail/CVE-2025-1",
                                             "https://ubuntu.com/security/notices/USN-1",
                                             "https://www.openssh.com/releasenotes.html"]
    assert self_learning.trusted_host("en.wikipedia.org") and self_learning.trusted_host("wikipedia.org")
    assert not self_learning.trusted_host("evil-wikipedia.org") and not self_learning.trusted_host("")


# ---- needs first: what Janus's own records show it lacks (owner, 6 Dec 2026: "can the LLM actually like search for
# what it needs itself") ----------------------------------------------------------------------------------------

def _records(tmp_path, *, triage=None, scans=None):
    state = tmp_path / "continual"
    (state / "snyk/triage").mkdir(parents=True)
    (state / "scans").mkdir(parents=True)
    (state / "snyk/triage/ai.json").write_text(json.dumps(triage or {
        "sha": "a" * 40, "complete": True,
        "code": [
            {"rule": "python/CommandInjection", "level": "error", "verdict": "unsure", "file": "api/x.py"},
            {"rule": "python/CommandInjection", "level": "warning", "verdict": "unsure", "file": "api/y.py"},
            {"rule": "python/TarSlip", "level": "warning", "verdict": "false_positive", "file": "api/z.py"},
            {"rule": "python/PT", "level": "note", "verdict": "unsure", "file": "api/w.py"},
            {"rule": "python/Ssrf", "level": "error", "verdict": "unsure", "file": "tests/unit/test_x.py"}],
        "dependencies": [
            {"package": "accelerate", "severity": "high", "title": "Deserialization of Untrusted Data",
             "action": "no_fix", "version": "1.16.0"},
            {"package": "pypdf", "severity": "medium", "title": "Infinite loop", "action": "upgrade",
             "version": "6.21.4"}]}), encoding="utf-8")
    (state / "scans/findings.json").write_text(json.dumps(scans or {
        "f1": {"service": "ssh", "product": "OpenSSH 10.2p1 Ubuntu 2ubuntu3.8", "status": "open"},
        "f2": {"service": "http", "product": "<script>alert(1)</script>", "status": "open"}}), encoding="utf-8")
    return state


def test_needs_come_from_janus_own_findings_and_trusted_code_writes_every_query(tmp_path):
    needs = self_learning.needs_from_records(_records(tmp_path))
    queries = [need.query for need in needs]
    # A code finding judged real or unsure outside tests, by its rule; false positives, notes and test files are not.
    assert "command injection python security" in queries
    assert not any("tar" in query or "path traversal" in query or "ssrf" in query for query in queries)
    # A high dependency advisory by package and title; a medium one waits.
    assert "accelerate deserialization of untrusted data vulnerability" in queries
    assert not any("pypdf" in query for query in queries)
    # A product the lab scan saw, by name and version; markup is never a query.
    assert "openssh 10.2p1 security advisories" in queries
    assert not any("<" in query or "script" in query for query in queries)
    assert len(queries) == len(set(queries))                           # each need once
    assert all(need.domain == "pentest" for need in needs)
    assert all(len(query) <= self_learning.MAX_QUERY_CHARS for query in queries)


@pytest.mark.parametrize("rule, topic", [
    ("python/CommandInjection", "command injection python"),
    ("python/InsecureXmlParser", "insecure xml parser python"),
    # Snyk Code abbreviates some rules; live 6 Dec 2026 "python/PT" searched "pt python" and read the page of an
    # unrelated package (ptpython). Known abbreviations are spelled out; an unknown short one is no query at all.
    ("python/PT", "path traversal python"),
    ("python/ReDoS", "regular expression denial of service python"),
    ("javascript/XSS", "cross site scripting javascript"),
    ("python/Sqli", "sql injection python"),
    ("python/Qz", ""),
    ("", ""),
])
def test_a_snyk_rule_becomes_a_topic_in_plain_words(rule, topic):
    assert self_learning._rule_topic(rule) == topic


def test_missing_or_unreadable_records_mean_no_needs(tmp_path):
    assert self_learning.needs_from_records(tmp_path / "nothing-here") == []
    state = tmp_path / "broken"
    (state / "snyk/triage").mkdir(parents=True)
    (state / "snyk/triage/ai.json").write_text("{not json", encoding="utf-8")
    assert self_learning.needs_from_records(state) == []


def test_a_need_is_studied_before_the_curriculum_and_not_again_the_same_week(tmp_path):
    vocabulary = Vocabulary(tmp_path / "vocabulary.json")
    needs = self_learning.needs_from_records(_records(tmp_path))
    first = vocabulary.next_gap(now=1000.0, needs=needs)
    assert first.query == needs[0].query and first.source == "need"
    vocabulary.mark_studied(first, now=1000.0)
    second = vocabulary.next_gap(now=1001.0, needs=needs)
    assert second.query == needs[1].query
    for need in needs[1:]:
        vocabulary.mark_studied(need, now=1001.0)
    curriculum = vocabulary.next_gap(now=1002.0, needs=needs)
    assert curriculum.source == "curriculum"                          # every need studied: back to the seeds
    assert vocabulary.next_gap(now=1000.0 + 7 * 86400 + 1, needs=needs).query == needs[0].query


# ---- one pass on the real path, with the search and the crawler stood in ------------------------------------

class Page:
    def __init__(self, url, text, licence=None):
        self.url, self.text, self.licence, self.title = url, text, licence, url

    def stored(self):
        return f"Source: {self.url}\n{self.text}"


class Crawled:
    def __init__(self, pages):
        self.pages = pages

    def withhold(self, admissible):
        # As services/knowledge/crawler.py: the admission sees each page's stored text.
        self.pages = [page for page in self.pages if admissible(page.stored())]

    def corpus(self):
        return "\n\n".join(page.text for page in self.pages)

    def provenance(self):
        return {"pages": [page.url for page in self.pages]}


class Store:
    def __init__(self):
        self.datasets = []

    def dataset(self, owner, **fields):
        self.datasets.append((owner, fields))
        return {"id": f"d{len(self.datasets)}"}


@pytest.fixture
def learner(tmp_path, monkeypatch):
    ledger = AutomationLedger(tmp_path / "automation")
    store = Store()
    searched, read = [], []

    def search(query):
        searched.append(query)
        return {"results": [{"url": "https://en.wikipedia.org/wiki/Incident_management"},
                            {"url": "https://docs.python.org/3/library/logging.html"}]}

    async def crawl(url, access, limits=None):
        read.append((url, sorted(access.origins), limits.max_pages))
        licensed = "python.org" in url
        return Crawled([Page(url, "Incident management restores normal service operation quickly. "
                                  "A major incident gets its own procedure and a post-incident review.",
                             "CC-BY-4.0" if licensed else None)])

    monkeypatch.setattr(self_learning, "sensitive_content", lambda text: "secret" if "password=" in text else None)
    learner = SelfLearner(tmp_path / "self-learning", store=store, ledger=ledger, owner="machine",
                          search=search, crawl=crawl, training_text=tmp_path / "crawl-licensed.txt",
                          clock=lambda: 5000.0)
    return learner, store, ledger, searched, read, tmp_path


def test_one_pass_searches_a_gap_reads_pages_keeps_them_and_grows_the_vocabulary(learner):
    learner, store, ledger, searched, read, tmp_path = learner
    result = asyncio.run(learner.learn_once())
    assert result["outcome"] == "learned" and result["pages"] == 2 and result["new_terms"] > 0
    [query] = searched
    assert result["term"] in query and DOMAINS[result["domain"]]["context"] in query
    # Each page is read on its own site only, a few pages at most, through the crawler's access rules.
    assert [(url, origins) for url, origins, _ in read] == [
        ("https://en.wikipedia.org/wiki/Incident_management", ["https://en.wikipedia.org"]),
        ("https://docs.python.org/3/library/logging.html", ["https://docs.python.org"])]
    assert all(pages <= self_learning.PAGES_PER_SITE for _url, _origins, pages in read)
    # Reference knowledge for the machine, recorded with where each page came from.
    [(owner, fields)] = store.datasets
    assert owner == "machine" and fields["purpose"] == "rag" and fields["reviewed"] is True
    assert "self-learning" in fields["name"] and fields["crawl"]["automatic"] is True
    # Only the licensed page became training text.
    training = (tmp_path / "crawl-licensed.txt").read_text(encoding="utf-8")
    assert "python.org" in training and "wikipedia" not in training
    vocabulary = json.loads((tmp_path / "self-learning" / "vocabulary.json").read_text(encoding="utf-8"))
    assert vocabulary["counts"]["incident"] >= 2
    row = ledger.recent()[0]
    assert row["action"] == "self_learning_pass" and result["term"] in row["subject"]


def test_a_paused_owner_stops_self_learning(learner):
    learner, store, ledger, searched, read, _ = learner
    ledger.pause(by="owner", reason="test")
    assert asyncio.run(learner.learn_once())["outcome"] == "paused"
    assert searched == [] and read == [] and store.datasets == []


def test_search_down_is_waiting_not_an_error_and_the_gap_is_tried_again(learner):
    learner, store, ledger, searched, read, _ = learner

    def down(query):
        raise OSError("connection refused")

    learner.search = down
    result = asyncio.run(learner.learn_once())
    assert result["outcome"] == "search_unavailable" and store.datasets == []
    learner.search = lambda query: {"results": []}
    assert asyncio.run(learner.learn_once())["term"] == result["term"]     # not marked studied


def test_a_page_that_cannot_be_read_never_stops_the_pass(learner):
    learner, store, ledger, searched, read, _ = learner
    real = learner.crawl

    async def flaky(url, access, limits=None):
        if "wikipedia" in url:
            raise self_learning.CrawlError("crawl_robots_unavailable", "robots.txt unreadable")
        return await real(url, access, limits)

    learner.crawl = flaky
    result = asyncio.run(learner.learn_once())
    assert result["outcome"] == "learned" and result["pages"] == 1 and result["skipped"] == 1


def test_nothing_new_to_learn_is_a_quiet_outcome(learner):
    learner, store, ledger, searched, read, _ = learner
    for spec in DOMAINS.values():
        for term in spec["seeds"]:
            for _ in range(KNOWN_AT):
                learner.vocabulary.learn(term)
    assert asyncio.run(learner.learn_once())["outcome"] == "nothing_to_learn"
    assert searched == []


def test_the_search_url_is_the_local_private_instance_only():
    assert self_learning.SEARCH_URL.startswith("http://127.0.0.1:")


def test_a_page_with_a_credential_is_withheld(learner):
    learner, store, ledger, searched, read, _ = learner
    real = learner.crawl

    async def leaky(url, access, limits=None):
        crawled = await real(url, access, limits)
        if "wikipedia" in url:
            crawled.pages[0].text += " password=hunter2"
        return crawled

    learner.crawl = leaky
    result = asyncio.run(learner.learn_once())
    assert result["pages"] == 1 and result["skipped"] == 1
    assert "hunter2" not in store.datasets[0][1]["text"]


def test_with_no_trusted_result_one_more_search_asks_the_domains_reference_site(learner):
    learner, store, ledger, searched, read, _ = learner
    answers = iter([{"results": [{"url": "https://www.scribd.com/doc/1"}]},
                    {"results": [{"url": "https://en.wikipedia.org/wiki/Incident_management"}]}])
    learner.search = lambda query: (searched.append(query), next(answers))[1]
    result = asyncio.run(learner.learn_once())
    assert result["outcome"] == "learned" and result["pages"] == 1
    assert len(searched) == 2 and searched[1].startswith(searched[0]) and searched[1].endswith("site:wikipedia.org")
    assert [url for url, _origins, _pages in read] == ["https://en.wikipedia.org/wiki/Incident_management"]


def test_a_pass_studies_janus_own_need_first_and_records_where_it_came_from(learner, tmp_path):
    learner, store, ledger, searched, read, _ = learner
    learner.records = _records(tmp_path / "records")
    result = asyncio.run(learner.learn_once())
    assert result["outcome"] == "learned" and result["source"] == "need"
    assert searched[0] == "command injection python security"
    [(owner, fields)] = store.datasets
    assert fields["crawl"]["need"] is True and fields["crawl"]["term"] == result["term"]
    assert ledger.recent()[0]["reason"].startswith("need: ")
