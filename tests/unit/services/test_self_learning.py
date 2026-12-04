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
        {"url": "https://docs.example.org/itil/incident"},
        {"url": "https://docs.example.org/itil/problem"},          # same host: skipped
        {"url": "http://plain.example.net/page"},                    # not HTTPS
        {"url": "https://www.reddit.com/r/sysadmin/x"},              # social
        {"url": "https://pastebin.com/abc"},                         # paste
        {"url": "https://bit.ly/xyz"},                               # short link
        {"url": "https://user:pw@evil.example.com/"},                # credentials in the address
        {"url": "https://wiki.example.com/page?id=4"},               # a query: not a stable page
        {"url": "https://kb.example.io/dns/dnssec"},
        {"url": "https://third.example.dev/a"},
        {"url": "https://fourth.example.dev/b"},
    ]}
    assert search_urls(payload, limit=3) == ["https://docs.example.org/itil/incident",
                                             "https://kb.example.io/dns/dnssec", "https://third.example.dev/a"]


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
        return {"results": [{"url": "https://docs.example.org/itsm/incident"},
                            {"url": "https://kb.example.com/cmdb"}]}

    async def crawl(url, access, limits=None):
        read.append((url, sorted(access.origins), limits.max_pages))
        licensed = "kb.example.com" in url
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
        ("https://docs.example.org/itsm/incident", ["https://docs.example.org"]),
        ("https://kb.example.com/cmdb", ["https://kb.example.com"])]
    assert all(pages <= self_learning.PAGES_PER_SITE for _url, _origins, pages in read)
    # Reference knowledge for the machine, recorded with where each page came from.
    [(owner, fields)] = store.datasets
    assert owner == "machine" and fields["purpose"] == "rag" and fields["reviewed"] is True
    assert "self-learning" in fields["name"] and fields["crawl"]["automatic"] is True
    # Only the licensed page became training text.
    training = (tmp_path / "crawl-licensed.txt").read_text(encoding="utf-8")
    assert "kb.example.com" in training and "docs.example.org" not in training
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
        if "docs.example.org" in url:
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
        if "docs.example.org" in url:
            crawled.pages[0].text += " password=hunter2"
        return crawled

    learner.crawl = leaky
    result = asyncio.run(learner.learn_once())
    assert result["pages"] == 1 and result["skipped"] == 1
    assert "hunter2" not in store.datasets[0][1]["text"]
