"""Owner answer 7 (2 Dec 2026): "Training data too, where the licence allows it".

A crawled page may become training material only when the page itself declares a licence on a strict
allow-list (CC-BY, CC-BY-SA, CC0, MIT, Apache-2.0, BSD-2/3-Clause), read from its markup: <link rel="license">,
<meta name="license"> or a "SPDX-License-Identifier:" line in a plain-text page. Anything else, a page with no
clear licence, a non-commercial or no-derivatives licence included, stays RAG-only. Each kept page records its
source address and licence.
"""
import pytest

from services.knowledge.crawler import CrawledPage, _Readable
from services.knowledge.licences import TRAINABLE, page_licence, trainable_pages


def parsed(html: str) -> _Readable:
    parser = _Readable()
    parser.feed(html)
    parser.close()
    return parser


@pytest.mark.parametrize("markup, licence", [
    ('<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">', "CC-BY-4.0"),
    ('<link rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/deed.en">', "CC-BY-SA-4.0"),
    ('<a rel="license" href="http://creativecommons.org/publicdomain/zero/1.0/">CC0</a>', "CC0-1.0"),
    ('<meta name="license" content="MIT">', "MIT"),
    ('<meta name="dcterms.license" content="Apache-2.0">', "Apache-2.0"),
    ('<link rel="license" href="https://opensource.org/license/bsd-3-clause">', "BSD-3-Clause"),
    ('<link rel="license" href="https://creativecommons.org/licenses/by-nc/4.0/">', None),     # non-commercial
    ('<link rel="license" href="https://creativecommons.org/licenses/by-nd/4.0/">', None),     # no derivatives
    ('<meta name="license" content="All rights reserved">', None),
    ('<p>Licensed under CC-BY 4.0</p>', None),                     # prose is not a declaration
    ("", None),
])
def test_only_a_declared_allow_listed_licence_counts(markup, licence):
    page = parsed(f"<html><head><title>t</title></head><body>{markup}<p>text</p></body></html>")
    assert page_licence(page.licences) == licence


def test_two_different_declarations_on_one_page_are_not_clear():
    page = parsed('<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">'
                  '<meta name="license" content="Proprietary">')
    assert page_licence(page.licences) is None


def test_a_plain_text_page_may_declare_an_spdx_identifier_in_its_first_lines():
    assert page_licence([], text="# SPDX-License-Identifier: Apache-2.0\nkubectl get pods") == "Apache-2.0"
    assert page_licence([], text=("x\n" * 40) + "SPDX-License-Identifier: MIT") is None   # too far down


def test_trainable_pages_keep_source_and_licence_and_drop_the_rest():
    pages = [CrawledPage("https://docs.example/a", "A", "alpha", licence="CC-BY-4.0"),
             CrawledPage("https://docs.example/b", "B", "beta", licence=None),
             CrawledPage("https://docs.example/c", "C", "gamma", licence="MIT")]
    kept = trainable_pages(pages)
    assert [(item["source"], item["license"]) for item in kept] == [("https://docs.example/a", "CC-BY-4.0"),
                                                                   ("https://docs.example/c", "MIT")]
    assert kept[0]["text"] == "alpha" and kept[0]["title"] == "A"
    assert {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause",
            "BSD-3-Clause"} <= TRAINABLE


def test_licensed_pages_of_a_crawl_are_kept_as_a_training_text_with_one_line_of_provenance_each(tmp_path):
    """The crawler's licensed pages land in one append-only text file of the continual corpus (a governed local
    `text` source, hub training), each page under a header naming its address and licence; the same page twice
    is kept once; an unlicensed page never lands."""
    from services.knowledge.licences import append_trainable

    corpus = tmp_path / "crawl-licensed.txt"
    first = [CrawledPage("https://docs.example/a", "A", "alpha text", licence="CC-BY-4.0"),
             CrawledPage("https://docs.example/b", "B", "beta text", licence=None)]
    assert append_trainable(corpus, first) == 1
    assert append_trainable(corpus, first) == 0                           # same page: kept once
    second = [CrawledPage("https://docs.example/c", "C", "gamma text", licence="MIT")]
    assert append_trainable(corpus, second) == 1
    text = corpus.read_text(encoding="utf-8")
    assert "Source: https://docs.example/a | License: CC-BY-4.0" in text and "alpha text" in text
    assert "beta text" not in text and "gamma text" in text
