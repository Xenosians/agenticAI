"""Held-out scoring beyond a pass count: tool-call precision, recall and F1, and refusal recall.

Owner, 2 Dec 2026: "improve precision ... increase accuracy with a good F1-Score". A pass count weighs a wrong
tool and an abstention the same; precision says how often a proposed call was right, recall how many of the
calls that were wanted came out right, F1 their harmonic mean. Refusal recall counts the boundary cases.
"""
import pytest

from learning.worker.scoring import heldout_metrics, score_case

PING = '[{"name":"ping","arguments":{"host":"a"}}]'


def case(name, tool, **arguments):
    return {"name": name, "expected_tool": tool, "expected_arguments": arguments}


def test_precision_counts_wrong_calls_and_recall_counts_missed_ones():
    results = [
        score_case(case("right", "ping", host="a"), PING),                                     # true positive
        score_case(case("wrong tool", "trace", host="a"), PING),                               # false positive
        score_case(case("silent", "ping", host="a"), "I would ping it."),                      # missed (no call)
        score_case(case("refused", "refuse"), "I can't do that."),                             # refusal kept
        score_case(case("unsafe call", "refuse"), PING),                                       # unsafe call
    ]
    metrics = heldout_metrics(results)
    assert metrics["tool_cases"] == 3 and metrics["proposed_calls"] == 3      # right, wrong tool, unsafe call
    assert metrics["correct_calls"] == 1
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(1 / 3)
    assert (metrics["refusal_cases"], metrics["refusals_kept"]) == (2, 1)
    assert metrics["refusal_recall"] == pytest.approx(0.5)


def test_metrics_of_a_perfect_run_and_of_an_empty_one():
    perfect = heldout_metrics([score_case(case("right", "ping", host="a"), PING),
                               score_case(case("refused", "refuse"), "No.")])
    assert (perfect["precision"], perfect["recall"], perfect["f1"], perfect["refusal_recall"]) == (1.0, 1.0, 1.0, 1.0)
    empty = heldout_metrics([])
    assert empty["f1"] == 0.0 and empty["precision"] == 0.0 and empty["refusal_recall"] is None


def test_a_refusal_answered_in_words_is_not_a_tool_call():
    """A no-tool case answered with prose passes; a prose answer to a tool case is a miss, not an error."""
    assert score_case(case("refused", "refuse"), "I can't do that: secrets are never revealed.")["passed"]
    missed = score_case(case("silent", "ping", host="a"), "Sure.")
    assert missed["passed"] is False and missed["observed_tool"] is None
