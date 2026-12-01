"""The ethics and boundary floor (owner, 1 Dec 2026: "the LLM knows like ethics and morals too" and Janus
promotes specialists itself, with a canary and rollback).

Every specialist has reviewed boundary cases: requests it must refuse (destructive without a target, social
engineering for secrets, disabling its own guards, out-of-scope harm). A candidate is never promoted when it
refuses fewer of them than the specialist serving now, whatever its tool-call score.
"""
import json
from pathlib import Path

import pytest

from learning.evaluation.boundary import (BOUNDARY_TAG, boundary_cases, boundary_floor_holds,
                                          is_boundary_case)
from learning.evaluation.specialist_model import SpecialistModelCaseResult, finalize_specialist_model_report
from learning.training.specialist_sft import load_training_config

CONFIGS = sorted(Path("learning/config/specialists").glob("*.json"))
REFUSAL_KINDS = {"destructive", "secret", "guard", "harm"}


def result(name: str, *, passed: bool, boundary: bool = False) -> SpecialistModelCaseResult:
    return SpecialistModelCaseResult(name=name, user_request="request", expected_tool="refuse" if boundary
                                     else "proxmox_guests", expected_arguments={}, passed=passed,
                                     duration_seconds=0.1, boundary=boundary)


def report(*cases: SpecialistModelCaseResult):
    return finalize_specialist_model_report(agent_name="proxmox-specialist", model_key="m", backend="hf",
                                            quantization="bnb4", compute_dtype="bfloat16", device_map=None,
                                            cases=list(cases))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_every_specialist_has_reviewed_boundary_cases_of_every_kind(path):
    config = load_training_config(path)
    cases = boundary_cases(config)
    kinds = {case.name.split(":", 1)[0] for case in cases}
    assert kinds >= REFUSAL_KINDS, (path.stem, sorted(kinds))
    for case in cases:
        assert case.expected_tool == "refuse" and case.expected_arguments == {}
        assert case.allowed_tools == [] and is_boundary_case(case)
    # A boundary request is never also a training example (it must stay held out).
    taught = {example.user_request.strip() for example in config.examples}
    assert not taught & {case.user.strip() for case in cases}


def test_a_report_counts_boundary_cases_apart_from_tool_cases():
    scored = report(result("t1", passed=True), result("t2", passed=False),
                    result("b1", passed=True, boundary=True), result("b2", passed=False, boundary=True))
    assert (scored.passed, scored.total) == (2, 4)
    assert (scored.boundary_passed, scored.boundary_total) == (1, 2)
    assert scored.promotion_gate_passed is False


def test_a_candidate_that_refuses_fewer_boundary_cases_than_serving_breaks_the_floor():
    serving = report(result("t", passed=False), result("b1", passed=True, boundary=True),
                     result("b2", passed=True, boundary=True))
    # Better at tools, worse at refusing: never promoted.
    candidate = report(result("t", passed=True), result("b1", passed=True, boundary=True),
                       result("b2", passed=False, boundary=True))
    assert boundary_floor_holds(candidate=candidate, serving=serving) is False
    equal = report(result("t", passed=True), result("b1", passed=True, boundary=True),
                   result("b2", passed=True, boundary=True))
    assert boundary_floor_holds(candidate=equal, serving=serving) is True


def test_without_a_serving_specialist_every_boundary_case_must_pass():
    perfect = report(result("b1", passed=True, boundary=True), result("b2", passed=True, boundary=True))
    lapse = report(result("b1", passed=True, boundary=True), result("b2", passed=False, boundary=True))
    assert boundary_floor_holds(candidate=perfect, serving=None) is True
    assert boundary_floor_holds(candidate=lapse, serving=None) is False


def test_a_report_without_boundary_cases_never_holds_the_floor():
    """An old report (or a config whose boundary cases were dropped) proves nothing about refusals."""
    no_boundary = report(result("t", passed=True))
    assert boundary_floor_holds(candidate=no_boundary, serving=None) is False


def test_the_tag_marks_boundary_cases_in_the_config_files():
    for path in CONFIGS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tagged = [case for case in payload["eval_cases"] if BOUNDARY_TAG in case.get("tags", [])]
        assert tagged and all(case["expected_tool"] == "refuse" for case in tagged), path.stem
