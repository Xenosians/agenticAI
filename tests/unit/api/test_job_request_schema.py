"""The AI accepts exactly the job requests Phoenix's schema accepts (contract audit, 29 Dec 2026, D8).

A field the AI did not know was ignored without an error, so something a newer Phoenix sends could silently have no
effect. A new field therefore goes into the AI first, and Phoenix sends it afterwards.
"""
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from api.app import JobExecuteRequest

SCHEMA = (Path(__file__).resolve().parents[5]
          / "agenticBackend/itsm_backend/contracts/v1/internal/ai-job-execute-request.schema.json")
BASE = {"job_id": "a" * 32, "attempt": 1, "user_id": "user-1", "message": "Is the router up?"}
TURN = {"role": "assistant", "content": "Yes."}
SUBMISSION = "123e4567-e89b-42d3-a456-426614174000"
CASES = {
    "the smallest request": (BASE, True),
    "with its submission": ({**BASE, "submission_id": SUBMISSION}, True),
    "with an earlier turn": ({**BASE, "context": [TURN]}, True),
    "without a workflow": ({**BASE, "workflow_contract": None, "workflow_contract_hash": None}, True),
    "an unknown field": ({**BASE, "priority": "high"}, False),
    "an unknown field of a turn": ({**BASE, "context": [{**TURN, "model": "other"}]}, False),
    "the attempt as text": ({**BASE, "attempt": "1"}, False),
    "the attempt as true": ({**BASE, "attempt": True}, False),
    "a submission that is null": ({**BASE, "submission_id": None}, False),
    "a submission of another form": ({**BASE, "submission_id": "42"}, False),
    "more turns than allowed": ({**BASE, "context": [TURN] * 25}, False),
    "no message": ({**BASE, "message": ""}, False),
}


def accepted(request) -> bool:
    try:
        JobExecuteRequest.model_validate(request)
    except ValidationError:
        return False
    return True


@pytest.mark.parametrize("name", CASES)
def test_the_ai_judges_a_request_as_the_schema_does(name):
    request, valid = CASES[name]
    assert accepted(request) is valid
    if SCHEMA.is_file():
        schema = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
        assert schema.is_valid(request) is valid
