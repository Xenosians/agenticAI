"""A step that needs a local model, on an installation that has none, tells the user what to do (provider-agnostic
handoff, 4.3 and 5.4). Nothing moves to a connection that was not allowed to receive it.
"""
import asyncio
import re

import pytest

from services.extensions.context import execution_profile
from services.extensions.diagnostics import LocalModelMissing
from services.extensions.options import networking_inference_options
from subagents.llm.runtime.inference import InferenceCoordinator
from subagents.llm.runtime.scheduler import GpuScheduler
from subagents.llm.runtime.stages import InferenceStage

CONNECTION = {"id": "c1", "name": "Mine", "backend": "http", "model": "m", "url": "https://provider.example.test/v1"}


class _NoModels:
    def exists(self, model_key):
        return False


@pytest.fixture
def connected():
    token = execution_profile.set(CONNECTION)
    yield
    execution_profile.reset(token)


def _ask(stage, **options):
    engine = InferenceCoordinator(_NoModels(), GpuScheduler(), lambda: None, lambda metric: None, **options)
    return asyncio.run(engine.generate(model_key="hub-main", messages=[{"role": "user", "content": "hello"}],
                                       max_new_tokens=16, priority=20, stage=stage))


def test_without_a_connection_the_user_is_told_to_add_one():
    with pytest.raises(LocalModelMissing, match="No AI model is connected yet"):
        _ask(InferenceStage.CONTROL_ROUTING, local_models=False)


def test_networking_never_moves_to_the_connection_by_itself(connected):
    label = next(item["label"] for item in networking_inference_options()["choices"] if item["id"] == "selected_model")
    with pytest.raises(LocalModelMissing, match=re.escape(label)):
        _ask(InferenceStage.NETWORKING, local_models=False)


def test_routing_that_does_not_fit_the_connection_says_so(connected):
    with pytest.raises(LocalModelMissing, match="request limit"):
        _ask(InferenceStage.CONTROL_ROUTING, local_models=False)


def test_an_installation_with_local_models_still_reports_an_unknown_key():
    with pytest.raises(KeyError, match="is not registered"):
        _ask(InferenceStage.CONTROL_ROUTING)
