import asyncio

from subagents.llm.runtime.stages import InferenceStage

from subagents.llm.runtime.base import (
    GenerationOutput,
)

from subagents.llm.runtime.inference import (
    InferenceCoordinator,
)

from subagents.llm.runtime.observability import (
    CudaMemorySnapshot,
)

from subagents.llm.runtime.scheduler import (
    GpuScheduler,
    InferencePriority,
)


class FakeModelManager:
    def __init__(
        self,
    ):
        self.loaded = (
            False
        )

    def exists(
        self,
        model_key,
    ):
        return (
            model_key
            == "test-model"
        )

    def is_loaded(
        self,
        model_key,
    ):
        return (
            self.loaded
        )

    def load(
        self,
        model_key,
    ):
        self.loaded = (
            True
        )

        return object()

    def generate_observed(
        self,
        *,
        model_key,
        messages,
        max_new_tokens,
    ):
        self.loaded = (
            True
        )

        return GenerationOutput(
            text=(
                "generated response"
            ),

            generated_tokens=32,

            first_token_seconds=0.25,
        )


def fake_memory(
):
    return (
        CudaMemorySnapshot(
            available=True,

            device_index=0,

            device_name=(
                "Fake GPU"
            ),

            free_bytes=8_000,

            total_bytes=16_000,

            allocated_bytes=4_000,

            reserved_bytes=5_000,
        )
    )


def test_generate_emits_observability():
    async def scenario():
        manager = (
            FakeModelManager()
        )

        metrics = []

        inference = (
            InferenceCoordinator(
                model_manager=(
                    manager
                ),

                scheduler=(
                    GpuScheduler()
                ),

                memory_sampler=(
                    fake_memory
                ),

                metric_sink=(
                    metrics.append
                ),
            )
        )

        response = (
            await inference.generate(
                stage=InferenceStage.CONTROL_ROUTING,
                model_key=(
                    "test-model"
                ),

                messages=[
                    {
                        "role":
                            "user",

                        "content":
                            "hello",
                    }
                ],

                max_new_tokens=16,

                priority=(
                    InferencePriority
                    .HUB_ROUTING
                ),
            )
        )

        assert (
            response
            == "generated response"
        )

        assert (
            len(
                metrics
            )
            == 1
        )

        metric = (
            metrics[
                0
            ]
        )

        assert (
            metric.operation
            == "generate"
        )

        assert (
            metric.model_key
            == "test-model"
        )

        assert (
            metric.loaded_before
            is False
        )

        assert (
            metric.loaded_after
            is True
        )

        assert (
            metric.generated_tokens
            == 32
        )

        assert (
            metric.tokens_per_second
            is not None
        )

        assert (
            metric.tokens_per_second
            > 0
        )

        assert (
            metric.first_token_seconds
            == 0.25
        )

        assert (
            metric.queue_wait_seconds
            >= 0
        )

        assert (
            metric.execution_seconds
            >= 0
        )

        assert (
            metric.total_seconds
            >= metric.execution_seconds
        )

        assert (
            metric.memory_before
            .device_name
            == "Fake GPU"
        )

    asyncio.run(
        scenario()
    )


def test_warm_emits_observability():
    async def scenario():
        manager = (
            FakeModelManager()
        )

        metrics = []

        inference = (
            InferenceCoordinator(
                model_manager=(
                    manager
                ),

                scheduler=(
                    GpuScheduler()
                ),

                memory_sampler=(
                    fake_memory
                ),

                metric_sink=(
                    metrics.append
                ),
            )
        )

        await inference.warm(
            "test-model",
            stage=InferenceStage.CONTROL_ROUTING,
        )

        assert (
            len(
                metrics
            )
            == 1
        )

        metric = (
            metrics[
                0
            ]
        )

        assert (
            metric.operation
            == "warm"
        )

        assert (
            metric.loaded_before
            is False
        )

        assert (
            metric.loaded_after
            is True
        )

        assert (
            metric.generated_tokens
            is None
        )

        assert (
            metric.tokens_per_second
            is None
        )

        assert (
            metric.first_token_seconds
            is None
        )

    asyncio.run(
        scenario()
    )

def test_a_background_generation_stopped_for_a_user_is_recorded_as_yielded_not_as_an_error():
    """The metric of owner background work cut short for a user says so (outcome=yielded), so the live log and the
    job metrics never count it as a model failure."""
    import pytest

    from subagents.llm.runtime import background

    class StoppedForUser(FakeModelManager):
        def generate_observed(self, *, model_key, messages, max_new_tokens):
            raise background.BackgroundYielded()

    async def scenario():
        metrics = []
        inference = InferenceCoordinator(model_manager=StoppedForUser(), scheduler=GpuScheduler(),
                                         memory_sampler=fake_memory, metric_sink=metrics.append)
        with background.scope(lambda: True):
            with pytest.raises(background.BackgroundYielded):
                await inference.generate(stage=InferenceStage.CONTROL_ROUTING, model_key="test-model",
                                         messages=[{"role": "user", "content": "hi"}], max_new_tokens=8,
                                         priority=InferencePriority.HUB_ROUTING)
        return metrics

    [metric] = asyncio.run(scenario())
    assert metric.outcome == "yielded" and metric.error_type == "BackgroundYielded"
