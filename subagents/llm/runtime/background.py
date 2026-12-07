"""Owner background work on the local model yields to users (measured live, 7 Dec 2026).

Janus's own background inference (the QA user's plan-only routing passes, Snyk triage) shares the one local GPU
with the people using Janus. The GPU scheduler never preempts a running generation, so a background generation
that is already running holds the GPU until it ends. Live, right after a restart, a QA pass's 19,626-token hub
generation ran 428 s at 0.21 tok/s while a user's request waited 251.6 s behind it.

Background work therefore runs inside ``scope(may_continue)``:

- At the GPU admission boundary (``GpuScheduler.run_observed``) a background step does not start while
  ``may_continue()`` is False; it raises ``BackgroundYielded``.
- A background generation already running asks ``may_continue()`` between decode steps (``with_stop_criteria``
  adds a transformers stopping criterion to ``generate``) and stops within one step once a user needs the model.
  The backend's ``check_not_yielded()`` then raises ``BackgroundYielded`` instead of returning the cut text.

Once the work yields it stays yielded for the rest of its scope: a caller that swallowed the error (a router repair
falling back to its first plan) still learns from ``check_not_yielded()`` that its result is not a real one.
``BackgroundYielded`` is a normal outcome of background work ("yielded to a user"), never a failure of the work being
measured. User requests never run inside a scope and are never stopped by it.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator


class BackgroundYielded(RuntimeError):
    """Background work stopped (or did not start) because a user needs the local model."""

    def __init__(self) -> None:
        super().__init__("background work yielded the local model to a user request")


class _Work:
    __slots__ = ("may_continue", "yielded")

    def __init__(self, may_continue: Callable[[], bool]) -> None:
        self.may_continue = may_continue
        self.yielded = False


# The background work running in this context; None for user work. asyncio.to_thread copies the context into the
# worker thread that runs the model, so a decode step sees the same work as the coroutine that started it.
_current: ContextVar[_Work | None] = ContextVar("background_work", default=None)


@contextmanager
def scope(may_continue: Callable[[], bool]) -> Iterator[None]:
    """Run owner background work that leaves the local model to users as soon as ``may_continue()`` is False."""
    token = _current.set(_Work(may_continue))
    try:
        yield
    finally:
        _current.reset(token)


def _must_yield(work: _Work | None) -> bool:
    if work is None:
        return False
    if not work.yielded:
        try:
            work.yielded = not work.may_continue()
        except Exception:  # noqa: BLE001 - an unreadable condition yields: background work never outranks a user
            work.yielded = True
    return work.yielded


def must_yield() -> bool:
    """True when this background work must leave the local model now (and from then on); False for user work."""
    return _must_yield(_current.get())


def check_not_yielded() -> None:
    """Raise ``BackgroundYielded`` when this background work was stopped for a user: what it produced is cut short."""
    work = _current.get()
    if work is not None and work.yielded:
        raise BackgroundYielded()


def with_stop_criteria(generate_kwargs: dict) -> dict:
    """``generate_kwargs`` plus a stop at the next decode step once a user needs the model; unchanged for users."""
    work = _current.get()
    if work is None:
        return generate_kwargs
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _YieldToUsers(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), _must_yield(work), dtype=torch.bool, device=input_ids.device)

    existing = generate_kwargs.get("stopping_criteria")
    return {**generate_kwargs, "stopping_criteria": StoppingCriteriaList([*(existing or []), _YieldToUsers()])}
