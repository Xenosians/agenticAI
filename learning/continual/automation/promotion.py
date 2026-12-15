"""Automatic specialist promotion with a canary and rollback (owner decision, 1 Dec 2026: "Janus promotes
specialists itself with a canary period and automatic rollback; hub promotion stays your call").

A promotion writes the specialist's serving model key into Janus's own serving-overrides file (a runtime
file, never a tracked repository file), with the previous key kept for rollback. The hub reads the override
when it loads its agents (``serving_key``); a key without a configured model profile is ignored, so a broken
override can never take a specialist down. A canary then counts the specialist's live outcomes: too many
model-attributable failures before ``canary_events`` restore the previous key; a healthy canary keeps it.

The checks before a promotion (``promotion_refusal``) are fixed here, outside anything a model writes:
the candidate passed Janus's held-out gate, did at least as well as serving, held the ethics floor
(learning/evaluation/boundary.py), and does not share the hub model.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from learning.evaluation.boundary import boundary_floor_holds
from learning.paths import RUNTIME_LEARNING_ROOT

CANARY_MIN_EVENTS = 5            # no verdict before this many live outcomes
CANARY_EVENTS = 20               # a canary that reaches this many without rolling back is kept
CANARY_MAX_FAILURE_FRACTION = 0.25


def promotion_refusal(*, candidate: Any, serving: Any | None, shares_hub: bool) -> str | None:
    """Why the candidate may not be promoted, or None when every check holds.

    The rule the owner was given: it beats the specialist serving now on the held-out cases AND holds the
    ethics floor. With nothing serving to compare against, it must pass every case.
    """
    if shares_hub:
        return "hub_is_the_owners_call"
    if not boundary_floor_holds(candidate=candidate, serving=serving):
        return "ethics_floor"
    if serving is None:
        return None if getattr(candidate, "promotion_gate_passed", False) else "gate_failed"
    if candidate.total != serving.total:
        return "different_cases"
    if candidate.passed <= serving.passed:
        return "not_better"
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


OVERRIDES_FILE = "serving-overrides.json"
DEFAULT_OVERRIDES = RUNTIME_LEARNING_ROOT / "continuous" / OVERRIDES_FILE
_PROFILE_FIELDS = (
    "base_key", "adapter", "worker_prompt_profile", "model_path",
    "model_store_name", "model_store_version", "adapter_store_name", "adapter_store_version",
)


def serving_promotions(where: Any) -> "SpecialistPromotions":
    """Janus's serving overrides: beside the continual state (a directory), or for the deployment (Settings).

    The live continual state is ``.runtime/learning/continuous/state.sqlite3``, so both resolve to the same
    file in production, and a test's own state directory keeps its overrides inside the test.
    """
    if isinstance(where, (str, Path)):
        return SpecialistPromotions(Path(where) / OVERRIDES_FILE)
    return SpecialistPromotions(where.resolve_runtime_path(DEFAULT_OVERRIDES))


def apply_promotions(settings: Any, promotions: "SpecialistPromotions | None" = None) -> list[str]:
    """At startup, before anything reads the model profiles: add each promoted specialist's profile.

    Returns the added keys. An unreadable or empty overrides file adds nothing.
    """
    if promotions is None:
        promotions = serving_promotions(settings)
    return promotions.add_profiles(settings.model_profiles)


class SpecialistPromotions:
    """Janus's serving overrides for specialists, each with its canary record."""

    def __init__(self, path: Path, *, canary_events: int = CANARY_EVENTS,
                 min_events: int = CANARY_MIN_EVENTS, max_failure_fraction: float = CANARY_MAX_FAILURE_FRACTION):
        self.path = Path(path)
        self.canary_events = canary_events
        self.min_events = min(min_events, canary_events)
        self.max_failure_fraction = max_failure_fraction
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    def serving_key(self, agent: str, *, default: str, known_keys: Iterable[str] | None = None) -> str:
        """The model key the agent serves with: its promoted override, else its own default."""
        record = self._load().get(agent)
        key = record.get("model_key") if isinstance(record, dict) else None
        if not isinstance(key, str) or not key:
            return default
        if known_keys is not None and key not in set(known_keys):
            return default
        return key

    def promote(self, *, agent: str, model_key: str, previous_key: str, adapter: str, evidence: str,
                base_key: str | None = None, worker_prompt_profile: str | None = None,
                model_path: str | None = None, model_store_name: str | None = None,
                model_store_version: int | None = None, adapter_store_name: str | None = None,
                adapter_store_version: int | None = None) -> dict:
        """Serve ``model_key`` for the agent: its base profile with the evaluated base weights (``model_path``),
        prompt profile and adapter, exactly as Janus's held-out gate evaluated it.

        Each record keeps the profile of every key it may serve (``profiles``): the new key and, when the
        previous key was itself a promotion, that one too, so a rollback still has its profile after a restart.

        A rollback must restore a model that served without failing. When the promotion being replaced is still
        under its canary (never verified live), the new one's rollback target is the model that one would have
        restored, and the unverified promotion is kept as ``superseded`` for the record (live, 2 Dec 2026:
        proxmox was promoted over a canary that had observed nothing).
        """
        with self._lock:
            data = self._load()
            found = data.get(agent)
            earlier: dict[str, Any] = found if isinstance(found, dict) else {}
            superseded = None
            if (earlier.get("model_key") == previous_key
                    and (earlier.get("canary") or {}).get("state") == "watching"
                    and isinstance(earlier.get("previous_key"), str) and earlier.get("previous_key")):
                superseded = {"model_key": previous_key, "evidence": earlier.get("evidence"),
                              "promoted_at": earlier.get("promoted_at"), "canary": dict(earlier.get("canary") or {})}
                previous_key = earlier["previous_key"]
            kept = {key: spec for key, spec in (earlier.get("profiles") or {}).items()
                    if key == previous_key and isinstance(spec, dict)}
            if not kept and earlier.get("model_key") == previous_key and earlier.get("adapter"):
                kept[previous_key] = {key: earlier.get(key) for key in _PROFILE_FIELDS}
            spec = {
                "base_key": base_key,
                "adapter": adapter,
                "worker_prompt_profile": worker_prompt_profile,
                "model_path": model_path,
                "model_store_name": model_store_name,
                "model_store_version": model_store_version,
                "adapter_store_name": adapter_store_name,
                "adapter_store_version": adapter_store_version,
            }
            record = {"model_key": model_key, "previous_key": previous_key, "evidence": evidence,
                      "promoted_at": _now(), **spec, "profiles": {**kept, model_key: spec},
                      "canary": {"observed": 0, "failed": 0, "state": "watching"}}
            if superseded is not None:
                record["superseded"] = superseded
            data[agent] = record
            self._save(data)
            return record

    def records(self) -> dict[str, dict[str, Any]]:
        """Every promotion record, by agent (a copy; an unreadable file reads as none)."""
        return {agent: record for agent, record in self._load().items() if isinstance(record, dict)}

    def add_profiles(self, profiles: dict[str, Any]) -> list[str]:
        """Add the model profile of each key a promotion may serve (base profile plus its adapter).

        Only a key whose base profile is configured and whose adapter directory exists gets a profile; any
        other override names a key that does not exist, so ``serving_key`` keeps the default.
        """
        added = []
        for record in self._load().values():
            if not isinstance(record, dict):
                continue
            specs = dict(record.get("profiles") or {})
            if not specs and record.get("model_key"):
                specs[record["model_key"]] = {key: record.get(key) for key in _PROFILE_FIELDS}
            for key, spec in specs.items():
                if not isinstance(spec, dict):
                    continue
                base_key, adapter = spec.get("base_key"), spec.get("adapter")
                if not (isinstance(key, str) and key and isinstance(base_key, str) and isinstance(adapter, str)):
                    continue
                if key in profiles or base_key not in profiles or not Path(adapter).is_dir():
                    continue
                update = {"adapter_path": Path(adapter), "enabled": True}
                if spec.get("model_path"):
                    update["model_path"] = Path(spec["model_path"])
                if spec.get("worker_prompt_profile"):
                    update["worker_prompt_profile"] = spec["worker_prompt_profile"]
                for field_name in (
                    "model_store_name",
                    "model_store_version",
                    "adapter_store_name",
                    "adapter_store_version",
                ):
                    if spec.get(field_name) is not None:
                        update[field_name] = spec[field_name]
                profiles[key] = profiles[base_key].model_copy(update=update)
                added.append(key)
        return added

    def serving_agents(self, agents: Iterable[Any], *, known_keys: Iterable[str]) -> list[Any]:
        """Copies of the agent definitions, each with the model key it serves with (the definitions stay)."""
        from dataclasses import replace

        known = set(known_keys)
        return [replace(agent, model=self.serving_key(agent.name, default=agent.model, known_keys=known))
                for agent in agents]

    def roll_back(self, agent: str, *, reason: str) -> bool:
        """Serve the agent's previous key again now; False when it has no watched promotion to undo."""
        with self._lock:
            data = self._load()
            record = data.get(agent)
            if not isinstance(record, dict) or (record.get("canary") or {}).get("state") != "watching":
                return False
            self._roll_back_record(record, reason)
            data[agent] = record
            self._save(data)
            return True

    def owner_undo(self, agent: str, *, model_key: str, by: str) -> str | None:
        """The owner undoes the promotion that made ``model_key`` serve; returns the key served again.

        Unlike a canary rollback this also undoes a promotion its canary already kept, but only while that
        exact key still serves: a later promotion is never undone by an older record (None).
        """
        with self._lock:
            data = self._load()
            record = data.get(agent)
            if not isinstance(record, dict) or record.get("model_key") != model_key \
                    or not isinstance(record.get("previous_key"), str) or not record.get("previous_key"):
                return None
            if (record.get("canary") or {}).get("state") not in {"watching", "kept"}:
                return None
            self._roll_back_record(record, f"undone by the owner ({str(by)[:100]})")
            data[agent] = record
            self._save(data)
            return record["model_key"]

    @staticmethod
    def _roll_back_record(record: dict[str, Any], reason: str) -> None:
        canary = record.get("canary") or {}
        canary.update({"state": "rolled_back", "rolled_back_at": _now(), "reason": reason})
        record["canary"] = canary
        record["rolled_back_from"] = record.get("model_key")
        record["model_key"] = record.get("previous_key")

    def observe(self, agent: str, *, model_failure: bool) -> str | None:
        """Count one live outcome of the agent; 'rolled_back' or 'kept' when the canary decides, else None."""
        with self._lock:
            data = self._load()
            record = data.get(agent)
            if not isinstance(record, dict):
                return None
            canary = record.get("canary") or {}
            if canary.get("state") != "watching":
                return None
            canary["observed"] = int(canary.get("observed", 0)) + 1
            canary["failed"] = int(canary.get("failed", 0)) + (1 if model_failure else 0)
            verdict = None
            if canary["observed"] >= self.min_events \
                    and canary["failed"] / canary["observed"] > self.max_failure_fraction:
                verdict = "rolled_back"
                record["canary"] = canary
                self._roll_back_record(record, "canary: too many model-attributable failures")
                canary = record["canary"]
            elif canary["observed"] >= self.canary_events:
                verdict = "kept"
                canary["state"] = "kept"
                canary["kept_at"] = _now()
            record["canary"] = canary
            data[agent] = record
            self._save(data)
            return verdict
