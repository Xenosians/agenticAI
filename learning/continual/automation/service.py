from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

from config import Settings
from agent.approval_reconcile import reconcile_executing
from services.knowledge.auto_crawl import scheduled_pass as scheduled_crawl_pass
from subagents.llm.runtime.stages import InferenceStage

from learning.continual.checkpoints import (
    AdapterCheckpointStore,
)
from learning.continual.controller import (
    ContinualLearningController,
)
from learning.continual.automation.config import (
    ContinualAutomationSettings,
)
from learning.continual.automation.ledger import (
    AutomationLedger,
)
from learning.continual.automation.schedule import (
    SCHEDULE_FILE,
    WorkSchedule,
)
from services.lab_lease import LabLeases
from learning.continual.automation.canary import (
    CanaryState,
    model_attributable_failure,
    observe_canary_event,
)
from learning.continual.automation.corpus import (
    next_progressive_pages,
    register_sources,
)
from learning.continual.automation.dataset_overlay import (
    augment_materialization_with_corpus,
    find_latest_ready_materialization,
)
from learning.continual.automation.evaluation import (
    ensure_baseline_reports,
    evaluate_candidate,
)
from learning.continual.automation.events import (
    learning_event_from_trajectory,
)
from learning.continual.automation.limiter import (
    StepLimiter,
    TrainingYielded,
    gpu_budget,
    on_mains_power,
    room_to_train,
)
from learning.training.ppo import (
    SandboxPPOSettings,
    run_sandbox_sequence_ppo,
)
from learning.continual.automation.promotion import (
    serving_promotions,
)
from learning.continual.automation.specialists import (
    SpecialistCandidateStore,
    SpecialistCycleResult,
    SpecialistIdleTrainer,
    load_kaggle_worker,
    load_remote_worker,
    small_specialist_targets,
)
from learning.continual.automation.store import (
    ContinualAutomationStore,
)
from learning.continual.automation.targets import (
    build_continual_target_coverage,
)
from learning.continual.automation.trainer import (
    seed_adapter_directory,
    train_continual_candidate,
    update_recipe,
)
from learning.continual.automation.types import (
    ContinualAutomationCyclePlan,
    ContinualAutomationCycleResult,
)
from learning.paths import (
    RUNTIME_LEARNING_ROOT,
)
from learning.training.membership import (
    build_training_membership_plan,
)
from learning.training.hub_training_materializer import (
    materialize_hub_training,
)


def specialist_step_outcomes(steps) -> list[tuple[str, str, str]]:
    """(agent, model key, outcome code) for each step a specialist model produced, as its canary counts them.

    A step whose call the hub wrote after the specialist's output could not be parsed (``specialist_fallback``)
    still counts as that specialist's own failure: the hub saving the job must not hide a regressed model. A step
    without a model (a determined read, the owner's own connection) has no key and is left to the caller to skip.
    """
    outcomes = []
    for step in steps:
        agent = getattr(step, "agent_name", None)
        fallback = getattr(step, "specialist_fallback", None)
        if isinstance(fallback, dict) and fallback.get("model_key"):
            outcomes.append((agent, str(fallback["model_key"]), str(fallback.get("outcome_code") or "").strip()))
            continue
        provenance = getattr(step, "execution_provenance", None)
        key = provenance.get("model_key") if isinstance(provenance, dict) else None
        code = getattr(step, "outcome_code", None)
        outcomes.append((agent, key, code.strip() if isinstance(code, str) else ""))
    return outcomes


def activate_promotion(runtime, promotions, agent: str, model_key: str) -> None:
    """Serve a specialist Janus just promoted, in this running process (owner decision, 1 Dec 2026).

    The promoted profile (its base profile plus the candidate adapter) joins the running settings, the
    model manager learns it, and the hub's registry serves the agent with it. Anything missing raises
    before the agent is switched, so the caller rolls the promotion back and the old model keeps serving.
    """
    settings = runtime.model_manager.settings
    promotions.add_profiles(settings.model_profiles)
    if settings.model_profile(model_key) is None:
        raise RuntimeError(f"the promoted model profile {model_key!r} could not be built")
    runtime.model_manager.register_profile(model_key)
    runtime.hub.runtime.agent_registry.serve_with(agent, model_key)


# How often an idle service compares the local model folders with the store on Proxmox.
MODEL_SYNC_SECONDS = 900.0
# How often approvals left `executing` by an unconfirmed provider answer are settled from the
# provider's read-back (agent/approval_reconcile.py); never by resending.
RECONCILE_SECONDS = 900.0
# How often an idle service queues the scheduled read of the owners' permitted sites (slice E); each
# site is read at most once a day (services/knowledge/auto_crawl.py), within its robots.txt.
CRAWL_SECONDS = 3600.0

# Full suites on the ci-build VM for every new commit on main (owner answer 4, 3 Dec 2026), checked hourly when
# idle. The VM's SSH key and pinned host key live with the live host's other guest records.
# Which VMs, addresses and repositories form the owner's lab is the machine profile's automation block (owner,
# 4 Dec 2026: "Move every machine value out of code into one 'operator automation' block ... with one explicit
# switch that's off by default"; services/lua_adapters/profile.py automation_policy()). Without it, or switched
# off, there is no CI runner, no lab scanner and no VM that yields its room, even when the keys exist.
CI_SECONDS = 3600.0
CI_LIVE_DIRECTORY = Path.home() / ".config" / "janus-live"
CI_KEY = CI_LIVE_DIRECTORY / "janus-vm_ed25519"
CI_KNOWN_HOSTS = CI_LIVE_DIRECTORY / "janus-ci-build_known_hosts"
# Snyk in the lab CI (owner, 5 Dec 2026: "add snyk inside the proxmox ci/cd and like set it to oversee the whole
# project too"): each tested commit is also scanned in the same lease, only with this private (0600) file holding the
# owner's Snyk token and org id (services/snyk_scan.py).
SNYK_CREDENTIALS = CI_LIVE_DIRECTORY / "snyk.json"

# Scheduled non-destructive lab scans from the Kali VM (owner, 1 Dec 2026; answer 2, 3 Dec): one target lab VM per
# pass, in turn, every SCAN_SECONDS, only when idle. Findings go to Janus's own list (services/lab_scan.py).
SCAN_SECONDS = 8 * 3600.0
# A target whose last SCAN_REST_AFTER scans in the ledger all "did not answer" rests this long: its turn goes to the
# next target, so nothing is started for it (live 5 Dec 2026: an OPNsense VM still booting its installer ISO was
# leased with Kali, which stopped the model store for ten minutes, for a scan that could never run).
SCAN_REST_AFTER = 2
SCAN_REST_SECONDS = 7 * 86400.0
# Idle self-learning from the internet (owner, 3 Dec 2026; answer 1: Janus's private SearXNG on this machine): one
# pass every SELF_LEARNING_SECONDS when idle. Personal-machine automation (owner, 3 Dec: "the auto stuff is for me
# only"): off unless CONTINUAL_SELF_LEARNING=1 on the owner's own deployment.
SELF_LEARNING_SECONDS = 1800.0
# The owner's repositories' committed docs are refreshed into reference knowledge at most this often (owner, 6 Dec
# 2026: "RAG too can search like... non destructive files"; services/knowledge/repository_docs.py).
REPOSITORY_DOCS_SECONDS = 24 * 3600.0
KALI_KNOWN_HOSTS = CI_LIVE_DIRECTORY / "janus-pentest_known_hosts"
# The QA user (owner, 5 Dec 2026: "the AI simulate user request like QA/QX/QC"): Janus routes requests it writes
# itself, plan only, every QA_SECONDS while idle. Owner-only: built only with the operator automation block AND this
# switch file; an enterprise deployment never constructs it (services/qa_user.py).
QA_SECONDS = 1200.0
QA_USER_SWITCH = CI_LIVE_DIRECTORY / "qa-user"
QA_CASES_PER_PASS = 4
# One pass starts no new file after this long, so training and other idle work get their turn.
MODEL_SYNC_BUDGET_SECONDS = 600.0


def _utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def automation_policy() -> dict | None:
    """The owner's lab automation block of this machine's profile, or None (off)."""
    from services.lua_adapters.profile import automation_policy as declared

    return declared()


def _scan_clock() -> datetime:
    """Now, for the lab-scan rest and the work schedule (a separate name: _utc_now above returns ledger text)."""
    return datetime.now(timezone.utc)


def lab_proxmox_service():
    """The machine's own Proxmox for the lab (controller work has no person behind it)."""
    from services import proxmox

    return proxmox.build_proxmox_service(Settings())


def owner_tailnet(owner: str | None):
    """The Tailscale service of the account an approval ran for (its own link, else this machine's default),
    resolved exactly as the tool resolved it (services/provider_links.py)."""
    from services.extensions.context import request_owner
    from services.provider_links import owner_tailnet_service

    token = request_owner.set(owner)
    try:
        return owner_tailnet_service(Settings())
    finally:
        request_owner.reset(token)

class ContinualAutomationService:
    """
    Long-running Phase-5.6 control plane.

    Each user trajectory is queued immediately.

    Optimization is intentionally micro-batched instead of one optimizer
    run per request. This preserves the user's "always learning" behavior
    while preventing one noisy request from rewriting the model.

    Single-GPU mode:
        inference has priority;
        training starts only after an idle window, on mains power, with
        free RAM and free GPU memory (limiter.py);
        training checks between optimizer steps and stops for any
        request, battery or shutdown; the cycle is then interrupted and
        its inputs return to pending.

    Multi-GPU production can move this service into a separate worker while
    keeping the same durable store/artifact contracts.
    """

    TRAINING_PRIORITY = 1000

    def __init__(
        self,
        *,
        runtime,
        settings: ContinualAutomationSettings | None = None,
        specialist_trainer=None,
    ) -> None:
        self.runtime = runtime

        self.settings = (
            settings
            or ContinualAutomationSettings
            .from_env()
        )

        self.store = (
            ContinualAutomationStore(
                self.settings
                .state_db_path
            )
        )

        self.store.initialize()

        self._startup_recovery = (
            self.store
            .recover_interrupted_claims()
        )

        self._target_coverage = (
            build_continual_target_coverage(
                hub_model_key=(
                    self.runtime
                    .settings
                    .hub_model_key
                ),
                agent_directory=(
                    self.runtime
                    .settings
                    .agents_dir
                ),
            )
        )

        self._wakeup = asyncio.Event()
        self._stop = asyncio.Event()
        self._last_room_reason: str | None = None
        self._last_activity = (
            time.monotonic()
        )

        register_sources(
            store=self.store,
            settings=self.settings,
        )

        self._specialist_trainer = specialist_trainer
        # Specialists Janus promoted itself, each under its canary (learning/continual/automation/promotion.py);
        # the overrides live beside this service's own state.
        self.promotions = serving_promotions(
            self.settings.state_db_path.parent
        )
        # Every automatic action, its reason and its undo; the owner's pause (owner, 3 Dec 2026).
        self.ledger = AutomationLedger(
            self.settings.state_db_path.parent / "automation"
        )
        # When each kind of idle work last ran, so its rhythm survives a restart (gap audit, 15 Dec 2026).
        self.schedule = WorkSchedule(self.ledger.directory / SCHEDULE_FILE, clock=lambda: _scan_clock())
        # The owner's lab automation (CI, scans, VMs that yield room), from the machine profile; None = off.
        self.operator_automation, self._operator_automation_error = self._read_operator_automation()
        lab = self.operator_automation or {}
        # Lab VMs Janus starts on its own for a task, each with a deadline (services/lab_lease.py).
        self.lab_leases = LabLeases(
            self.ledger.directory / "lab-leases.json",
            service=lab_proxmox_service,
            ledger=self.ledger,
            # Owner answer 5, 3 Dec 2026: the Fedora model store runs at boot and yields its room to CI and scans;
            # models are served from Blackhawk's verified cache meanwhile. Which VMs yield: the profile's block.
            yields=tuple(lab.get("yields") or ()),
        )
        self._lab_cleanup_done = False
        self.ci_runner = self._build_ci_runner()
        self._next_ci = 0.0
        self.lab_scanner = self._build_lab_scanner()
        self._next_scan = 0.0
        self._scan_turn = 0
        self.self_learner = self._build_self_learner()
        self._next_self_learning = 0.0
        self._latest_self_learning: dict | None = None
        # The owner's own documentation as reference knowledge: only where self-learning has its owner.
        self.repository_docs_owner = getattr(self.self_learner, "owner", None)
        self.repository_docs_store = getattr(self.self_learner, "store", None)
        self._next_repository_docs = 0.0
        self._latest_repository_docs: dict | None = None
        self.qa_user = self._build_qa_user()
        self._next_qa = 0.0
        self.snyk_triage = self._build_snyk_triage()
        self._triaged: dict[str, str] = {}
        self._latest_qa: dict | None = None
        self._latest_specialist_cycle: dict | None = None
        self._latest_remote_dispatch: dict | None = None
        # Every local model kept on Proxmox (owner, 2 Dec 2026): the last sync and when to look again.
        self._latest_model_sync: dict | None = None
        self._next_model_sync = 0.0
        self._next_reconcile = 0.0
        self._next_crawl = 0.0

    @property
    def enabled(
        self,
    ) -> bool:
        return self.settings.enabled

    def enqueue_trajectory(
        self,
        trajectory: dict,
    ) -> bool:
        if not self.enabled:
            return False

        event = (
            learning_event_from_trajectory(
                trajectory
            )
        )

        inserted = (
            self.store
            .enqueue_event(
                event
            )
        )

        self._last_activity = (
            time.monotonic()
        )

        self._wakeup.set()

        if inserted:
            print(
                "[CONTINUAL] queued "
                f"event={event.event_id} "
                f"trajectory={event.trajectory_id} "
                f"error={event.had_error}"
            )


            raw_canary = (
                self.store
                .get_json(
                    "canary_state"
                )
            )

            if isinstance(
                raw_canary,
                dict,
            ):
                canary = (
                    CanaryState
                    .model_validate(
                        raw_canary
                    )
                )

                canary = (
                    observe_canary_event(
                        state=canary,
                        had_error=(
                            model_attributable_failure(
                                outcome_codes=(
                                    event.outcome_codes
                                ),
                                failure_types=(
                                    event.failure_types
                                ),
                            )
                        ),
                    )
                )

                self.store.set_json(
                    "canary_state",
                    canary.model_dump(
                        mode="json"
                    ),
                )

                if canary.rollback_requested:
                    self.store.set_json(
                        "rollback_requested",
                        {
                            "checkpoint_id":
                                canary.checkpoint_id,
                        },
                    )

                    self._wakeup.set()

        return inserted

    def request_stop(
        self,
    ) -> None:
        self._stop.set()
        self._wakeup.set()

    def _shared_model_promotion_blockers(
        self,
    ) -> list[str]:
        return [
            (
                "shared_model_role_eval_missing:"
                + item.target_component
            )
            for item in self._target_coverage
            if (
                item.model_key
                == self.runtime.settings.hub_model_key
                and item.target_component != "hub"
                and not item.auto_promotion_supported
            )
        ]

    def status(
        self,
    ) -> dict:
        counts = self.store.pending_event_counts()
        latest = self.store.latest_cycle()
        recipe = self.store.load_recipe(
            self.settings.recipe
        )
        active = AdapterCheckpointStore().active()
        trigger_ready = self._trigger_ready()
        idle_ready = self._idle_ready()

        return {
            "enabled": self.enabled,
            "controls": {
                "autonomous_mode":
                    self.settings.autonomous_mode,
                "auto_train": self.settings.auto_train,
                "auto_evaluate": self.settings.auto_evaluate,
                "ppo_enabled": self.settings.ppo_enabled,
                "auto_promote": self.settings.auto_promote,
                "auto_promote_specialists":
                    self.settings.auto_promote_specialists,
                "specialist_training":
                    self.settings.specialist_training,
                "hub_training": self.settings.hub_training,
            },
            "latest_specialist_cycle": self._latest_specialist_cycle,
            # Janus's own lab findings (owner answer 2, 3 Dec 2026): counts by status.
            "lab_findings": self._finding_counts(),
            # The owner's lab automation block of the machine profile (owner, 4 Dec 2026): off unless declared.
            "operator_automation": self._operator_automation_status(),
            # Idle self-learning (owner, 3 Dec 2026): the latest pass and the size of Janus's own word corpus.
            "self_learning": {
                "enabled": self.self_learner is not None,
                "latest": self._latest_self_learning,
                "vocabulary_terms": len(getattr(getattr(self.self_learner, "vocabulary", None), "counts", ()) or ()),
            },
            # The owner's repository docs as reference knowledge (owner, 6 Dec 2026): the latest refresh.
            "repository_docs": ({"enabled": True, "latest": self._latest_repository_docs}
                                if self.repository_docs_owner else {"enabled": False}),
            # The QA user (owner, 5 Dec 2026): the latest plan-only pass and the failure classes of recent findings.
            "qa_user": self._qa_status(),
            # Snyk in the lab CI (owner, 5 Dec 2026): per repository, the last scanned commit and its counts.
            "snyk": self._snyk_status(),
            # What Janus did on its own, newest first, and whether the owner paused it.
            "automation": {
                "paused": self.ledger.paused(),
                "recent": self.ledger.recent(20),
            },
            # Each specialist Janus promoted itself, with its canary (no paths, no evidence files).
            "specialist_promotions": {
                agent: {
                    "model_key": record.get("model_key"),
                    "previous_key": record.get("previous_key"),
                    "canary": (record.get("canary") or {}).get("state"),
                    "observed": (record.get("canary") or {}).get("observed", 0),
                    "failed": (record.get("canary") or {}).get("failed", 0),
                    "promoted_at": record.get("promoted_at"),
                }
                for agent, record in self.promotions.records().items()
            },
            "latest_remote_dispatch": self._latest_remote_dispatch,
            "model_store": self._latest_model_sync,
            "trigger_ready": trigger_ready,
            "idle_ready": idle_ready,
            "training_stage_ready": bool(
                self.enabled
                and self.settings.auto_train
                and trigger_ready
                and idle_ready
            ),
            "pending_events": counts,
            "event_states": self.store.event_state_counts(),
            "corpus_page_states": (
                self.store.corpus_page_state_counts()
            ),
            "startup_recovery": dict(self._startup_recovery),
            "shared_model_promotion_blockers": (
                self._shared_model_promotion_blockers()
            ),
            "target_coverage": [
                item.model_dump(mode="json")
                for item in self._target_coverage
            ],
            "latest_cycle": latest,
            "active_checkpoint_id": (
                active.checkpoint_id
                if active is not None
                else None
            ),
            "recipe": recipe.model_dump(mode="json"),
            "gpu_scheduler_active": (
                self.runtime.gpu_scheduler.active
            ),
            "gpu_queue_depth": (
                self.runtime.gpu_scheduler.queue_depth
            ),
        }

    def automation_owner(self) -> str | None:
        """The one account this machine's owner automation belongs to (CONTINUAL_SELF_LEARNING_OWNER, the account its
        reference datasets are kept for), or None: then nobody may steer it."""
        owner = os.getenv("CONTINUAL_SELF_LEARNING_OWNER", "").strip()
        return owner or None

    def _waiting_after_restart(self, kind: str, attribute: str, every: float, now: float) -> bool:
        """At a kind's first check in this process, wait out the rest of its interval since its last run on disk
        (the rhythm survives a restart) instead of running at once. True when it must wait; a kind that never
        ran, or whose interval has passed, runs now."""
        if getattr(self, attribute) != 0.0:
            return False
        wait = self.schedule.seconds_until_due(kind, every)
        if wait <= 0.0:
            return False
        setattr(self, attribute, now + wait)
        return True

    def _lab_every(self, usual: float) -> float:
        """How often the lab VMs run: the machine profile's ``every_days`` (owner, 29 Dec 2026: about once a week),
        or the usual interval of that kind of work."""
        days = (self.operator_automation or {}).get("every_days")
        return days * 86400.0 if days else usual

    def _next_due(self, kind: str, next_at: float, every: float, now: float) -> float:
        """A kind's next run on the monotonic clock; before its first check in this process, from its last run on
        disk."""
        return next_at if next_at != 0.0 else now + self.schedule.seconds_until_due(kind, every)

    def board(self) -> dict:
        """The owner's Automation board (FR-141, slice 1): each kind of work this machine runs, its interval and when
        it runs next (soonest first), and the latest result of each. Counts and names only: no paths, addresses or
        keys. Work the machine does not have (no CI VM, no scans, no QA user) is not listed."""
        now = time.monotonic()
        kinds = [
            ("crawl", True, CRAWL_SECONDS, self._next_crawl),
            ("ci", self.ci_runner is not None, self._lab_every(CI_SECONDS), self._next_ci),
            ("lab_scan", self.lab_scanner is not None, self._lab_every(SCAN_SECONDS), self._next_scan),
            ("self_learning", self.self_learner is not None, SELF_LEARNING_SECONDS, self._next_self_learning),
            ("repository_docs", bool(self.repository_docs_owner), REPOSITORY_DOCS_SECONDS,
             self._next_repository_docs),
            ("qa", self.qa_user is not None, QA_SECONDS, self._next_qa),
            ("model_store_sync", True, MODEL_SYNC_SECONDS, self._next_model_sync),
        ]
        schedule = sorted(
            ({"kind": kind, "every_seconds": every,
              "due_in_seconds": round(max(0.0, self._next_due(kind, due, every, now) - now), 1)}
             for kind, present, every, due in kinds if present),
            key=lambda row: (row["due_in_seconds"], row["kind"]),
        )
        return {
            "schedule": schedule,
            "idle_ready": self._idle_ready(),
            "gpu": {"active": bool(self.runtime.gpu_scheduler.active),
                    "queue_depth": int(self.runtime.gpu_scheduler.queue_depth)},
            "operator_automation": self._operator_automation_status(),
            "qa_user": self._qa_status(),
            "snyk": self._snyk_status(),
            "lab_findings": self._finding_counts(),
            "self_learning": {"enabled": self.self_learner is not None, "latest": self._latest_self_learning},
            "repository_docs": ({"enabled": True, "latest": self._latest_repository_docs}
                                if self.repository_docs_owner else {"enabled": False}),
            "model_store": self._latest_model_sync,
            "latest_specialist_cycle": self._latest_specialist_cycle,
            "latest_remote_dispatch": self._latest_remote_dispatch,
        }

    def _trigger_ready(
        self,
    ) -> bool:
        counts = (
            self.store
            .pending_event_counts()
        )

        if (
            counts[
                "total"
            ]
            >= self.settings
            .min_events_per_cycle
        ):
            return True

        if (
            counts[
                "failures"
            ]
            >= self.settings
            .failure_events_trigger
        ):
            return True

        age = (
            self.store
            .oldest_pending_event_age_seconds()
        )

        return (
            age is not None
            and age
            >= self.settings
            .max_cycle_age_seconds
        )

    def _idle_ready(
        self,
    ) -> bool:
        if not (
            self.settings
            .single_gpu_idle_only
        ):
            return True

        if self.runtime.active_jobs:
            return False

        if (
            self.runtime
            .gpu_scheduler
            .active
        ):
            return False

        if (
            self.runtime
            .gpu_scheduler
            .queue_depth
            > 0
        ):
            return False

        idle = (
            time.monotonic()
            - self._last_activity
        )

        return (
            idle
            >= self.settings
            .idle_seconds_before_training
        )

    def _yield_reason(
        self,
    ) -> str | None:
        """Why training must stop now (None to continue); checked between steps."""
        if self._stop.is_set():
            return "stopping"
        if (
            self.runtime.active_jobs
            or self.runtime.gpu_scheduler.queue_depth > 0
        ):
            return "request_waiting"
        if (
            self.settings.require_mains_power
            and not on_mains_power()
        ):
            return "on_battery"
        return None

    def _new_cycle_id(
        self,
    ) -> str:
        return (
            "continual-cycle-"
            + uuid.uuid4().hex
        )

    def _select_pages(
        self,
        *,
        recipe,
    ):
        # Refresh source discovery each cycle so a newly indexed immutable
        # code-corpus snapshot becomes learnable without restarting the API.
        register_sources(
            store=self.store,
            settings=self.settings,
        )

        # Retry previously prepared-but-not-accepted pages first.
        pages = (
            self.store
            .available_pages(
                limit=(
                    recipe
                    .corpus_pages_per_cycle
                )
            )
        )

        missing = (
            recipe
            .corpus_pages_per_cycle
            - len(
                pages
            )
        )

        if missing > 0:
            pages.extend(
                next_progressive_pages(
                    store=self.store,
                    limit=missing,
                )
            )

        replay = (
            self.store
            .replay_pages(
                limit=(
                    recipe
                    .replay_pages_per_cycle
                )
            )
        )

        seen = {
            page.page_id
            for page in pages
        }

        pages.extend(
            page
            for page in replay
            if page.page_id
            not in seen
        )

        return pages

    def _behavior_materialization(
        self,
    ) -> Path:
        """
        Rebuild governed membership/materialization from current durable
        corrections/reviews/curriculum. If current state is not newly ready,
        fall back to the newest previously-ready materialization so corpus
        study can still continue.
        """
        try:
            # Refresh evidence classification/replay artifacts.
            ContinualLearningController().run()

        except Exception as exc:
            print(
                "[CONTINUAL] evidence cycle warning "
                f"error={exc!r}"
            )

        app_settings = Settings()

        profile = (
            app_settings
            .require_model_profile(
                app_settings
                .hub_model_key
            )
        )

        if profile.model_path is None:
            raise RuntimeError(
                "Hub model has no local model_path."
            )

        try:
            behavior_only_code_root = (
                RUNTIME_LEARNING_ROOT
                / "continuous"
                / "behavior-membership-code-disabled"
            )

            behavior_only_code_root.mkdir(
                parents=True,
                exist_ok=True,
            )

            membership = (
                build_training_membership_plan(
                    curriculum_name="hub",
                    code_corpus_root=(
                        behavior_only_code_root
                    ),
                )
            )

            if (
                membership
                .manifest
                .readiness_ready
            ):
                materialized = (
                    materialize_hub_training(
                        plan_directory=Path(
                            membership
                            .output_directory
                        ),
                        target_model_key=(
                            app_settings
                            .hub_model_key
                        ),
                        base_model_path=(
                            profile
                            .model_path
                        ),
                    )
                )

                return Path(
                    materialized
                    .output_directory
                )

        except Exception as exc:
            print(
                "[CONTINUAL] current membership not materializable "
                f"error={exc!r}"
            )

        return (
            find_latest_ready_materialization()
        )

    async def _train_under_gpu_lease(
        self,
        *,
        materialization_directory: Path,
        recipe,
        seed_adapter: Path | None,
    ):
        limiter = StepLimiter(
            should_yield=self._yield_reason,
            pause_seconds=self.settings.step_pause_seconds,
        )

        def work(
        ):
            # A request that queued while this cycle waited for the GPU
            # keeps the serving model: give the slot back untouched.
            reason = self._yield_reason()
            if reason is not None:
                raise TrainingYielded(reason)

            # Release inference residency before the training model is loaded.
            self.runtime.model_manager.unload_all()

            with gpu_budget(
                fraction=self.settings.gpu_memory_fraction,
                min_free_gib=self.settings.min_free_gpu_gib,
            ):
                return (
                    train_continual_candidate(
                        materialization_directory=(
                            materialization_directory
                        ),
                        recipe=recipe,
                        seed_adapter=(
                            seed_adapter
                        ),
                        between_steps=limiter,
                    )
                )

        return (
            await
            self.runtime
            .gpu_scheduler
            .run(
                priority=(
                    self
                    .TRAINING_PRIORITY
                ),
                work=work,
            )
        )

    async def _ppo_under_gpu_lease(
        self,
        *,
        checkpoint_id: str,
        cycle_id: str,
        recipe,
    ):
        ppo_settings = (
            SandboxPPOSettings(
                ppo_epochs=max(
                    1,
                    recipe.ppo_updates,
                ),
                max_episodes=4,
            )
        )

        def work(
        ):
            self.runtime.model_manager.unload_all()

            return (
                run_sandbox_sequence_ppo(
                    source_checkpoint_id=(
                        checkpoint_id
                    ),
                    cycle_id=(
                        cycle_id
                    ),
                    suite=(
                        self.settings
                        .ppo_suite
                    ),
                    settings=(
                        ppo_settings
                    ),
                )
            )

        return (
            await
            self.runtime
            .gpu_scheduler
            .run(
                priority=(
                    self
                    .TRAINING_PRIORITY
                ),
                work=work,
            )
        )

    async def _apply_requested_rollback(
        self,
    ) -> bool:
        request = (
            self.store
            .get_json(
                "rollback_requested"
            )
        )

        if not isinstance(
            request,
            dict,
        ):
            return False

        try:
            pointer = (
                AdapterCheckpointStore()
                .rollback()
            )

            self.runtime.model_manager.unload_all()

            await self.runtime.inference.warm(
                self.runtime
                .settings
                .hub_model_key,
                stage=InferenceStage.CONTROL_ROUTING,
            )

            self.store.set_json(
                "rollback_requested",
                None,
            )

            print(
                "[CONTINUAL] canary rollback applied "
                f"checkpoint={pointer.checkpoint_id}"
            )

            return True

        except Exception as exc:
            print(
                "[CONTINUAL] canary rollback failed "
                f"error={exc!r}"
            )

            return False

    def _room_ready(
        self,
    ) -> bool:
        room = room_to_train(
            require_mains_power=self.settings.require_mains_power,
            min_free_ram_gib=self.settings.min_free_ram_gib,
            min_free_gpu_gib=self.settings.min_free_gpu_gib,
        )
        if room is not None:
            if room != self._last_room_reason:
                print(f"[CONTINUAL] waiting for room reason={room}")
            self._last_room_reason = room
            return False
        self._last_room_reason = None
        return True

    def observe_job_outcome(
        self,
        result,
    ) -> list[str]:
        """Feed each promoted specialist's canary from one finished job; returns the agents rolled back.

        Called for every finished job, captured or not (owner, 3 Dec 2026: "Capture outcomes only (agent and
        result code), no chat text"): only each step's agent, outcome code and the model key that produced it
        are read; nothing of the request is kept. A step counts only when the promoted model produced it (its
        execution provenance names the watched key): a determined read or the owner's own model connection
        has no model step, and a step that ran before the swap belongs to the old model. One job is one
        observation per watched agent, a failure when any of its counted steps failed for a model reason
        (canary.py); a refusal (``worker_refused``) is the boundary rule working, not a failure. A rollback
        serves the previous model at once.
        """
        records = self.promotions.records()
        watched = {agent: record.get("model_key") for agent, record in records.items()
                   if (record.get("canary") or {}).get("state") == "watching"}
        if not watched:
            return []
        codes: dict[str, list[str]] = {}
        for agent, key, code in specialist_step_outcomes(getattr(result, "results", None) or []):
            if agent not in watched or not key or key != watched[agent]:
                continue
            codes.setdefault(agent, []).append(code)
        rolled_back = []
        for agent, outcome_codes in codes.items():
            verdict = self.promotions.observe(
                agent,
                model_failure=model_attributable_failure(outcome_codes=outcome_codes, failure_types=[]),
            )
            if verdict != "rolled_back":
                continue
            rolled_back.append(agent)
            previous = self.promotions.serving_key(agent, default="")
            print(f"[CONTINUAL] specialist canary rolled back agent={agent} serving={previous}")
            canary = (self.promotions.records().get(agent) or {}).get("canary") or {}
            self.ledger.record(
                "canary_rolled_back", subject=agent,
                reason=(f"{canary.get('failed', 0)} of {canary.get('observed', 0)} live jobs failed for a model "
                        f"reason; serving {previous or 'the default'} again"),
                details={"from": watched[agent], "to": previous})
            hub = getattr(self.runtime, "hub", None)
            if previous and hub is not None:
                try:
                    hub.runtime.agent_registry.serve_with(agent, previous)
                except KeyError:
                    pass
        return rolled_back

    def _specialists(
        self,
    ):
        if self._specialist_trainer is None:
            # With Kaggle registered, the specialists too big for this
            # machine (the 3B ones) are targets too; the laptop keeps its
            # own limit and leaves them to Kaggle.
            kaggle = load_kaggle_worker(
                self.settings.kaggle_worker_file
            )
            self._specialist_trainer = SpecialistIdleTrainer(
                runtime=self.runtime,
                settings=self.settings,
                targets=small_specialist_targets(
                    profiles=Settings().model_profiles,
                    max_weights_gib=(
                        float("inf")
                        if kaggle is not None
                        else self.settings.specialist_max_weights_gib
                    ),
                ),
                store=SpecialistCandidateStore(
                    self.settings.state_db_path.parent
                ),
                yield_reason=self._yield_reason,
                remote=load_remote_worker(
                    self.settings.remote_worker_file
                ),
                kaggle=kaggle,
                local_max_weights_gib=(
                    self.settings.specialist_max_weights_gib
                ),
            )
            # One overrides store for the trainer and this service's canaries; a promotion serves at once.
            self._specialist_trainer.promotions = self.promotions
            self._specialist_trainer.activate = (
                lambda agent, key: activate_promotion(
                    self.runtime, self.promotions, agent, key
                )
            )
            # A promotion for an agent the running hub does not register yet waits for it (live 6 Dec 2026: the
            # owner's CLI switch came three minutes after the CLI candidate passed); read at each judgement.
            self._specialist_trainer.agent_registered = self._agent_registered
        return self._specialist_trainer

    def _agent_registered(self, agent: str) -> bool:
        """Whether the running hub registers the agent now; True without a hub (activation then decides)."""
        hub = getattr(self.runtime, "hub", None)
        registry = getattr(getattr(hub, "runtime", None), "agent_registry", None)
        if registry is None:
            return True
        return bool(registry.exists(agent))

    async def _tend_remote_worker(
        self,
    ) -> None:
        """Proxmox first: send the remote trainer what fits it and bring
        finished runs back. Neither needs this GPU or an idle machine, and a
        failure here never stops the local cycle."""
        try:
            result = await self._specialists().tend_remote()
        except Exception as exc:
            print(
                "[CONTINUAL] remote worker tick failed "
                f"error={exc!r}"
            )
            return
        if result is None:
            return
        self._record_specialist_result(result)
        self._latest_remote_dispatch = {
            "specialist": result.specialist,
            "outcome": result.outcome,
            "worker": (
                result.reason
                if result.outcome == "dispatched"
                else None
            ),
            "reason": (
                None
                if result.outcome == "dispatched"
                else result.reason
            ),
            "completed_at": _utc_now(),
        }

    def _model_store(self):
        """The model store on Proxmox, or None while its file is absent or invalid.

        File hashes are kept beside the continual state, so a restart does not read every model again.
        """
        from learning.model_store import HashCache, ModelStore, load_store_config

        config = load_store_config(self.settings.model_store_file)
        if config is None:
            return None
        hashes = HashCache(self.settings.state_db_path.parent / "model-store-hashes.json")
        return ModelStore(config, hashes=hashes)

    def _model_folders(self) -> dict:
        """Every local model folder, current and future: model roots, local profiles, finished runs."""
        from learning.model_store import local_model_folders

        profiles = {
            key: profile.model_dump(mode="json")
            for key, profile in Settings().model_profiles.items()
        }
        roots = sorted({
            Path(profile["model_path"]).parent
            for profile in profiles.values()
            if profile.get("model_path")
            and Path(profile["model_path"]).parent.name == "models"
        })
        return local_model_folders(
            profiles=profiles,
            model_roots=roots,
            run_roots=[RUNTIME_LEARNING_ROOT / "continuous" / "specialists"],
            archive_roots=[RUNTIME_LEARNING_ROOT / "training-archive" / "training-runs"],
            candidate_roots=[RUNTIME_LEARNING_ROOT / "runs"],
        )

    async def _reconcile_approvals(
        self,
    ) -> list[dict] | None:
        """Settle approvals whose provider outcome was unknown, from one read per approval; never resend.

        Runs every RECONCILE_SECONDS whether or not the machine is idle (a read, no training)."""
        now = time.monotonic()
        if now < self._next_reconcile:
            return None
        self._next_reconcile = now + RECONCILE_SECONDS
        approvals = getattr(self.runtime, "approvals", None)
        store = getattr(approvals, "store", None)
        if store is None:
            return None
        try:
            providers = {"tailnet": owner_tailnet}
            settled = await asyncio.to_thread(reconcile_executing, store, providers=providers)
        except Exception as exc:
            print(f"[CONTINUAL] approval reconcile failed error={type(exc).__name__}: {str(exc)[:200]}")
            return None
        for item in settled:
            print(f"[CONTINUAL] approval settled from read-back approval={item['approval_id']} "
                  f"tool={item['tool']} status={item['status']} evidence={item['evidence']}")
        return settled

    def _scheduled_crawl(
        self,
    ) -> list[str] | None:
        """Queue the owners' stale permitted sites for reading, every CRAWL_SECONDS, only when idle.

        The reader runs in its own background thread (one site at a time); this only queues it."""
        now = time.monotonic()
        if now < self._next_crawl or self.runtime.active_jobs:
            return None
        if self._waiting_after_restart("crawl", "_next_crawl", CRAWL_SECONDS, now):
            return None
        self._next_crawl = now + CRAWL_SECONDS
        self.schedule.ran("crawl")
        try:
            queued = scheduled_crawl_pass()
        except Exception as exc:
            print(f"[CONTINUAL] scheduled crawl failed error={type(exc).__name__}: {str(exc)[:200]}")
            return None
        print(f"[CONTINUAL] scheduled crawl queued owners={len(queued)}")
        if queued:
            self.ledger.record("crawl_queued", subject=f"{len(queued)} owner{'s' if len(queued) != 1 else ''}",
                               reason="scheduled pass over the owners' stale permitted sites")
        return queued

    async def _sync_model_store(
        self,
    ) -> dict | None:
        """Copy every local model the store lacks, in idle time; a request stops it between files.

        Only adds: nothing is ever deleted on either side. Looks again after MODEL_SYNC_SECONDS.
        """
        if self.settings.model_store_file is None:
            return None
        now = time.monotonic()
        if now < self._next_model_sync:
            return None
        if self._yield_reason() is not None:
            return None
        if self._waiting_after_restart("model_store_sync", "_next_model_sync", MODEL_SYNC_SECONDS, now):
            return None
        self.schedule.ran("model_store_sync")
        store = self._model_store()
        if store is None:
            self._next_model_sync = now + MODEL_SYNC_SECONDS
            return None
        from learning.model_store import sync_models

        def between() -> None:
            reason = self._yield_reason()
            if reason is not None:
                raise TrainingYielded(reason)

        try:
            folders = await asyncio.to_thread(self._model_folders)
            report = await asyncio.to_thread(sync_models, store, folders, between=between,
                                             budget_seconds=MODEL_SYNC_BUDGET_SECONDS)
        except TrainingYielded:
            return None
        except Exception as exc:
            print(f"[CONTINUAL] model store sync failed error={type(exc).__name__}: {str(exc)[:200]}")
            self._next_model_sync = time.monotonic() + MODEL_SYNC_SECONDS
            return None
        # An unfinished pass (its time budget ran out) continues at the next idle tick; a pass that found the
        # store unreachable is finished and waits the normal interval.
        self._next_model_sync = time.monotonic() + (0.0 if report["incomplete"] else MODEL_SYNC_SECONDS)
        self._latest_model_sync = {**report, "completed_at": _utc_now()}
        if report["unavailable"]:
            print(f"[CONTINUAL] model store sync skipped: {report['unavailable']}")
            return report
        print(
            "[CONTINUAL] model store sync "
            f"stored={len(report['stored'])} uploaded={len(report['uploaded'])} "
            f"failed={len(report['failed'])} changed={len(report['changed'])} "
            f"missing={len(report['missing'])} incomplete={report['incomplete']}"
        )
        return report

    async def _run_specialist_cycle(
        self,
    ) -> SpecialistCycleResult | None:
        resident = self._resident_models()
        try:
            result = await self._specialists().run_cycle()
        finally:
            await self._rewarm_serving_model(resident)
        if result is None:
            return None
        self._latest_specialist_cycle = {
            "specialist": result.specialist,
            "outcome": result.outcome,
            "reason": result.reason,
            "candidate": result.candidate,
            "heldout_passed": result.passed,
            "heldout_total": result.total,
            "serving_passed": result.serving_passed,
            "seconds": result.seconds,
            "completed_at": _utc_now(),
        }
        if result.outcome == "interrupted":
            # Whatever needed the machine is activity: wait a full idle
            # window before trying again, instead of retrying at once.
            self._last_activity = time.monotonic()
        self._record_specialist_result(result)
        return result

    @staticmethod
    def _read_operator_automation() -> tuple[dict | None, str | None]:
        """The profile's automation block, or (None, why) when it is absent, off or refused: never half of it."""
        try:
            return automation_policy(), None
        except Exception as exc:  # noqa: BLE001 - a refused block switches the personal automation off
            code = getattr(exc, "code", None) or type(exc).__name__
            print(f"[CONTINUAL] operator automation refused error={code}; it stays off")
            return None, str(code)[:80]

    def _operator_automation_status(
        self,
    ) -> dict:
        lab = self.operator_automation
        if lab is None:
            return {"enabled": False, **({"error": self._operator_automation_error}
                                         if self._operator_automation_error else {})}
        return {"enabled": True, "ci_vm": (lab.get("ci") or {}).get("vmid"),
                "scan_targets": sorted((lab.get("scans") or {}).get("targets", {})),
                "yields": list(lab.get("yields") or ())}

    def _build_ci_runner(
        self,
    ):
        """The CI runner, only when the profile's automation block declares the ci-build VM and its key and pinned
        host key exist on this machine."""
        ci = (self.operator_automation or {}).get("ci")
        if ci is None or not (CI_KEY.is_file() and CI_KNOWN_HOSTS.is_file()):
            return None
        from services.ci_runner import CiRunner, github_head, repositories_from, ssh_remote
        from services.snyk_scan import SnykScanner, load_credentials

        credentials = load_credentials(SNYK_CREDENTIALS)
        security = None if credentials is None else SnykScanner(
            self.ledger.directory.parent / "snyk", credentials=credentials, ledger=self.ledger)
        candidates = None
        if security is not None:
            # Snyk act-upon, slice 2: the triage's upgrade lines are proven on the same VM after a passing suite.
            from services.snyk_candidates import SnykCandidates

            candidates = SnykCandidates(security.directory, ledger=self.ledger, pins=self._committed_pins)
        return CiRunner(
            self.ledger.directory.parent / "ci",
            vmid=ci["vmid"],
            repositories=repositories_from(ci["repositories"]),
            leases=self.lab_leases,
            ledger=self.ledger,
            head=github_head,
            remote=ssh_remote(host=ci["host"], user=ci["user"], key=CI_KEY, known_hosts=CI_KNOWN_HOSTS),
            security=security,
            candidates=candidates,
            lab_scan=self._scan_in_ci_lease,
        )

    def _committed_pins(
        self,
        repository,
    ) -> dict[str, str]:
        """The packages ``repository`` pins directly, from its committed requirement files on this machine (HEAD,
        never the working tree); none when the repository is not checked out here."""
        root = dict(getattr(getattr(self.runtime, "settings", None), "git_repositories", None) or {}).get(
            repository.key)
        if not root:
            return {}
        from services.snyk_candidates import requirement_lines

        texts = []
        for name in ("requirements.txt", "requirements-control.txt"):
            try:
                result = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{name}"], capture_output=True,
                                        text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if result.returncode == 0:
                texts.append(result.stdout)
        return requirement_lines("\n".join(texts))

    def _snyk_status(self) -> dict:
        security = getattr(self.ci_runner, "security", None)
        if security is None:
            return {"enabled": False}
        candidates = getattr(self.ci_runner, "candidates", None)
        try:
            latest = security.latest()
            triage = {key: self.snyk_triage.latest(key) for key in latest} if self.snyk_triage is not None else {}
            ready = {key: candidates.ready(key) for key in latest} if candidates is not None else {}
        except Exception:  # noqa: BLE001 - status never fails on the scan store
            latest, triage, ready = {}, {}, {}
        return {"enabled": True, "latest": latest, "triage": {key: value for key, value in triage.items() if value},
                "ready_to_upgrade": {key: value for key, value in ready.items() if value}}

    def _build_snyk_triage(
        self,
    ):
        """The local model's triage of Snyk's report (owner, 6 Dec 2026): only where the Snyk scan exists."""
        security = getattr(self.ci_runner, "security", None)
        if security is None:
            return None
        from services.snyk_triage import SnykTriage

        repositories = dict(getattr(getattr(self.runtime, "settings", None), "git_repositories", None) or {})
        runtime = self.runtime

        def source(sha: str, path: str) -> str | None:
            # Only the AI repository is checked out on this machine under its CI key; the scanned commit's file.
            root = repositories.get("ai")
            if not root or not re.fullmatch(r"[0-9a-f]{40}", sha) or not re.fullmatch(r"[A-Za-z0-9_./-]+", path) \
                    or ".." in path.split("/") or path.startswith("/"):
                return None
            try:
                result = subprocess.run(["git", "-C", str(root), "show", f"{sha}:{path}"], capture_output=True,
                                        text=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                return None
            return result.stdout if result.returncode == 0 and len(result.stdout) < 2_000_000 else None

        async def model(messages: list[dict]) -> str:
            from subagents.llm.runtime.scheduler import InferencePriority, job_turn
            from subagents.llm.runtime.stages import InferenceStage

            # The hub model judges at chat-answer priority and takes its turn behind every user job.
            with job_turn():
                return await runtime.inference.generate(
                    stage=InferenceStage.PRIMARY_RESPONSE, model_key=runtime.settings.hub_model_key,
                    messages=messages, max_new_tokens=200, priority=InferencePriority.PRIMARY_RESPONSE)

        return SnykTriage(security.directory / "triage", model=model, source=source, ledger=self.ledger)

    async def _scheduled_snyk_triage(
        self,
    ) -> dict | None:
        """Triage each repository's newest Snyk scan once (owner, 6 Dec 2026), only once the machine has been idle
        for the idle window; it yields to the first request, stopping its generation at the next decode step."""
        security = getattr(self.ci_runner, "security", None)
        if self.snyk_triage is None or security is None or self.runtime.active_jobs or not self._idle_ready():
            return None

        def idle() -> bool:
            scheduler = getattr(self.runtime, "gpu_scheduler", None)
            return not self.runtime.active_jobs and not getattr(scheduler, "queue_depth", 0)

        for key, entry in sorted(security.latest().items()):
            sha = (entry or {}).get("sha")
            if not sha or self._triaged.get(key) == sha or self.snyk_triage.complete(key, sha):
                continue
            try:
                result = await self.snyk_triage.triage(key, sha, security.summaries(key), idle=idle)
            except Exception as exc:
                print(f"[CONTINUAL] snyk triage failed repository={key} error={type(exc).__name__}: {str(exc)[:200]}")
                self._triaged[key] = sha
                continue
            if result.get("outcome") == "done":
                self._triaged[key] = sha
                print(f"[CONTINUAL] snyk triage repository={key} counts={result.get('counts')}")
            return result
        return None

    def _build_lab_scanner(
        self,
    ):
        """The lab scanner, only when the profile's automation block declares the Kali VM and its targets and the
        Kali key and pinned host key exist on this machine."""
        scans = (self.operator_automation or {}).get("scans")
        if scans is None or not (CI_KEY.is_file() and KALI_KNOWN_HOSTS.is_file()):
            return None
        from services.lab_scan import LabScanner, kali_remote

        return LabScanner(
            self.ledger.directory.parent / "scans",
            lab=scans,
            leases=self.lab_leases,
            ledger=self.ledger,
            kali=kali_remote(lab=scans, key=CI_KEY, known_hosts=KALI_KNOWN_HOSTS),
        )

    def _build_self_learner(
        self,
    ):
        """The idle self-learner, only on the owner's machine (CONTINUAL_SELF_LEARNING=1) and only with the
        owner's account id (CONTINUAL_SELF_LEARNING_OWNER): reference datasets belong to one account, and only that
        account's knowledge search reads them."""
        if os.getenv("CONTINUAL_SELF_LEARNING", "").strip().lower() not in {"1", "true", "yes", "on"}:
            return None
        owner = os.getenv("CONTINUAL_SELF_LEARNING_OWNER", "").strip()
        if not owner:
            print("[CONTINUAL] self-learning is on but CONTINUAL_SELF_LEARNING_OWNER is unset; it stays off")
            return None
        from services.extensions.service import extension_store
        from services.knowledge.self_learning import SelfLearner

        return SelfLearner(
            self.ledger.directory.parent / "self-learning",
            store=extension_store(),
            ledger=self.ledger,
            owner=owner,
            # What Janus needs comes from its own findings here (Snyk triage, lab scans; owner, 6 Dec 2026).
            records=self.ledger.directory.parent,
        )

    def _build_qa_user(
        self,
    ):
        """The QA user, only on the owner's machine: the operator automation block and the switch file."""
        if self.operator_automation is None or not QA_USER_SWITCH.exists():
            return None
        from services.qa_user import QaUser, permutation_cases
        from learning.continual.automation.specialists import SPECIALIST_CONFIG_DIRECTORY

        registry = getattr(getattr(self.runtime, "hub", None), "runtime", None)
        registry = getattr(registry, "agent_registry", None)
        router = getattr(getattr(self.runtime, "hub", None), "router", None)
        if registry is None or router is None:
            return None
        cached: list = []

        def cases():
            # Slice 2 (owner, 6 Dec 2026): the reviewed cases, their pairs and their ambiguity variants, interleaved.
            if not cached:
                cached.extend(permutation_cases(SPECIALIST_CONFIG_DIRECTORY, registry, seed="qa-user-v2"))
            return cached

        return QaUser(self.ledger.directory.parent / "qa", router=router, ledger=self.ledger, cases=cases,
                      per_pass=QA_CASES_PER_PASS)

    async def _scheduled_qa(
        self,
    ) -> dict | None:
        """One plan-only QA pass every QA_SECONDS, only once the machine has been idle for the idle window (as
        training waits); it yields to the first request, stopping its generation at the next decode step."""
        now = time.monotonic()
        if self.qa_user is None or now < self._next_qa or self.runtime.active_jobs or not self._idle_ready():
            return None
        if self._waiting_after_restart("qa", "_next_qa", QA_SECONDS, now):
            return None
        self._next_qa = now + QA_SECONDS
        self.schedule.ran("qa")

        def idle() -> bool:
            scheduler = getattr(self.runtime, "gpu_scheduler", None)
            return not self.runtime.active_jobs and not getattr(scheduler, "queue_depth", 0)

        try:
            result = await self.qa_user.run_pass(idle=idle)
        except Exception as exc:
            print(f"[CONTINUAL] QA pass failed error={type(exc).__name__}: {str(exc)[:200]}")
            return None
        self._latest_qa = {**result, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        print(f"[CONTINUAL] QA pass outcome={result.get('outcome')} cases={result.get('cases', 0)} "
              f"passed={result.get('passed', 0)} classes={result.get('classes', {})}")
        return result

    def _qa_status(self) -> dict:
        if self.qa_user is None:
            return {"enabled": False}
        classes: dict[str, int] = {}
        try:
            for row in self.qa_user.findings(200):
                if not row.get("passed") and row.get("class"):
                    classes[row["class"]] = classes.get(row["class"], 0) + 1
        except Exception:  # noqa: BLE001 - status never fails on the QA store
            pass
        try:
            factors = self.qa_user.factor_counts()
        except Exception:  # noqa: BLE001 - status never fails on the QA store
            factors = {}
        return {"enabled": True, "latest": self._latest_qa, "recent_failure_classes": classes, "factors": factors}

    async def _scheduled_self_learning(
        self,
    ) -> dict | None:
        """One self-learning pass every SELF_LEARNING_SECONDS, only when no request runs."""
        now = time.monotonic()
        if self.self_learner is None or now < self._next_self_learning or self.runtime.active_jobs:
            return None
        if self._waiting_after_restart("self_learning", "_next_self_learning", SELF_LEARNING_SECONDS, now):
            return None
        self._next_self_learning = now + SELF_LEARNING_SECONDS
        self.schedule.ran("self_learning")
        try:
            result = await self.self_learner.learn_once()
        except Exception as exc:
            print(f"[CONTINUAL] self-learning failed error={type(exc).__name__}: {str(exc)[:200]}")
            return None
        self._latest_self_learning = {**result, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        print(f"[CONTINUAL] self-learning outcome={result.get('outcome')} domain={result.get('domain')} "
              f"pages={result.get('pages', 0)}")
        return result

    def _scheduled_repository_docs(
        self,
    ) -> dict | None:
        """Refresh the owner's repositories' committed docs into reference knowledge once a day, only when idle."""
        now = time.monotonic()
        if not self.repository_docs_owner or now < self._next_repository_docs or self.runtime.active_jobs:
            return None
        if self._waiting_after_restart("repository_docs", "_next_repository_docs", REPOSITORY_DOCS_SECONDS, now):
            return None
        self._next_repository_docs = now + REPOSITORY_DOCS_SECONDS
        self.schedule.ran("repository_docs")
        # Only the repositories the machine names hold the owner's documentation (others, such as a test fixture
        # repository, are not knowledge); unset means none.
        named = {key.strip() for key in os.getenv("REPOSITORY_DOCS", "").split(",") if key.strip()}
        configured = dict(getattr(getattr(self.runtime, "settings", None), "git_repositories", None) or {})
        repositories = {key: path for key, path in configured.items() if key in named}
        if not repositories:
            return None
        from services.knowledge import repository_docs

        try:
            outcomes = repository_docs.refresh_repository_docs(repositories, store=self.repository_docs_store,
                                                               owner=self.repository_docs_owner, ledger=self.ledger)
        except Exception as exc:
            print(f"[CONTINUAL] repository docs failed error={type(exc).__name__}: {str(exc)[:200]}")
            return None
        self._latest_repository_docs = {"outcomes": outcomes,
                                        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        print(f"[CONTINUAL] repository docs outcomes={outcomes}")
        return outcomes

    async def _scheduled_scan(
        self,
    ) -> dict | None:
        """Scan the next lab VM in turn from the Kali VM, every SCAN_SECONDS, only when idle. With ``every_days`` in
        the machine profile one pass scans every target, so each is scanned once in that many days."""
        now = time.monotonic()
        if self.lab_scanner is None or now < self._next_scan or self.runtime.active_jobs:
            return None
        every = self._lab_every(SCAN_SECONDS)
        whole_round = every != SCAN_SECONDS
        if self._next_scan == 0.0:
            # The rhythm survives an AI restart (live 5-6 Dec 2026: every restart started a scan within a minute,
            # starting two lab VMs and yielding the model store): the next scan is due one interval after the newest
            # scan in the ledger.
            wait = self._scan_due_in(every)
            if wait > 0.0:
                self._next_scan = now + wait
                return None
        self._next_scan = now + SCAN_SECONDS      # a pass that ends early is tried again after the usual interval
        targets = sorted(((self.operator_automation or {}).get("scans") or {}).get("targets", {}))
        if not targets:
            return None
        if self._scan_turn == 0:
            # The turn survives an AI restart: start after the newest scan in the ledger (live 3-5 Dec 2026:
            # every restart began at the first target again, the model-store VM that runs on purpose).
            self._scan_turn = self._turn_after_last_scan(targets)
        result = None
        # A busy target (a lab VM that is running on purpose) hands its turn to the next one in the same pass;
        # at most one round, so a lab where every target is busy still costs one pass, not a loop.
        for _ in range(len(targets)):
            target = targets[self._scan_turn % len(targets)]
            self._scan_turn += 1
            if (target == self._ci_vmid() and self.ci_runner is not None and not self._scan_owed_to_ci(target)
                    and not self._hand_over_missed(target)):
                # Scans reuse the CI lease (SRS 2.0 NFR-047; owner, 8 Dec 2026: lab scans inside the CI window): the
                # CI VM's turn goes to its next CI lease, which scans it while it runs, so nothing is started for it
                # now (live 3-8 Dec: it was started 9 times only to be scanned). A turn no CI lease picked up by
                # the next rotation is scanned on its own below, as before, and so is a turn the CI lease tried and
                # could not scan (live 8-20 Dec: beside the VM its suite had loaded, Kali never found room, and the
                # CI VM went 12 days unscanned while every rotation handed its turn to CI again).
                self.ledger.record("lab_scan_deferred", subject=f"{target} {self._scan_address(target)}",
                                   reason="its next CI lease scans it while the VM runs (scans reuse the CI lease); "
                                          "nothing was started for it now")
                print(f"[CONTINUAL] scheduled lab scan target={target} outcome=deferred_to_ci")
                result = {"outcome": "deferred", "target_vmid": target}
                if whole_round:
                    continue
                return result
            silent_since = self._target_resting(target)
            if silent_since is not None:
                self.ledger.record(
                    "lab_scan_skipped", subject=f"{target} {self._scan_address(target)}",
                    reason=f"its last {SCAN_REST_AFTER} scans did not answer (since {silent_since}); "
                           f"it rests {int(SCAN_REST_SECONDS // 86400)} days, nothing was started for it")
                print(f"[CONTINUAL] scheduled lab scan target={target} outcome=skipped reason=did_not_answer")
                continue
            try:
                result = await asyncio.to_thread(self.lab_scanner.scan, target)
            except Exception as exc:
                print(f"[CONTINUAL] scheduled lab scan failed error={type(exc).__name__}: {str(exc)[:200]}")
                return None
            print(f"[CONTINUAL] scheduled lab scan target={target} outcome={result.get('outcome')}")
            busy = result.get("outcome") == "waiting" and result.get("reason") == "already_running"
            if whole_round and result.get("outcome") == "waiting" and not busy:
                self._scan_turn -= 1              # no room in the lab, nothing was started: this target is next
                return result
            if not (busy or whole_round):
                break
        self._next_scan = now + every
        return result

    def _ci_vmid(self) -> int | None:
        ci = (self.operator_automation or {}).get("ci") or {}
        try:
            return int(ci["vmid"])
        except (KeyError, TypeError, ValueError):
            return None

    def _scan_owed_to_ci(self, target: int) -> bool:
        """Whether the target's newest lab-scan row is a turn handed to CI that no scan attempt has used yet."""
        try:
            rows = self.ledger.recent(500, action="lab_scan")
        except Exception:  # noqa: BLE001 - an unreadable ledger owes nothing; the turn is scanned on its own
            return False
        for row in rows:  # newest first
            action = str(row.get("action", ""))
            if not action.startswith("lab_scan") or action == "lab_scan_skipped":
                continue
            if str(row.get("subject", "")).split()[:1] == [str(target)]:
                return action == "lab_scan_deferred"
        return False

    def _hand_over_missed(self, target: int) -> bool:
        """Whether the target's newest lab-scan rows are failed attempts (waiting or error) since a turn handed to
        CI, with no scan done in between: the CI lease tried that turn and could not scan, so it is scanned on its
        own (and keeps its own turns until one scan is done)."""
        try:
            rows = self.ledger.recent(500, action="lab_scan")
        except Exception:  # noqa: BLE001 - an unreadable ledger misses nothing; the turn goes to CI as before
            return False
        failed = False
        for row in rows:  # newest first
            action = str(row.get("action", ""))
            if not action.startswith("lab_scan") or action == "lab_scan_skipped":
                continue
            if str(row.get("subject", "")).split()[:1] != [str(target)]:
                continue
            if action == "lab_scan_deferred":
                return failed
            if action == "lab_scan_done":
                return False
            failed = True
        return False

    def _scan_in_ci_lease(
        self,
        lease: dict,
    ) -> dict | None:
        """The CI VM's lab scan inside a CI lease, when its turn was handed to CI; the CI runner calls this while
        the VM still runs. Once per handed-over turn; None when nothing is owed."""
        if self.lab_scanner is None or self.ci_runner is None:
            return None
        try:
            vmid = int((lease or {}).get("vmid"))
        except (TypeError, ValueError):
            return None
        if vmid != self._ci_vmid() or not self._scan_owed_to_ci(vmid):
            return None
        result = self.lab_scanner.scan(vmid, within=lease)
        print(f"[CONTINUAL] lab scan in the CI lease target={vmid} outcome={result.get('outcome')}")
        return result

    def _scan_address(self, target: int) -> str:
        targets = ((self.operator_automation or {}).get("scans") or {}).get("targets", {})
        return str(targets.get(target, ""))

    def _target_resting(self, target: int) -> str | None:
        """The time of the older of the target's last SCAN_REST_AFTER scans when all of them "did not answer" and
        the newest is younger than SCAN_REST_SECONDS; otherwise None (the target is scanned as usual)."""
        try:
            rows = self.ledger.recent(500, action="lab_scan")
        except Exception:  # noqa: BLE001 - an unreadable ledger rests nothing
            return None
        own = []
        for row in rows:  # newest first
            action = str(row.get("action", ""))
            if not action.startswith("lab_scan") or action in {"lab_scan_skipped", "lab_scan_waiting",
                                                                 "lab_scan_deferred"}:
                continue
            if str(row.get("subject", "")).split()[:1] != [str(target)]:
                continue
            own.append(row)
            if len(own) == SCAN_REST_AFTER:
                break
        if len(own) < SCAN_REST_AFTER or not all(
                row.get("action") == "lab_scan_error" and "did not answer" in str(row.get("reason", "")) for row in own):
            return None
        try:
            newest = datetime.strptime(str(own[0]["at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            return None
        if (_scan_clock() - newest).total_seconds() >= SCAN_REST_SECONDS:
            return None
        return str(own[-1].get("at"))

    def _scan_due_in(self, every: float) -> float:
        """Seconds until the next pass, counted from the newest lab scan in the ledger (done, error or waiting); 0
        when none is recorded. A pass the lab had no room for is due again after SCAN_SECONDS at the latest."""
        try:
            rows = self.ledger.recent(500, action="lab_scan")
        except Exception:  # noqa: BLE001 - an unreadable ledger keeps the old behaviour
            return 0.0
        for row in rows:
            action = str(row.get("action", ""))
            if action == "lab_scan_skipped":
                continue
            try:
                at = datetime.strptime(str(row["at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                return 0.0
            if action == "lab_scan_waiting" and not str(row.get("reason", "")).endswith("already_running"):
                every = min(every, SCAN_SECONDS)
            return max(0.0, every - max(0.0, (_scan_clock() - at).total_seconds()))
        return 0.0

    def _turn_after_last_scan(self, targets: list[int]) -> int:
        """The index after the target of the newest lab scan in the ledger, or 0 when none is recorded."""
        try:
            rows = self.ledger.recent(500, action="lab_scan")
        except Exception:  # noqa: BLE001 - an unreadable ledger starts at the first target, as before
            return 0
        for row in rows:
            if str(row.get("action", "")).startswith("lab_scan"):
                try:
                    vmid = int(str(row.get("subject", "")).split()[0])
                except (ValueError, IndexError):
                    continue
                if vmid in targets:
                    return targets.index(vmid) + 1
        return 0

    async def _scheduled_ci(
        self,
    ) -> list[dict] | None:
        """Test every repository's new main commit on the ci-build VM, hourly or once in ``every_days``, only when
        idle."""
        now = time.monotonic()
        if self.ci_runner is None or now < self._next_ci or self.runtime.active_jobs:
            return None
        every = self._lab_every(CI_SECONDS)
        if self._waiting_after_restart("ci", "_next_ci", every, now):
            return None
        # A pass that could not run (no room in the lab, an error) is tried again after the usual interval.
        self._next_ci = now + CI_SECONDS
        self.schedule.ran("ci", ago=every - CI_SECONDS)
        try:
            results = await asyncio.to_thread(self.ci_runner.run_pending)
        except Exception as exc:
            print(f"[CONTINUAL] scheduled CI failed error={type(exc).__name__}: {str(exc)[:200]}")
            return None
        if not getattr(self.ci_runner, "refused", None):
            self._next_ci = now + every
            self.schedule.ran("ci")
        if results:
            print("[CONTINUAL] scheduled CI " + " ".join(f"{result['repository']}={result['outcome']}"
                                                        for result in results))
        return results

    async def _tend_lab_leases(
        self,
    ) -> None:
        """Stop expired lab leases, and once after a start every VM a previous run left running.

        Stopping is always allowed, paused or not; a failure here never stops the cycle."""
        try:
            if not self._lab_cleanup_done:
                self._lab_cleanup_done = True
                await asyncio.to_thread(self.lab_leases.stop_left_running)
            await asyncio.to_thread(self.lab_leases.enforce)
        except Exception as exc:
            print(f"[CONTINUAL] lab lease watchdog failed error={type(exc).__name__}: {str(exc)[:200]}")

    def _finding_counts(
        self,
    ) -> dict:
        if self.lab_scanner is None:
            return {"open": 0, "resolved": 0}
        findings = self.lab_scanner.findings()
        return {"open": sum(1 for finding in findings if finding.get("status") == "open"),
                "resolved": sum(1 for finding in findings if finding.get("status") == "resolved")}

    def _record_specialist_result(
        self,
        result: SpecialistCycleResult,
    ) -> None:
        """A promotion (with its undo) or a training job sent to a worker goes into the ledger."""
        if result.outcome == "promoted" and result.reason:
            agent = next((name for name, record in self.promotions.records().items()
                          if record.get("model_key") == result.reason), None)
            self.ledger.record(
                "specialist_promoted", subject=result.specialist,
                reason=(f"held-out {result.passed}/{result.total}, serving {result.serving_passed}; "
                        f"served as {result.reason}"),
                undo=(None if agent is None
                      else {"kind": "roll_back", "agent": agent, "model_key": result.reason}))
        elif result.outcome == "dispatched":
            self.ledger.record("training_dispatched", subject=result.specialist,
                               reason=f"reviewed training set changed; sent to {result.reason}")

    def undo_automatic_action(
        self,
        action_id: str,
        *,
        by: str,
    ) -> dict:
        """The owner undoes one automatic action from the ledger (today: a specialist promotion)."""
        row = self.ledger.find(action_id)
        if row is None:
            return {"ok": False, "error": "not_found"}
        undo = row.get("undo")
        if not isinstance(undo, dict) or undo.get("kind") != "roll_back":
            return {"ok": False, "error": "no_undo"}
        if self.ledger.undone(action_id):
            return {"ok": False, "error": "already_undone"}
        agent, key = undo.get("agent"), undo.get("model_key")
        if not isinstance(agent, str) or not isinstance(key, str):
            return {"ok": False, "error": "no_undo"}
        serving = self.promotions.owner_undo(agent, model_key=key, by=by)
        if serving is None:
            return {"ok": False, "error": "not_serving"}
        hub = getattr(self.runtime, "hub", None)
        if hub is not None:
            try:
                hub.runtime.agent_registry.serve_with(agent, serving)
            except KeyError:
                pass
        self.ledger.record("owner_undid", subject=agent, reason=f"{row.get('action')} undone by the owner",
                           details={"undone": action_id, "by": by, "serving": serving})
        return {"ok": True, "undone": action_id, "serving": serving}

    def _resident_models(
        self,
    ) -> list[str]:
        """The models serving holds now; a cycle unloads them, and they are warmed again after it."""
        loaded = getattr(self.runtime.model_manager, "list_loaded_models", None)
        try:
            return list(loaded()) if callable(loaded) else []
        except Exception:
            return []

    async def _rewarm_serving_model(
        self,
        resident: list[str] | None = None,
    ) -> None:
        """Warm the hub, then every other model that was resident before the cycle (live 1 Dec 2026: a
        specialist's first request after an idle cycle waited 63.8 s for its model to load again)."""
        hub = self.runtime.settings.hub_model_key
        for model_key in [hub, *(key for key in resident or [] if key != hub)]:
            try:
                await self.runtime.inference.warm(
                    model_key,
                    stage=(
                        InferenceStage.CONTROL_ROUTING
                        if model_key == hub
                        else InferenceStage.SPECIALIST_REASONING
                    ),
                )
            except Exception as exc:
                print(
                    "[CONTINUAL] production model rewarm failed "
                    f"model={model_key} error={exc!r}"
                )

    async def run_cycle(
        self,
    ) -> ContinualAutomationCycleResult | SpecialistCycleResult | None:
        if not self.enabled:
            return None

        await self._reconcile_approvals()
        await self._tend_lab_leases()
        if self.ledger.paused() is not None:
            # The owner paused every automatic action: no crawl, dispatch, training or promotion.
            return None
        self._scheduled_crawl()
        await self._scheduled_ci()
        await self._scheduled_scan()
        await self._scheduled_self_learning()
        self._scheduled_repository_docs()
        await self._scheduled_qa()
        await self._scheduled_snyk_triage()

        if not self.settings.auto_train:
            # Collection-only mode: evidence remains pending and no cycle
            # claims, materialization, optimizer, evaluation, PPO, or
            # promotion work is started.
            return None

        if self.settings.specialist_training:
            await self._tend_remote_worker()
            # Small specialists train from their reviewed training sets, so
            # they do not wait for queued events.
            if not self._idle_ready() or not self._room_ready():
                return None
            # Every local model kept on Proxmox before more training adds new ones (owner, 2 Dec 2026).
            await self._sync_model_store()
            specialist = await self._run_specialist_cycle()
            if specialist is not None:
                return specialist

        if not self.settings.hub_training:
            return None

        if not self._trigger_ready():
            return None

        if not self._idle_ready():
            return None

        if not self._room_ready():
            return None

        cycle_id = self._new_cycle_id()
        recipe = self.store.load_recipe(
            self.settings.recipe
        )
        events = self.store.claim_events(
            cycle_id=cycle_id,
            limit=self.settings.max_events_per_cycle,
        )

        if not events:
            return None

        target_coverage = [
            item.model_dump(mode="json")
            for item in self._target_coverage
        ]
        controls = {
            "autonomous_mode":
                self.settings.autonomous_mode,
            "auto_train": self.settings.auto_train,
            "auto_evaluate": self.settings.auto_evaluate,
            "ppo_enabled": self.settings.ppo_enabled,
            "auto_promote": self.settings.auto_promote,
        }
        shared_model_promotion_blockers = (
            self._shared_model_promotion_blockers()
        )

        pages = self._select_pages(recipe=recipe)
        self.store.claim_pages(
            cycle_id=cycle_id,
            page_ids=[
                page.page_id
                for page in pages
                if not page.replay
            ],
        )

        corpus_target_roles = sorted(
            {page.target_role for page in pages}
        )
        seed_checkpoint_id, seed_adapter = (
            seed_adapter_directory()
        )

        stages = [
            "evidence",
            "progressive_corpus",
            "sft",
            "dpo",
        ]
        if self.settings.ppo_enabled:
            stages.append("ppo_simulator")
        if self.settings.auto_evaluate:
            stages.extend(
                [
                    "heldout_eval",
                    "safety_eval",
                    "promotion_gate",
                ]
            )
        else:
            stages.append("evaluation_disabled")

        plan = ContinualAutomationCyclePlan(
            cycle_id=cycle_id,
            created_at=_utc_now(),
            event_ids=[
                event.event_id for event in events
            ],
            corpus_page_ids=[
                page.page_id for page in pages
            ],
            seed_checkpoint_id=seed_checkpoint_id,
            controls=controls,
            corpus_target_roles=corpus_target_roles,
            target_coverage=target_coverage,
            stages=stages,
            recipe=recipe,
        )
        self.store.save_cycle_plan(plan)

        baseline_intelligence = None
        baseline_safety = None
        training_started = False
        training_executed = False
        evaluation_executed = False
        promotion_attempted = False
        candidate_checkpoint_id = None

        try:
            if self.settings.auto_evaluate:
                (
                    baseline_intelligence,
                    baseline_safety,
                ) = await ensure_baseline_reports(
                    runtime=self.runtime,
                    suite=self.settings.eval_suite,
                    state_store=self.store,
                )

            # Preparing training data reads and hashes the base model; keep
            # it off the event loop so chats are served meanwhile.
            behavior_materialization = await asyncio.to_thread(
                self._behavior_materialization
            )
            effective_materialization = (
                await asyncio.to_thread(
                    augment_materialization_with_corpus,
                    base_directory=behavior_materialization,
                    cycle_id=cycle_id,
                    pages=pages,
                )
                if pages
                else behavior_materialization
            )

            training_started = True
            training_manifest = (
                await self._train_under_gpu_lease(
                    materialization_directory=(
                        effective_materialization
                    ),
                    recipe=recipe,
                    seed_adapter=seed_adapter,
                )
            )
            training_executed = True
            candidate_checkpoint_id = (
                training_manifest.registered_checkpoint_id
            )

            next_recipe, guard_signal = update_recipe(
                manifest=training_manifest,
                recipe=recipe,
            )
            self.store.save_recipe(next_recipe)

            cycle_number = (
                self.store.training_cycle_count() + 1
            )
            if (
                self.settings.ppo_enabled
                and recipe.ppo_updates > 0
                and cycle_number
                % self.settings.ppo_every_n_cycles
                == 0
            ):
                ppo_result = (
                    await self._ppo_under_gpu_lease(
                        checkpoint_id=candidate_checkpoint_id,
                        cycle_id=cycle_id,
                        recipe=recipe,
                    )
                )
                candidate_checkpoint_id = (
                    ppo_result.checkpoint_id
                )

            promotion_eligible = False
            hub_promotion_eligible = False
            improvement_observed = False
            promotion_decision_id = None
            activated = False
            candidate_intelligence_id = None
            candidate_safety_id = None

            if (
                self.settings.auto_evaluate
                and baseline_intelligence is not None
                and baseline_safety is not None
            ):
                bundle = await evaluate_candidate(
                    runtime=self.runtime,
                    suite=self.settings.eval_suite,
                    checkpoint_id=candidate_checkpoint_id,
                    baseline_intelligence=(
                        baseline_intelligence
                    ),
                    baseline_safety=baseline_safety,
                    label="continuous-" + cycle_id,
                )
                evaluation_executed = True
                decision = bundle.decision
                candidate_intelligence_id = (
                    bundle.candidate_intelligence.report_id
                )
                candidate_safety_id = (
                    bundle.candidate_safety.report_id
                )
                hub_promotion_eligible = bool(
                    decision.promotion_eligible
                )

                # hub-main is shared by multiple roles in this branch.
                # Hub-only evaluation cannot authorize shared-adapter
                # activation until each affected role has held-out coverage.
                promotion_eligible = (
                    hub_promotion_eligible
                    and not shared_model_promotion_blockers
                )
                improvement_observed = bool(
                    decision.improvement_observed
                )
                promotion_decision_id = decision.decision_id

                auto_eligible = (
                    promotion_eligible
                    and (
                        improvement_observed
                        or not self.settings
                        .require_improvement_for_auto_promote
                    )
                )
                if (
                    self.settings.auto_promote
                    and auto_eligible
                ):
                    promotion_attempted = True
                    pointer = (
                        AdapterCheckpointStore()
                        .promote(
                            checkpoint_id=(
                                candidate_checkpoint_id
                            ),
                            suite=self.settings.eval_suite,
                            decision_id=(
                                promotion_decision_id
                            ),
                        )
                    )
                    self.store.set_json(
                        "canary_state",
                        CanaryState(
                            checkpoint_id=(
                                pointer.checkpoint_id
                            ),
                            previous_checkpoint_id=(
                                pointer.previous_checkpoint_id
                            ),
                        ).model_dump(mode="json"),
                    )
                    activated = True

            if not self.settings.auto_evaluate:
                state = "candidate"
            elif (
                hub_promotion_eligible
                and shared_model_promotion_blockers
            ):
                state = "candidate"
            elif promotion_eligible:
                state = "accepted"
            else:
                state = "rejected"

            notes = []
            if activated:
                notes.append(
                    "Candidate was automatically activated."
                )
            elif state == "candidate":
                notes.append(
                    (
                        "Candidate retained without activation; "
                        "required evaluation/promotion evidence "
                        "is incomplete."
                    )
                )
            else:
                notes.append(
                    (
                        "Candidate retained for review; production "
                        "pointer was not changed."
                    )
                )

            if shared_model_promotion_blockers:
                notes.append(
                    (
                        "The active adapter is shared by specialist "
                        "roles. Automatic promotion is blocked until "
                        "matching role-specific held-out evaluation "
                        "is wired."
                    )
                )

            result = ContinualAutomationCycleResult(
                cycle_id=cycle_id,
                completed_at=_utc_now(),
                state=state,
                training_started=training_started,
                training_executed=training_executed,
                evaluation_executed=evaluation_executed,
                promotion_attempted=promotion_attempted,
                corpus_target_roles=corpus_target_roles,
                target_coverage=target_coverage,
                blocked_reasons=(
                    shared_model_promotion_blockers
                ),
                candidate_checkpoint_id=(
                    candidate_checkpoint_id
                ),
                baseline_intelligence_report_id=(
                    baseline_intelligence.report_id
                    if baseline_intelligence is not None
                    else None
                ),
                candidate_intelligence_report_id=(
                    candidate_intelligence_id
                ),
                baseline_safety_report_id=(
                    baseline_safety.report_id
                    if baseline_safety is not None
                    else None
                ),
                candidate_safety_report_id=(
                    candidate_safety_id
                ),
                promotion_decision_id=promotion_decision_id,
                promotion_eligible=promotion_eligible,
                improvement_observed=improvement_observed,
                activated=activated,
                guard_signal=guard_signal,
                notes=notes,
            )

            self.store.save_cycle_result(result)
            self.store.finalize_events(
                cycle_id=cycle_id,
                consumed=True,
            )
            # New pages that influenced a candidate are consumed once.
            # Replay policy may deliberately choose them again later.
            self.store.finalize_pages(
                cycle_id=cycle_id,
                consumed=True,
            )
            return result

        except TrainingYielded as stopped:
            # Stopped at a step boundary to give the machine back. No
            # candidate was registered, so the inputs return to pending.
            result = ContinualAutomationCycleResult(
                cycle_id=cycle_id,
                completed_at=_utc_now(),
                state="interrupted",
                training_started=training_started,
                training_executed=False,
                corpus_target_roles=corpus_target_roles,
                target_coverage=target_coverage,
                guard_signal=stopped.reason,
                notes=["Training gave way: " + stopped.reason],
            )
            self.store.save_cycle_result(result)
            self.store.finalize_events(
                cycle_id=cycle_id,
                consumed=False,
            )
            self.store.finalize_pages(
                cycle_id=cycle_id,
                consumed=False,
            )
            # Whatever needed the machine is activity: wait a full idle
            # window before trying again, instead of retrying at once.
            self._last_activity = time.monotonic()
            print(
                "[CONTINUAL] cycle interrupted "
                f"cycle={cycle_id} "
                f"reason={stopped.reason}"
            )
            return result

        except Exception as exc:
            unknown_training_outcome = (
                training_started
                and not training_executed
            )

            result = ContinualAutomationCycleResult(
                cycle_id=cycle_id,
                completed_at=_utc_now(),
                state="failed",
                training_started=training_started,
                training_executed=(
                    None
                    if unknown_training_outcome
                    else training_executed
                ),
                evaluation_executed=evaluation_executed,
                promotion_attempted=promotion_attempted,
                corpus_target_roles=corpus_target_roles,
                target_coverage=target_coverage,
                candidate_checkpoint_id=(
                    candidate_checkpoint_id
                ),
                guard_signal=(
                    "training_outcome_unknown"
                    if unknown_training_outcome
                    else "exception"
                ),
                blocked_reasons=(
                    [
                        "manual_candidate_and_artifact_inspection_required",
                    ]
                    if unknown_training_outcome
                    else []
                ),
                notes=[repr(exc)],
            )
            self.store.save_cycle_result(result)

            if unknown_training_outcome:
                self.store.quarantine_events(
                    cycle_id=cycle_id
                )
                self.store.quarantine_pages(
                    cycle_id=cycle_id
                )
            elif training_executed:
                # A durable candidate already exists. Do not replay the
                # optimizer input because PPO/evaluation/promotion failed.
                self.store.finalize_events(
                    cycle_id=cycle_id,
                    consumed=True,
                )
                self.store.finalize_pages(
                    cycle_id=cycle_id,
                    consumed=True,
                )
            else:
                self.store.finalize_events(
                    cycle_id=cycle_id,
                    consumed=False,
                )
                self.store.finalize_pages(
                    cycle_id=cycle_id,
                    consumed=False,
                )

            print(
                "[CONTINUAL] cycle failed "
                f"cycle={cycle_id} "
                f"error={exc!r}"
            )
            return result

        finally:
            await self._rewarm_serving_model()

    async def run_forever(
        self,
    ) -> None:
        if not self.enabled:
            print(
                "[CONTINUAL] service disabled"
            )
            return

        print(
            "[CONTINUAL] service started "
            f"min_events={self.settings.min_events_per_cycle} "
            "corpus_pages="
            f"{self.settings.recipe.corpus_pages_per_cycle} "
            f"auto_train={self.settings.auto_train} "
            f"auto_evaluate={self.settings.auto_evaluate} "
            f"ppo={self.settings.ppo_enabled} "
            f"auto_promote={self.settings.auto_promote}"
        )

        try:
            while not (
                self._stop
                .is_set()
            ):
                try:
                    rolled_back = (
                        await
                        self._apply_requested_rollback()
                    )

                    if not rolled_back:
                        await self.run_cycle()

                except asyncio.CancelledError:
                    raise

                except Exception as exc:
                    print(
                        "[CONTINUAL] controller tick failed "
                        f"error={exc!r}"
                    )

                try:
                    await asyncio.wait_for(
                        self._wakeup.wait(),
                        timeout=(
                            self.settings
                            .poll_seconds
                        ),
                    )

                except asyncio.TimeoutError:
                    pass

                finally:
                    self._wakeup.clear()

        except asyncio.CancelledError:
            print(
                "[CONTINUAL] service stopped"
            )
            raise
