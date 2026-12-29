from threading import (
    RLock,
)

from config import (
    ModelProfileSettings,
    Settings,
)

from subagents.llm.runtime.adapter_overlay import (
    active_hub_overlay_target_model_key,
    apply_hub_adapter_overlay,
    apply_profile_adapter_overlay,
)

from subagents.llm.runtime.artifact_cache import (
    ModelArtifactCache,
    physical_model_signature,
)

from subagents.llm.runtime.base import (
    GenerationOutput,
    LLMBackend,
)

from subagents.llm.runtime.factory import (
    build_model_backend,
)

from subagents.llm.runtime.memory import (
    release_unused_accelerator_memory,
)

from subagents.llm.runtime.prompt_guard import (
    ControlTokenGuard,
)

from subagents.llm.runtime.registry import (
    ModelRegistry,
)

from subagents.llm.runtime.residency import (
    ModelResidencyController,
    ModelResidencySnapshot,
)


def user_store_profile_settings(profile: dict, profiles: dict | None = None) -> ModelProfileSettings:
    """The pinned profile of an account's model-store connection: a whole model, or an adapter served on the store
    base it was trained on (both versions pinned, each fetched and checked before it loads).

    When the operator already serves that base (store name and version) through a profile of their own, such as the
    hub's Ministral, the connection is that profile with the account's adapter: the operator's loader, and the same
    physical base, so a loaded base is shared instead of loaded twice.
    """
    adapter = profile.get("store_kind") == "adapter"
    name = profile["base_model"] if adapter else profile["model"]
    version = int(profile["base_version"] if adapter else profile["store_version"])
    adapter_pin = ({"adapter_store_name": profile["model"], "adapter_store_version": int(profile["store_version"])}
                   if adapter else {"adapter_store_name": None, "adapter_store_version": None})
    from services.extensions.local_sources import served_profiles

    operator_key = served_profiles(profiles).get((name, version))
    if operator_key is not None:
        return profiles[operator_key].model_copy(update=adapter_pin)
    return ModelProfileSettings(backend="hf-causal", quantization="bnb4", worker_prompt_profile="compact",
                                model_store_name=name, model_store_version=version,
                                **{k: v for k, v in adapter_pin.items() if v is not None})


class ModelManager:
    """
    Process-local owner of configured model backends.

    Responsibilities:
    - logical model profile discovery
    - lazy backend construction
    - backend caching through ModelRegistry
    - bounded model residency / LRU eviction
    - explicit load/unload lifecycle
    - backend-native generation measurements
    - diagnostics

    It deliberately does NOT decide request priority or GPU
    scheduling. InferenceCoordinator owns that boundary.

    Residency is intentionally separate from scheduling:

        ModelManager / ModelResidencyController
            decide which backends may remain loaded.

        InferenceCoordinator / GpuScheduler
            decide when model work may enter the accelerator
            execution boundary.
    """

    def __init__(
        self,
        settings: Settings,
        registry: (
            ModelRegistry
            | None
        ) = None,
        checkpoint_id_override: (
            str | None
        ) = None,
        allow_unpromoted_checkpoint_override: bool = False,
    ) -> None:
        self.settings = (
            settings
        )

        self.registry = (
            registry
            if registry is not None
            else ModelRegistry()
        )

        self.checkpoint_id_override = (
            checkpoint_id_override
        )

        self.allow_unpromoted_checkpoint_override = (
            allow_unpromoted_checkpoint_override
        )

        # Per tokenizer object: its control tokens never change while it is loaded.
        self._prompt_guards: dict[
            int,
            tuple[object, ControlTokenGuard],
        ] = {}
        self._verified_store_artifacts: set[tuple[str, str, int]] = set()
        self._store_artifacts_lock = RLock()

        self.artifact_cache = (
            ModelArtifactCache(
                settings
                .model_artifact_cache_root,
                materialize_quantized=(
                    settings
                    .model_artifact_cache_materialize_quantized
                ),
                prefetch=(
                    settings
                    .model_artifact_cache_prefetch
                ),
            )
            if (
                settings
                .model_artifact_cache_enabled
            )
            else None
        )

        self.residency = (
            ModelResidencyController(
                max_loaded_models=(
                    settings
                    .model_max_loaded_models
                ),

                pinned_model_keys=(
                    [
                        *(
                            [
                                settings
                                .hub_model_key,
                            ]
                            if (
                                settings
                                .model_pin_hub
                            )
                            else []
                        ),

                        *settings
                        .model_pinned_keys,
                    ]
                ),
            )
        )

        # ModelRegistry owns per-entry locking. This manager-level
        # lock protects the multi-step "plan eviction -> unload ->
        # load target -> update LRU" transaction.
        self._residency_lock = (
            RLock()
        )

        self._register_profiles()

    # ========================================================
    # REGISTRATION
    # ========================================================

    def register_user_model(self, profile: dict) -> str:
        """Register an account's own model connection under its own key and return the key.

        An upload (``uploaded``) loads from its sealed folder. A ``local`` connection whose source is the model store
        names the store artifact and version, so the checked fetch into the server's model cache runs before it
        loads; one whose source is an allowed folder loads from that folder (owner direction 6 Dec 2026). All are
        Transformers causal models in 4-bit with the compact worker prompt.
        """
        source = profile.get("source") if profile.get("backend") == "local" else None
        if source == "store":
            key = f"user-store-{profile['id']}"
            settings = user_store_profile_settings(profile, self.settings.model_profiles)
        elif source == "folder":
            from services.extensions.local_sources import LocalSourceError, resolve_folder_model

            # Checked again at every registration: the operator may have withdrawn the folder since it was saved.
            try:
                folder = resolve_folder_model(profile.get("model_path"))["model_path"]
            except LocalSourceError:
                from services.extensions.diagnostics import PublicError
                raise PublicError("That model folder is no longer allowed on this server.") from None
            key = f"user-folder-{profile['id']}"
            settings = ModelProfileSettings(backend="hf-causal", model_path=folder,
                                            quantization="bnb4", worker_prompt_profile="compact")
        else:
            key = "user-upload-" + profile["id"]
            settings = None
        with self._residency_lock:
            if settings is not None:
                current = self.settings.model_profiles.get(key)
                if current is not None and current != settings:
                    # The connection was re-pinned (another version or folder): unload the old one first.
                    if self.registry.exists(key) and self.is_loaded(key):
                        self.unload(key)
                    self.settings.model_profiles[key] = settings
                elif current is None:
                    self.settings.model_profiles[key] = settings
                if not self.registry.exists(key):
                    self.registry.register_lazy(key, lambda: self._build_backend(key))
                return key
            if key not in self.settings.model_profiles:
                self.settings.model_profiles[key] = ModelProfileSettings(backend="hf-causal", model_path=profile["model_path"], quantization="bnb4", worker_prompt_profile="compact")
                self.registry.register_lazy(key, lambda: self._build_backend(key))
        return key

    def register_profile(self, model_key: str) -> None:
        """Make a profile added to the settings after start loadable (a specialist Janus just promoted)."""
        with self._residency_lock:
            if self.settings.model_profile(model_key) is None:
                raise KeyError(f"No model profile named {model_key!r}.")
            if not self.registry.exists(model_key):
                self.registry.register_lazy(model_key, lambda: self._build_backend(model_key))

    def _register_profiles(
        self,
    ) -> None:
        for (
            model_key,
            profile,
        ) in (
            self.settings
            .model_profiles
            .items()
        ):
            if not (
                profile.enabled
            ):
                continue

            def loader(
                model_key=model_key,
            ) -> LLMBackend:
                return (
                    self._build_backend(
                        model_key
                    )
                )

            self.registry.register_lazy(
                model_key,
                loader,
            )

    # ========================================================
    # BACKEND CONSTRUCTION
    # ========================================================

    def _prepare_profile_artifacts(self, model_key: str) -> None:
        with self._store_artifacts_lock:
            self._prepare_profile_artifacts_locked(model_key)

    def _prepare_profile_artifacts_locked(self, model_key: str) -> None:
        """Fetch missing pinned artifacts into the local cache and verify existing copies."""
        profile = self.settings.model_profile(model_key)
        if profile is None:
            return

        artifacts = (
            ("model", profile.model_store_name, profile.model_store_version, profile.model_path),
            ("adapter", profile.adapter_store_name, profile.adapter_store_version, profile.adapter_path),
        )
        pending = []
        for kind, name, version, configured_path in artifacts:
            if name is None or version is None:
                continue
            target = (
                self.settings.resolve_project_path(configured_path)
                if configured_path is not None
                else self.settings.model_store_cache_path(name)
            )
            cache_key = (str(target.resolve()), name, version)
            if cache_key not in self._verified_store_artifacts:
                pending.append((kind, name, version, target, cache_key))
        if not pending:
            return

        from learning.model_store import (
            ModelStore,
            ModelStoreUnavailable,
            load_store_config,
        )

        store_config = load_store_config(self.settings.model_store_file)
        store = ModelStore(store_config) if store_config is not None else None

        for kind, name, version, target, cache_key in pending:
            if target.exists() or target.is_symlink():
                if store is None:
                    receipt = ModelStore.verify_local_receipt(
                        name,
                        target,
                        version=version,
                    )
                else:
                    try:
                        receipt = store.verify_local_model(
                            name,
                            target,
                            version=version,
                        )
                    except ModelStoreUnavailable:
                        receipt = ModelStore.verify_local_receipt(
                            name,
                            target,
                            version=version,
                        )
                if not receipt["matches"]:
                    reason = receipt.get("reason", "content_mismatch")
                    raise RuntimeError(
                        f"The local {kind} cache for model profile '{model_key}' does not match "
                        f"pinned server artifact '{name}' version {version} ({reason}); refusing to serve it."
                    )
                source = "local receipt" if receipt.get("source") == "local_receipt" else "store"
                print(
                    f"[MODEL] Verified local {kind} cache key='{model_key}' "
                    f"artifact='{name}' version={version} files={receipt['files']} source={source}"
                )
            else:
                if store is None:
                    raise RuntimeError(
                        f"Model profile '{model_key}' needs server artifact '{name}' version {version}, "
                        "but JANUS_MODEL_STORE_FILE is absent, insecure, or invalid."
                    )
                receipt = store.fetch_model(name, target, version=version)
                print(
                    f"[MODEL] Fetched {kind} from model store key='{model_key}' "
                    f"artifact='{name}' version={version} files={receipt['files']} bytes={receipt['bytes']}"
                )
            self._verified_store_artifacts.add(cache_key)

    def _build_backend(
        self,
        model_key: str,
    ) -> LLMBackend:
        self._prepare_profile_artifacts(model_key)
        profile = (
            self.settings
            .require_model_profile(
                model_key
            )
        )

        print(
            "[MODEL] Building backend "
            f"key='{model_key}' "
            f"backend='{profile.backend}'"
        )

        cache_resolution = (
            self.artifact_cache.resolve(
                profile
            )
            if (
                self.artifact_cache
                is not None
                and profile.model_path
                is not None
                and (
                    profile.backend
                    == "ministral"
                )
                and (
                    profile.quantization
                    == "bnb4"
                )
            )
            else None
        )

        if (
            cache_resolution
            is None
        ):
            backend = (
                build_model_backend(
                    profile
                )
            )

        else:
            backend = (
                build_model_backend(
                    profile,
                    model_path_override=(
                        cache_resolution.path
                    ),
                )
            )

        if (
            self.artifact_cache
            is not None
            and cache_resolution
            is not None
            and not cache_resolution.hit
        ):
            self.artifact_cache.materialize(
                profile=profile,
                backend=backend,
                cache_key=(
                    cache_resolution.key
                ),
            )

        backend = (
            apply_profile_adapter_overlay(
                backend=backend,
                model_key=model_key,
                adapter_path=(
                    profile.adapter_path
                ),
            )
        )

        model_path = (
            profile.model_path
        )

        if model_path is None:
            return backend

        return (
            apply_hub_adapter_overlay(
                backend=backend,
                model_key=model_key,
                base_model_path=model_path,
                checkpoint_id_override=(
                    self.checkpoint_id_override
                ),
                allow_unpromoted_override=(
                    self.allow_unpromoted_checkpoint_override
                ),
            )
        )

    # ========================================================
    # PROFILE RESOLUTION
    # ========================================================

    def model_profile(
        self,
        model_key: str,
    ) -> ModelProfileSettings:
        profile = (
            self.settings
            .model_profile(
                model_key
            )
        )

        if (
            profile
            is None
        ):
            raise KeyError(
                "Model profile "
                f"'{model_key}' "
                "is not configured."
            )

        return (
            profile
        )

    # ========================================================
    # DISCOVERY
    # ========================================================

    def exists(
        self,
        model_key: str,
    ) -> bool:
        return (
            self.registry
            .exists(
                model_key
            )
        )

    def is_loaded(
        self,
        model_key: str,
    ) -> bool:
        return (
            self.registry
            .is_loaded(
                model_key
            )
        )

    def list_models(
        self,
    ) -> list[str]:
        return (
            self.registry
            .list_models()
        )

    def list_loaded_models(
        self,
    ) -> list[str]:
        return (
            self.registry
            .list_loaded_models()
        )

    def residency_snapshot(
        self,
    ) -> ModelResidencySnapshot:
        return (
            self.residency
            .snapshot(
                self.list_loaded_models()
            )
        )

    # ========================================================
    # RESIDENCY
    # ========================================================

    def _prepare_residency_for_load(
        self,
        model_key: str,
    ) -> list[str]:
        loaded = (
            self.registry
            .list_loaded_models()
        )

        victims = (
            self.residency
            .plan_load(
                target_model_key=(
                    model_key
                ),

                loaded_model_keys=(
                    loaded
                ),
            )
        )

        evicted: list[str] = []

        for victim in victims:
            print(
                "[MODEL] Residency eviction "
                f"victim='{victim}' "
                f"target='{model_key}'"
            )

            if (
                self.registry
                .unload(
                    victim
                )
            ):
                self.residency.forget(
                    victim
                )

                evicted.append(
                    victim
                )

        return evicted

    def _find_shareable_loaded_model(
        self,
        target_model_key: str,
    ) -> str | None:
        if not (
            self.settings
            .model_shared_base_enabled
        ):
            return None

        # Profile sharing inspects the physical model signature before the lazy
        # backend loader runs. Materialize pinned store artifacts first so a
        # cold cache can be fetched from the configured model store before
        # require_model_profile validates its local paths.
        self._prepare_profile_artifacts(
            target_model_key
        )

        target_profile = (
            self.settings
            .require_model_profile(
                target_model_key
            )
        )

        target_signature = (
            physical_model_signature(
                target_profile
            )
        )

        if not target_signature:
            return None

        dynamic_hub_target = (
            active_hub_overlay_target_model_key()
        )

        for source_model_key in (
            self.registry
            .list_loaded_models()
        ):
            if (
                source_model_key
                == target_model_key
            ):
                continue

            # A dynamic Hub continual-learning adapter is not yet part of the
            # shared-profile switcher. Fail closed to ordinary reload for only
            # the logical model it targets.
            if dynamic_hub_target in {
                source_model_key,
                target_model_key,
            }:
                continue

            source_profile = (
                self.settings
                .require_model_profile(
                    source_model_key
                )
            )

            if (
                physical_model_signature(
                    source_profile
                )
                != target_signature
            ):
                continue

            backend = (
                self.registry
                .get(
                    source_model_key
                )
            )

            supports = getattr(
                backend,
                "supports_profile_switching",
                None,
            )

            if (
                not callable(
                    supports
                )
                or not supports()
            ):
                continue

            if getattr(
                backend,
                "_hub_overlay_applied",
                False,
            ):
                continue

            return source_model_key

        return None

    def _switch_shared_backend(
        self,
        *,
        source_model_key: str,
        target_model_key: str,
    ) -> LLMBackend:
        source_profile = (
            self.settings
            .require_model_profile(
                source_model_key
            )
        )

        target_profile = (
            self.settings
            .require_model_profile(
                target_model_key
            )
        )

        backend = (
            self.registry
            .move_loaded_backend(
                source_model_key,
                target_model_key,
            )
        )

        try:
            activate = getattr(
                backend,
                "activate_profile_adapter",
            )

            activate(
                target_model_key,
                target_profile.adapter_path,
            )

        except Exception:
            self.registry.move_loaded_backend(
                target_model_key,
                source_model_key,
            )

            # Best-effort restore of the previously-good logical profile.
            try:
                activate(
                    source_model_key,
                    source_profile.adapter_path,
                )
            except Exception:
                pass

            raise

        self.residency.forget(
            source_model_key
        )

        self.residency.touch(
            target_model_key
        )

        print(
            "[MODEL] Shared-base switch "
            f"source='{source_model_key}' "
            f"target='{target_model_key}'"
        )

        return backend

    # ========================================================
    # LIFECYCLE
    # ========================================================

    def load(
        self,
        model_key: str,
    ) -> LLMBackend:
        with self._residency_lock:
            if not (
                self.registry
                .exists(
                    model_key
                )
            ):
                raise KeyError(
                    f"Model '{model_key}' "
                    "is not registered."
                )

            if not (
                self.registry
                .is_loaded(
                    model_key
                )
            ):
                reusable_model_key = (
                    self
                    ._find_shareable_loaded_model(
                        model_key
                    )
                )

                if (
                    reusable_model_key
                    is not None
                ):
                    return (
                        self
                        ._switch_shared_backend(
                            source_model_key=(
                                reusable_model_key
                            ),
                            target_model_key=(
                                model_key
                            ),
                        )
                    )

                self._prepare_residency_for_load(
                    model_key
                )

            backend = (
                self.registry
                .get(
                    model_key
                )
            )

            self.residency.touch(
                model_key
            )

            return backend

    def unload(
        self,
        model_key: str,
    ) -> bool:
        with self._residency_lock:
            unloaded = (
                self.registry
                .unload(
                    model_key
                )
            )

            if unloaded:
                self.residency.forget(
                    model_key
                )

            return unloaded

    def unload_all(
        self,
    ) -> list[str]:
        """
        Release every backend currently cached by this model
        manager while preserving all lazy model registrations.
        """

        with self._residency_lock:
            unloaded = (
                self.registry
                .unload_all()
            )

            self.residency.clear()

            return unloaded

    def _clear_room_for_hub(
        self,
        model_key: str,
    ) -> list[str]:
        """Unload every other non-pinned backend before the hub generates, when the deployment asks for it
        (``model_hub_generates_alone``; owner, 8 Dec 2026: strictly one model in VRAM). Specialists are untouched:
        only a hub generation clears room, and pinned models always stay."""
        if not (
            getattr(self.settings, "model_hub_generates_alone", False)
            and model_key == self.settings.hub_model_key
        ):
            return []

        with self._residency_lock:
            others = [
                key
                for key in self.registry.list_loaded_models()
                if key != model_key and key not in self.residency.pinned_model_keys
            ]
            unloaded = []
            for key in others:
                print(
                    "[MODEL] Single-model rule: unloading "
                    f"'{key}' before the hub generates"
                )
                if self.registry.unload(key):
                    self.residency.forget(key)
                    unloaded.append(key)
            return unloaded

    def _post_generation_cleanup(
        self,
        model_key: str,
    ) -> None:
        # Completed generation means this physical/logical model is hot.
        self.residency.touch(
            model_key
        )

        # Shared-base serving deliberately retains live model tensors.
        # Only unused allocator blocks / unreachable temporary tensors
        # are reclaimed here.
        if (
            self.settings
            .model_trim_accelerator_cache_after_generation
        ):
            release_unused_accelerator_memory()

            print(
                "[MODEL] Released unused accelerator cache "
                f"after generation model='{model_key}'"
            )

    # ========================================================
    # GENERATION
    # ========================================================

    def _guarded(
        self,
        backend: LLMBackend,
        messages: list[
            dict[str, str]
        ],
    ) -> list[dict[str, str]]:
        """
        Message text with the backend tokenizer's control-token strings defused.

        Every local backend renders its prompt with its own tokenizer, which would
        otherwise encode such strings found in retrieved, crawled or tool text as
        real turn boundaries. A backend without a Hugging Face tokenizer (the
        Ministral hub's mistral-common tokenizer never parses control tokens out
        of text) needs no change.
        """
        tokenizer = getattr(
            backend,
            "tokenizer",
            None,
        )

        if tokenizer is None:
            return messages

        guard = self._prompt_guards.get(
            id(tokenizer)
        )

        if guard is None or guard[0] is not tokenizer:
            guard = (
                tokenizer,
                ControlTokenGuard.for_tokenizer(
                    tokenizer
                ),
            )

            self._prompt_guards[
                id(tokenizer)
            ] = guard

        return guard[1].messages(
            messages
        )

    def generate(
        self,
        model_key: str,
        messages: list[
            dict[str, str]
        ],
        max_new_tokens: int,
    ) -> str:
        backend = (
            self.load(
                model_key
            )
        )

        self._clear_room_for_hub(
            model_key
        )

        try:
            return (
                backend.generate(
                    self._guarded(
                        backend,
                        messages,
                    ),
                    max_new_tokens=(
                        max_new_tokens
                    ),
                )
            )

        finally:
            self._post_generation_cleanup(
                model_key
            )

    def generate_observed(
        self,
        model_key: str,
        messages: list[
            dict[str, str]
        ],
        max_new_tokens: int,
    ) -> GenerationOutput:
        """
        Execute generation while preserving backend-native
        observability information.

        Backends that support exact token accounting return it
        through GenerationOutput.

        Backends that have not yet implemented specialized
        instrumentation inherit LLMBackend.generate_observed(),
        which remains backward compatible.
        """

        backend = (
            self.load(
                model_key
            )
        )

        self._clear_room_for_hub(
            model_key
        )

        try:
            return (
                backend
                .generate_observed(
                    self._guarded(
                        backend,
                        messages,
                    ),
                    max_new_tokens=(
                        max_new_tokens
                    ),
                )
            )

        finally:
            self._post_generation_cleanup(
                model_key
            )
