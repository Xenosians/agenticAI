from functools import lru_cache
from pathlib import Path
import re
from typing import Annotated
from urllib.parse import urlsplit

from config.path_portability import (
    resolve_portable_path,
)

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from pydantic_settings import (
    BaseSettings,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.sources import EnvSettingsSource, DotEnvSettingsSource, SecretsSettingsSource


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

# One exact DNS name, as a certificate carries it; no wildcard.
CERTIFICATE_NAME = re.compile(
    r"(?=.{1,253}\Z)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
)
LOCAL_MODEL_BACKENDS = frozenset({
    "ministral",
    "qwen-funccall",
    "qwen3",
    "qwen-coder",
    "hf-causal",
})


class ModelProfileSettings(
    BaseModel
):
    """
    Configuration for one logical model profile.

    Roles such as Hub, Account, Access, or Developer refer to
    logical model keys instead of directly depending on model
    brands, filesystem paths, quantization methods, or backend
    implementations.

    Deployment-specific runtime choices belong here.
    """

    backend: str

    model_path: (
        Path | None
    ) = None

    # Optional PEFT/LoRA adapter layered over model_path at runtime.
    #
    # This lets specialist candidates share the base checkpoint
    # instead of requiring a second fully merged model copy.
    adapter_path: (
        Path | None
    ) = None

    # Optional immutable source for a model fetched into model_path on first use.
    # The version pin prevents a store's current manifest from silently changing
    # the model selected for a serving role.
    model_store_name: str | None = None
    model_store_version: int | None = Field(default=None, ge=1, strict=True)

    # Optional immutable source for an adapter fetched into adapter_path.
    adapter_store_name: str | None = None
    adapter_store_version: int | None = Field(default=None, ge=1, strict=True)

    enabled: bool = True

    # ============================================================
    # MODEL RUNTIME PROFILE
    # ============================================================

    # auto:
    #   Detect checkpoint-native quantization where supported.
    #
    # none:
    #   Load without additional quantization.
    #
    # fp8:
    #   Transformers FineGrainedFP8Config.
    #
    # bnb4:
    #   bitsandbytes 4-bit quantization.
    quantization: str = (
        "auto"
    )

    compute_dtype: str = (
        "bfloat16"
    )

    # Model parameter storage/loading dtype.
    #
    # "auto" preserves checkpoint/backend-native dtype behavior.
    model_dtype: str = (
        "auto"
    )

    device_map: (
        str | None
    ) = (
        "auto"
    )

    # ============================================================
    # WORKER PROMPT PROFILE
    #
    # standard:
    #   Full descriptive capability protocol for larger models.
    #
    # compact:
    #   Bounded tool-call protocol intended for small specialist
    #   models. Authority and execution semantics remain unchanged.
    # compact_grounded:
    #   Opt-in candidate protocol without example target identifiers.
    # ============================================================

    worker_prompt_profile: str = (
        "standard"
    )

    # Hub routing uses its own prompt contract. Compact routing is an explicit
    # serving choice; it does not change specialist prompts or train/promote an
    # adapter, and its evidence is not admitted to the standard Hub curriculum.
    router_prompt_profile: str = "standard"

    # ============================================================
    # FP8 OPTIONS
    # ============================================================

    dequantize_fp8: bool = (
        True
    )

    # ============================================================
    # BITSANDBYTES 4-BIT OPTIONS
    # ============================================================

    bnb_4bit_quant_type: str = (
        "nf4"
    )

    bnb_4bit_use_double_quant: bool = (
        True
    )

    # ============================================================
    # OPTIONAL OFFLOAD
    # ============================================================

    offload_folder: (
        Path | None
    ) = None

    @field_validator(
        "backend"
    )
    @classmethod
    def validate_backend(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        if not normalized:
            raise ValueError(
                "Model backend must not be empty."
            )

        return normalized

    @field_validator(
        "model_store_name",
        "adapter_store_name",
    )
    @classmethod
    def validate_model_store_name(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = value.strip()
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
            r"(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,127}){0,3}",
            normalized,
        ) or ".." in normalized.split("/"):
            raise ValueError(
                "model store names must be safe names with at most four path parts"
            )
        return normalized

    @model_validator(mode="after")
    def validate_model_store_pins(self) -> "ModelProfileSettings":
        pairs = (
            ("model_store_name", self.model_store_name, self.model_store_version),
            ("adapter_store_name", self.adapter_store_name, self.adapter_store_version),
        )
        for label, name, version in pairs:
            if (name is None) != (version is None):
                raise ValueError(
                    f"{label} and its version must be configured together"
                )
            if name is not None and self.backend not in LOCAL_MODEL_BACKENDS:
                raise ValueError(
                    "model-store artifacts can only be configured for local model backends"
                )
        return self

    @field_validator(
        "worker_prompt_profile", "router_prompt_profile"
    )
    @classmethod
    def validate_prompt_profile(
        cls,
        value: str,
        info: ValidationInfo,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "standard",
            "compact",
        }

        if info.field_name == "worker_prompt_profile":
            supported.add("compact_grounded")

        if normalized not in supported:
            raise ValueError(
                "prompt profile must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "quantization"
    )
    @classmethod
    def validate_quantization(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "auto",
            "bnb4",
            "fp8",
            "none",
        }

        if normalized not in supported:
            raise ValueError(
                "Model quantization must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "compute_dtype"
    )
    @classmethod
    def validate_compute_dtype(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "bfloat16",
            "float16",
            "float32",
        }

        if normalized not in supported:
            raise ValueError(
                "Model compute_dtype must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "model_dtype"
    )
    @classmethod
    def validate_model_dtype(
        cls,
        value: str,
    ) -> str:

        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "auto",
            "bfloat16",
            "float16",
            "float32",
        }

        if normalized not in supported:

            raise ValueError(
                "Model model_dtype must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "bnb_4bit_quant_type"
    )
    @classmethod
    def validate_bnb_quant_type(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "fp4",
            "nf4",
        }

        if normalized not in supported:
            raise ValueError(
                "bnb_4bit_quant_type must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "device_map"
    )
    @classmethod
    def validate_device_map(
        cls,
        value: (
            str | None
        ),
    ) -> (
        str | None
    ):
        if value is None:
            return None

        normalized = (
            value.strip()
        )

        if not normalized:
            return None

        return normalized


class MachineProfileSource(
    PydanticBaseSettingsSource
):
    """
    Settings declared by this machine's Lua profile.

    Links (directory, router, ticketing, mailbox lab, model profiles) are
    declared once per machine in the mounted Lua profile; credentials are
    resolved from its private secrets file. See services/lua_adapters/profile.py.
    """

    def get_field_value(
        self,
        field,
        field_name,
    ):
        # Values are supplied together by __call__.
        return None, field_name, False

    def __call__(
        self,
    ) -> dict:
        from services.lua_adapters.profile import settings_values
        if not hasattr(self, "profile_values"):
            self.profile_values = settings_values()
        omitted = getattr(self, "explicit_fields", set())
        return {key: value for key, value in self.profile_values.items() if key not in omitted}


class _ProfileSourceFilter:
    """Filter app-owned source instances before they parse stale link values."""

    def __init__(self, original, controlled):
        self.__dict__.update(original.__dict__)
        self.controlled = controlled
        if hasattr(self, "env_vars"):
            prefix = self.env_prefix if self.case_sensitive else self.env_prefix.lower()
            names = {prefix + (name if self.case_sensitive else name.lower()) for name in controlled}
            delimiter = getattr(self, "env_nested_delimiter", None)
            self.env_vars = {key: value for key, value in self.env_vars.items()
                if key not in names and not (delimiter and any(key.startswith(name + delimiter) for name in names))}

    def get_field_value(self, field, field_name):
        if field_name in self.controlled:
            return None, field_name, False
        return super().get_field_value(field, field_name)

    def prepare_field_value(self, field_name, field, value, value_is_complex):
        if field_name in self.controlled:
            return None
        return super().prepare_field_value(field_name, field, value, value_is_complex)


class _ProfileEnvSource(_ProfileSourceFilter, EnvSettingsSource):
    pass


class _ProfileDotEnvSource(_ProfileSourceFilter, DotEnvSettingsSource):
    pass


class _ProfileSecretSource(_ProfileSourceFilter, SecretsSettingsSource):
    pass


class Settings(
    BaseSettings
):
    """
    Central validated configuration provider for the AI service.

    Deployment-specific values enter application code through
    this object instead of being read directly from os.environ
    throughout the runtime.
    """

    model_config = (
        SettingsConfigDict(
            env_file=(
                PROJECT_ROOT
                / ".env"
            ),
            env_file_encoding=(
                "utf-8"
            ),
            case_sensitive=False,
            extra="ignore",
        )
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # The machine's Lua profile declares its links; it outranks the
        # environment and .env, so a container never connects to a stale
        # host or credential left in either. Explicit arguments still win.
        machine = MachineProfileSource(settings_cls)
        controlled = set(machine())
        explicit = set(init_settings())
        machine.explicit_fields = explicit
        # pydantic-settings deep-merges dict fields across sources, so an
        # allow-list such as git_repositories or model_profiles given
        # explicitly would gain the environment's entries too (found by the
        # clean CI run, 2 Dec 2026). A field set explicitly is taken whole:
        # the lower sources never add to it.
        return (
            init_settings,
            machine,
            _ProfileEnvSource(env_settings, controlled | explicit),
            _ProfileDotEnvSource(dotenv_settings, controlled | explicit),
            _ProfileSecretSource(file_secret_settings, controlled | explicit),
        )

    # ============================================================
    # AI SERVICE
    # ============================================================

    ai_host: str = (
        "127.0.0.1"
    )

    ai_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
    )

    # ============================================================
    # PHOENIX CALLBACK TRANSPORT
    # ============================================================

    job_websocket_enabled: bool = True
    job_metrics_enabled: bool = True

    # Janus run graph (services/run_graph.py): one owner-only JSONL file of allowlisted spans per owner. Unset keeps
    # tracing off (tests, deployments that do not want it); the owner's machine sets it in start_stack.py.
    run_graph_dir: Path | None = None

    phoenix_base_url: (
        str | None
    ) = None

    itsm_internal_job_token: (
        str | None
    ) = None

    phoenix_http_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
    )

    # Separate, opt-in local SMTP/IMAP lab. The model cannot choose hosts,
    # container names, commands, ports, or a public mail domain.
    mailbox_lab_enabled: bool = False
    mailbox_lab_domain: str = "itsm.test"
    mailbox_smtp_port: int = Field(default=1587, ge=1024, le=65535)
    mailbox_imap_port: int = Field(default=1143, ge=1024, le=65535)
    mailbox_timeout_seconds: float = Field(default=10.0, gt=0, le=30)
    mailbox_provisioning_lock_path: Path = PROJECT_ROOT / ".runtime/mailbox-provisioning.lock"

    @field_validator("mailbox_lab_domain")
    @classmethod
    def validate_mailbox_lab_domain(cls, value: str) -> str:
        import re
        if not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+test", value) or len(value) > 253:
            raise ValueError("MAILBOX_LAB_DOMAIN must be an exact lowercase .test domain.")
        return value

    # ============================================================
    # DURABLE JOB LIVENESS
    # ============================================================

    job_heartbeat_interval_seconds: float = Field(
        default=30.0,
        gt=0,
    )

    # ============================================================
    # DURABLE COMPLETION OUTBOX
    # ============================================================

    completion_outbox_path: Path = (
        Path(
            ".runtime/"
            "completion_outbox.sqlite3"
        )
    )

    outbox_retry_seconds: float = Field(
        default=5.0,
        gt=0,
    )

    outbox_batch_size: int = Field(
        default=100,
        ge=1,
    )

    # ============================================================
    # DURABLE APPROVAL STORE
    # ============================================================

    approval_store_path: Path = (
        Path(
            ".runtime/"
            "approvals.sqlite3"
        )
    )

    # ============================================================
    # LEARNING / TRAJECTORY CAPTURE
    #
    # Raw runtime trajectories are evidence only.
    #
    # They are sanitized before persistence and are NOT
    # automatically eligible for model training.
    # ============================================================

    learning_capture_enabled: bool = (
        False
    )

    learning_trajectory_path: Path = (
        Path(
            ".runtime/"
            "learning/"
            "trajectories.jsonl"
        )
    )
    
    learning_correction_path: Path = (
        Path(
            ".runtime/"
            "learning/"
            "corrections.jsonl"
        )
    )

    learning_context_path: Path = (
        Path(".runtime/learning/continual/context-records.jsonl")
    )

    # Candidate training runs started from the Learning page (one at a time).
    learning_run_root: Path = (
        Path(".runtime/learning/runs")
    )

    # ============================================================
    # DEVELOPER WORKSPACE
    # ============================================================

    process_workspace_root: Path = (
        PROJECT_ROOT
    )

    # ============================================================
    # GOVERNED GIT REPOSITORIES
    #
    # Model-facing Git capabilities receive logical repository
    # identifiers only.
    #
    # Physical paths remain trusted configuration.
    #
    # Relative repository paths are resolved beneath
    # PROCESS_WORKSPACE_ROOT.
    # ============================================================

    git_default_repository: str = (
        "ai"
    )

    git_repositories: dict[
        str,
        Path,
    ] = Field(
        default_factory=lambda: {
            "ai":
                Path("."),
        }
    )

    # ============================================================
    # AGENT DEFINITIONS
    # ============================================================

    agents_dir: Path = (
        PROJECT_ROOT
        / "subagents"
        / "agents"
    )

    # ============================================================
    # MODEL PROFILES
    # ============================================================

    hub_model_key: str = (
        "hub-main"
    )

    # ============================================================
    # NETWORKING (OpenWrt, read only)
    # ============================================================

    openwrt_base_url: str | None = None
    openwrt_username: str | None = None
    openwrt_password: str | None = None
    openwrt_verify_tls: bool = True
    openwrt_allow_loopback_http: bool = False
    openwrt_timeout_seconds: float = Field(default=10.0, gt=0, le=60)

    # Tailscale network (tailnet) reads: an OAuth client that should hold only the
    # devices:core:read and dns:read scopes. Unset disables the tailnet tools.
    tailscale_client_id: str | None = None
    tailscale_client_secret: str | None = None
    tailscale_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    tailscale_read_attempts: int = Field(default=3, ge=1, le=5)
    tailscale_retry_wait_seconds: float = Field(default=0.5, ge=0, le=3)

    # Proxmox VE: cluster, node, guest, storage and task reads, plus governed
    # guest power actions (start, shutdown, reboot, force stop) that need the
    # owner's approval for one exact guest and confirm a task and read-back
    # receipt. Scope the API token to those reads and VM.PowerMgmt on /vms.
    proxmox_base_url: str | None = None
    proxmox_api_token_id: str | None = None
    proxmox_api_token_secret: str | None = None
    proxmox_verify_tls: bool = True
    proxmox_ca_file: Path | None = None
    # The certificate name when the HTTPS origin is an address without a DNS
    # entry (a LAN Proxmox). It changes only which name TLS verifies, never
    # whether verification runs.
    proxmox_server_name: str | None = None
    proxmox_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    # Other HTTPS origins for the same Proxmox host, comma separated, tried
    # when the tailnet name does not answer (for example the lab LAN address).
    # An entry may name the certificate to verify after a pipe:
    #   https://proxmox.example.invalid:8006|node.example.invalid
    proxmox_alt_urls: str | None = None
    proxmox_read_attempts: int = Field(default=3, ge=1, le=5)
    proxmox_retry_wait_seconds: float = Field(default=0.5, ge=0, le=3)
    # The public SSH key(s) a cloud-image VM profile installs through cloud-init (an authorized_keys-style
    # file of 1-4 OpenSSH public key lines; no password is ever set). Without it only installer VMs can be
    # created.
    proxmox_vm_ssh_public_key_file: Path | None = None

    # DNS integrity check: a public resolver asked by plain DNS, the same
    # provider's DNS-over-HTTPS address, and the names checked when the user
    # names none.
    dns_check_resolver: str = "1.1.1.1"
    dns_check_doh_url: str = "https://cloudflare-dns.com/dns-query"
    dns_check_names: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["example.com", "wikipedia.org", "github.com"])
    dns_check_timeout_seconds: float = Field(default=3.0, gt=0, le=15)

    @field_validator("dns_check_resolver")
    @classmethod
    def parse_dns_check_resolver(cls, value: str) -> str:
        import ipaddress
        try:
            return str(ipaddress.ip_address(value.strip()))
        except ValueError:
            raise ValueError("DNS_CHECK_RESOLVER must be an IP address, e.g. 1.1.1.1.") from None

    @field_validator("dns_check_doh_url")
    @classmethod
    def parse_dns_check_doh_url(cls, value: str) -> str:
        from urllib.parse import urlsplit
        parts = urlsplit(value.strip())
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("DNS_CHECK_DOH_URL must be an https:// address without credentials.")
        return value.strip()

    @field_validator("dns_check_names", mode="before")
    @classmethod
    def parse_dns_check_names(cls, value) -> list[str]:
        from services.dns_integrity import MAX_NAMES, normalized_name
        items = value.split(",") if isinstance(value, str) else list(value or [])
        names = list(dict.fromkeys(normalized_name(item) for item in items if str(item).strip()))
        if not names or len(names) > MAX_NAMES:
            raise ValueError(f"DNS_CHECK_NAMES must list 1 to {MAX_NAMES} host names separated by commas.")
        return names

    # ============================================================
    # PLATFORM OPERATIONS (runtime containers, service health)
    # ============================================================

    # Exact container names the operations tools may read; empty disables them.
    operations_containers: Annotated[list[str], NoDecode] = Field(default_factory=list)
    operations_docker_socket: Path = Path("/var/run/docker.sock")
    # name=url pairs. Empty derives the Phoenix and AI health URLs from the
    # PHOENIX_BASE_URL and AI_HOST/AI_PORT settings.
    operations_health_urls: Annotated[dict[str, str], NoDecode] = Field(default_factory=dict)
    operations_timeout_seconds: float = Field(default=3.0, gt=0, le=10)
    # Router interfaces the engineering drift view reads besides those a topology names.
    engineering_router_interfaces: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["lan", "wan"])

    @field_validator("operations_containers", mode="before")
    @classmethod
    def parse_operations_containers(cls, value) -> list[str]:
        import re
        items = value.split(",") if isinstance(value, str) else list(value or [])
        names: list[str] = []
        for item in items:
            name = str(item).strip()
            if not name:
                continue
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
                raise ValueError("OPERATIONS_CONTAINERS must list exact Docker container names separated by commas.")
            if name not in names:
                names.append(name)
        return names

    @field_validator("operations_health_urls", mode="before")
    @classmethod
    def parse_operations_health_urls(cls, value) -> dict[str, str]:
        import re
        if isinstance(value, str):
            pairs = [item.split("=", 1) for item in value.split(",") if item.strip()]
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError("OPERATIONS_HEALTH_URLS must be name=url pairs separated by commas.")
            value = {name.strip(): url.strip() for name, url in pairs}
        urls: dict[str, str] = {}
        for name, url in dict(value or {}).items():
            parsed = urlsplit(url)
            # Health probes never carry credentials, so a URL that embeds any is refused.
            if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", name) or parsed.scheme not in {"http", "https"}
                    or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment):
                raise ValueError(
                    "OPERATIONS_HEALTH_URLS entries need a short lowercase name and an http(s) URL "
                    "without credentials, query or fragment."
                )
            urls[name] = url
        if len(urls) > 10:
            raise ValueError("OPERATIONS_HEALTH_URLS accepts at most 10 endpoints.")
        return urls

    @field_validator("engineering_router_interfaces", mode="before")
    @classmethod
    def parse_engineering_router_interfaces(cls, value) -> list[str]:
        import re
        items = value.split(",") if isinstance(value, str) else list(value or [])
        names: list[str] = []
        for item in items:
            name = str(item).strip()
            if not name:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,31}", name):
                raise ValueError("ENGINEERING_ROUTER_INTERFACES must list logical OpenWrt interface names.")
            if name not in names:
                names.append(name)
        if len(names) > 16:
            raise ValueError("ENGINEERING_ROUTER_INTERFACES accepts at most 16 interfaces.")
        return names

    model_profiles: dict[
        str,
        ModelProfileSettings,
    ] = Field(
        default_factory=dict
    )

    # One private HTTPS tailnet store file is shared by model-serving fetches
    # and continual automation uploads. JANUS_MODEL_STORE_FILE takes priority;
    # the old continual name remains an environment compatibility alias.
    model_store_file: Path | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "JANUS_MODEL_STORE_FILE",
            "CONTINUAL_MODEL_STORE_FILE",
        ),
    )
    model_store_cache_root: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "janus" / "models",
        validation_alias=(
            "JANUS_MODEL_CACHE_ROOT"
        ),
    )

    # ============================================================
    # MODEL RESIDENCY POLICY
    #
    # GpuScheduler serializes accelerator work. Residency is a
    # separate concern: without an explicit bound, sequential use
    # of multiple specialists can leave every backend cached and
    # eventually exhaust VRAM / WSL memory.
    #
    # The default keeps the Hub resident plus one active specialist.
    # Non-pinned models are evicted using LRU when capacity is full.
    # ============================================================

    model_max_loaded_models: int = Field(
        default=2,
        ge=1,
    )

    # The hub generates with no other backend resident (owner, 8 Dec 2026: "strictly one model in VRAM at a
    # time" on the 6 GB GPU). Measured live: long-prompt hub generations ran below 1 tok/s 7.7% of the time alone
    # and 29.2% while a second model stayed loaded. Before each hub generation every other non-pinned backend is
    # unloaded; specialists still load beside the hub. Off by default: a larger GPU keeps both.
    model_hub_generates_alone: bool = (
        False
    )

    # The local hub writes its compact routing plan under generation-time format rules (16 Dec 2026): every closer
    # matches its container, and in the repair a read intent's capability list ends after its first disclosed name
    # (subagents/llm/runtime/plan_constraint.py). Measured live: 15 first plans that day were invalid JSON, 17 listed
    # two or more capabilities. Shapes format only: the plan is validated exactly as before. False = the free plan.
    hub_plan_constraint: bool = (
        True
    )

    # A specialist generation writes one canonical call [{"name":"<disclosed tool>","arguments":{...}}] or a
    # refusal (subagents/llm/runtime/plan_constraint.py, 17 Dec 2026): the disclosed catalog fixes the shape and
    # typed argument values while the call is being written. Off by default: owner rule 15 Dec 2026, a decoding
    # change switches on only when it wins the fixed test set, and on the Jira held-out set (40 cases) it scored
    # 29/40 against 32/40 without it (no invalid JSON left, but six calls closed before a requested argument).
    hub_specialist_constraint: bool = (
        False
    )

    # External model first, local model when it cannot be reached (owner decision 8 Dec 2026). A step whose
    # selected connection cannot be reached (no connection, a timeout, or the provider turning the request away
    # for now) runs on the local model that step uses without a connection, and the rest of the request stays
    # local. Each such step is named in the job's result (`local_fallbacks`). A connection that answered and failed
    # (authentication, truncated or malformed output) keeps its error. Off by default: a deployment without a
    # local model, or one that must never answer from it, keeps the connection's error.
    local_model_fallback: bool = (
        False
    )

    # ============================================================
    # MODEL SERVING CACHE / PHYSICAL-BASE REUSE
    #
    # Logical model identities remain unchanged. These settings only
    # control deployment/runtime materialization.
    # ============================================================

    model_shared_base_enabled: bool = (
        False
    )

    model_artifact_cache_enabled: bool = (
        False
    )

    model_artifact_cache_root: Path = (
        PROJECT_ROOT
        .parent
        / "model-cache"
    )

    model_artifact_cache_materialize_quantized: bool = (
        True
    )

    model_artifact_cache_prefetch: bool = (
        False
    )

    # Release unused CUDA allocator blocks after inference while
    # retaining all live model tensors.
    #
    # Useful on constrained accelerators where physical model reuse
    # intentionally keeps the base model resident between requests.
    model_trim_accelerator_cache_after_generation: bool = (
        False
    )

    # Keep the Hub permanently resident when deployment capacity
    # permits it.
    #
    # Constrained deployments may disable this and use the same
    # generic LRU residency mechanism for the Hub as for specialists.
    #
    # This is a deployment/resource policy only. It does not affect
    # routing, semantics, authorization, or model identity.
    model_pin_hub: bool = (
        True
    )

    # The configured HUB_MODEL_KEY is always pinned by ModelManager.
    # This list is for additional deployment-specific pinned models.
    model_pinned_keys: list[str] = Field(
        default_factory=list
    )

    # ============================================================
    # GENERATION POLICY
    #
    # Generation budgets are deployment/runtime configuration.
    #
    # Orchestration consumes these values instead of owning
    # model-size or machine-specific token assumptions.
    # ============================================================

    hub_router_max_new_tokens: int = Field(
        default=512,
        ge=1,
    )

    specialist_max_new_tokens: int = Field(
        default=256,
        ge=1,
    )

    primary_response_max_new_tokens: int = Field(
        default=384,
        ge=1,
    )

    # Within the SYNTHESIS stage ceiling (1024); the prompt asks for a quarter
    # of this in words so formatted answers finish instead of being cut off.
    primary_synthesis_max_new_tokens: int = Field(
        default=768,
        ge=1,
    )

    # Independent read steps of one request that may run at the same time
    # (1 or 2). Mutations, conditional and dependent steps always run alone,
    # in order. Local models still take turns on the GPU, so this helps
    # mostly with outbound models and slow providers.
    max_parallel_specialists: int = Field(
        default=1,
        ge=1,
        le=2,
    )

    # ============================================================
    # DIRECTORY PROVIDER
    # ============================================================

    directory_backend: str = (
        "unconfigured"
    )

    # ============================================================
    # CORPORATE ACCOUNT CREATION
    # ============================================================

    account_email_domain: (
        str | None
    ) = None

    ad_account_container_dn: (
        str | None
    ) = None

    account_temporary_password_length: int = Field(
        default=24,
        ge=16,
        le=128,
    )

    # ============================================================
    # TICKETING PROVIDER
    # ============================================================

    ticketing_backend: str = (
        "unconfigured"
    )

    # ============================================================
    # ASSET / DEVICE PROVIDER
    # ============================================================

    asset_backend: str = (
        "unconfigured"
    )
    asset_sqlite_path: Path | None = None

    # ============================================================
    # KNOWLEDGE / RUNBOOK PROVIDER
    # ============================================================

    knowledge_snapshot_path: str | None = None
    knowledge_snapshot_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    knowledge_backend: str = (
        "unconfigured"
    )

    # ============================================================
    # JIRA
    # ============================================================

    jira_base_url: (
        str | None
    ) = None

    jira_email: (
        str | None
    ) = None

    jira_api_token: (
        str | None
    ) = None

    jira_http_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
    )

    # ============================================================
    # ATLASSIAN ADMIN FOUNDATION
    # ============================================================

    atlassian_admin_api_key: (
        str | None
    ) = None

    atlassian_org_id: (
        str | None
    ) = None

    atlassian_jira_resource_ari: (
        str | None
    ) = None

    atlassian_admin_http_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
    )

    # ============================================================
    # LDAP / ACTIVE DIRECTORY
    # ============================================================

    ad_host: (
        str | None
    ) = None

    ad_port: (
        int | None
    ) = Field(
        default=None,
        ge=1,
        le=65535,
    )

    ad_use_ssl: bool = (
        True
    )

    # LDAPS certificate checks: the certificate is always verified, against this
    # CA file when the directory uses a private CA (else the deployment bundle or
    # the system trust store). AD_TLS_SERVER_NAME is the name the certificate must
    # carry when AD_HOST is an address or a different name.
    ad_tls_ca_file: (
        Path | None
    ) = None

    ad_tls_server_name: (
        str | None
    ) = None

    ad_base_dn: (
        str | None
    ) = None

    # ------------------------------------------------------------
    # READ-ONLY BIND
    # ------------------------------------------------------------

    ad_bind_user: (
        str | None
    ) = None

    ad_bind_dn: (
        str | None
    ) = None

    ad_bind_password: (
        str | None
    ) = None

    # ------------------------------------------------------------
    # WRITE / MUTATION BIND
    # ------------------------------------------------------------

    ad_write_bind_user: (
        str | None
    ) = None

    ad_write_bind_dn: (
        str | None
    ) = None

    ad_write_bind_password: (
        str | None
    ) = None

    # ------------------------------------------------------------
    # LOGICAL RESOURCE -> AD GROUP MAPPING
    # ------------------------------------------------------------

    ad_access_groups: dict[
        str,
        str,
    ] = Field(
        default_factory=dict
    )

    # ------------------------------------------------------------
    # LOCAL / INTEGRATION TEST IDENTITY
    # ------------------------------------------------------------

    ad_test_user: (
        str | None
    ) = None

    # ============================================================
    # VALIDATION
    # ============================================================

    @field_validator(
        "account_email_domain"
    )
    @classmethod
    def validate_account_email_domain(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = (
            value
            .strip()
            .lower()
            .strip(".")
        )

        # Optional configuration may appear in .env as:
        #
        #   ACCOUNT_EMAIL_DOMAIN=
        #
        # Treat that the same as omission. LDAP-backed account creation
        # may derive the domain from trusted directory configuration.
        if not normalized:
            return None

        if "." not in normalized:
            raise ValueError(
                "ACCOUNT_EMAIL_DOMAIN must be a DNS-style domain."
            )
        if not all(
            part
            and part.replace("-", "").isalnum()
            for part in normalized.split(".")
        ):
            raise ValueError(
                "ACCOUNT_EMAIL_DOMAIN contains invalid labels."
            )
        return normalized

    @field_validator(
        "ad_account_container_dn"
    )
    @classmethod
    def validate_account_container_dn(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @field_validator(
        "directory_backend"
    )
    @classmethod
    def validate_directory_backend(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "ldap",
            "mock",
            "unconfigured",
        }

        if normalized not in supported:
            raise ValueError(
                "DIRECTORY_BACKEND must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "ticketing_backend"
    )
    @classmethod
    def validate_ticketing_backend(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "jira",
            "mock",
            "unconfigured",
        }

        if normalized not in supported:
            raise ValueError(
                "TICKETING_BACKEND must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "asset_backend"
    )
    @classmethod
    def validate_asset_backend(
        cls,
        value: str,
    ) -> str:

        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "mock",
            "sqlite",
            "unconfigured",
        }

        if normalized not in supported:

            raise ValueError(
                "ASSET_BACKEND must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator("asset_sqlite_path", mode="before")
    @classmethod
    def validate_asset_sqlite_path(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if str(value).strip() == ":memory:":
            raise ValueError("ASSET_SQLITE_PATH must identify a persistent database file.")
        return resolve_portable_path(value, base=PROJECT_ROOT)

    @field_validator("ad_tls_ca_file", mode="before")
    @classmethod
    def validate_ad_tls_ca_file(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return resolve_portable_path(value, base=PROJECT_ROOT)

    @field_validator("ad_tls_server_name", mode="before")
    @classmethod
    def validate_ad_tls_server_name(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        name = str(value).strip()
        if not CERTIFICATE_NAME.fullmatch(name):
            # A wildcard would accept any certificate the trust store vouches for.
            raise ValueError("AD_TLS_SERVER_NAME must be the exact DNS name on the directory's certificate.")
        return name

    @field_validator("proxmox_server_name", mode="before")
    @classmethod
    def validate_proxmox_server_name(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        name = str(value).strip()
        if not CERTIFICATE_NAME.fullmatch(name):
            # A wildcard would accept any certificate the trust store vouches for.
            raise ValueError("PROXMOX_SERVER_NAME must be the exact DNS name on the Proxmox certificate.")
        return name

    @model_validator(mode="after")
    def validate_asset_storage(self):
        if self.asset_backend == "sqlite" and self.asset_sqlite_path is None:
            raise ValueError("ASSET_SQLITE_PATH is required when ASSET_BACKEND=sqlite.")
        return self

    @field_validator(
        "knowledge_backend"
    )
    @classmethod
    def validate_knowledge_backend(
        cls,
        value: str,
    ) -> str:

        normalized = (
            value
            .strip()
            .lower()
        )

        supported = {
            "mock",
            "local",
            "unconfigured",
        }

        if normalized not in supported:

            raise ValueError(
                "KNOWLEDGE_BACKEND must be one of: "
                + ", ".join(
                    sorted(
                        supported
                    )
                )
            )

        return normalized

    @field_validator(
        "hub_model_key"
    )
    @classmethod
    def validate_hub_model_key(
        cls,
        value: str,
    ) -> str:
        normalized = (
            value
            .strip()
        )

        if not normalized:
            raise ValueError(
                "HUB_MODEL_KEY must not be empty."
            )

        return normalized

    @field_validator(
        "model_profiles"
    )
    @classmethod
    def validate_model_profiles(
        cls,
        value: dict[
            str,
            ModelProfileSettings,
        ],
    ) -> dict[
        str,
        ModelProfileSettings,
    ]:
        normalized: dict[
            str,
            ModelProfileSettings,
        ] = {}

        for (
            model_key,
            profile,
        ) in value.items():
            if not isinstance(
                model_key,
                str,
            ):
                raise ValueError(
                    "MODEL_PROFILES keys "
                    "must be strings."
                )

            key = (
                model_key
                .strip()
            )

            if not key:
                raise ValueError(
                    "MODEL_PROFILES contains "
                    "an empty model key."
                )

            if key in normalized:
                raise ValueError(
                    "MODEL_PROFILES contains "
                    f"duplicate model key '{key}'."
                )

            normalized[
                key
            ] = profile

        return normalized

    @field_validator(
        "model_pinned_keys"
    )
    @classmethod
    def validate_model_pinned_keys(
        cls,
        value: list[str],
    ) -> list[str]:
        normalized: list[str] = []

        for model_key in value:
            if not isinstance(
                model_key,
                str,
            ):
                raise ValueError(
                    "MODEL_PINNED_KEYS values must be strings."
                )

            key = (
                model_key
                .strip()
            )

            if not key:
                raise ValueError(
                    "MODEL_PINNED_KEYS contains an empty key."
                )

            if key not in normalized:
                normalized.append(
                    key
                )

        return normalized

    @field_validator(
        "phoenix_base_url"
    )
    @classmethod
    def validate_phoenix_base_url(
        cls,
        value: (
            str | None
        ),
    ) -> (
        str | None
    ):
        if value is None:
            return None

        normalized = (
            value
            .strip()
            .rstrip("/")
        )

        if not normalized:
            return None

        parsed = (
            urlsplit(
                normalized
            )
        )

        if (
            parsed.scheme
            not in {
                "http",
                "https",
            }
        ):
            raise ValueError(
                "PHOENIX_BASE_URL must use "
                "http or https."
            )

        if not parsed.hostname:
            raise ValueError(
                "PHOENIX_BASE_URL must contain "
                "a hostname."
            )

        if (
            parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError(
                "PHOENIX_BASE_URL must not contain "
                "userinfo."
            )

        if parsed.query:
            raise ValueError(
                "PHOENIX_BASE_URL must not contain "
                "a query string."
            )

        if parsed.fragment:
            raise ValueError(
                "PHOENIX_BASE_URL must not contain "
                "a fragment."
            )

        if parsed.path not in {
            "",
            "/",
        }:
            raise ValueError(
                "PHOENIX_BASE_URL must be an origin "
                "without a path."
            )

        try:
            parsed.port

        except ValueError as exc:
            raise ValueError(
                "PHOENIX_BASE_URL contains "
                "an invalid port."
            ) from exc

        return normalized

    @field_validator(
        "jira_base_url"
    )
    @classmethod
    def validate_jira_base_url(
        cls,
        value: (
            str | None
        ),
    ) -> (
        str | None
    ):
        if value is None:
            return None

        normalized = (
            value
            .strip()
            .rstrip("/")
        )

        if not normalized:
            return None

        parsed = (
            urlsplit(
                normalized
            )
        )

        if (
            parsed.scheme
            not in {
                "http",
                "https",
            }
        ):
            raise ValueError(
                "JIRA_BASE_URL must use "
                "http or https."
            )

        if not parsed.hostname:
            raise ValueError(
                "JIRA_BASE_URL must contain "
                "a hostname."
            )

        if (
            parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError(
                "JIRA_BASE_URL must not contain "
                "credentials."
            )

        if parsed.query:
            raise ValueError(
                "JIRA_BASE_URL must not contain "
                "a query string."
            )

        if parsed.fragment:
            raise ValueError(
                "JIRA_BASE_URL must not contain "
                "a fragment."
            )

        if parsed.path not in {
            "",
            "/",
        }:
            raise ValueError(
                "JIRA_BASE_URL must be an origin "
                "without a path."
            )

        try:
            parsed.port

        except ValueError as exc:
            raise ValueError(
                "JIRA_BASE_URL contains "
                "an invalid port."
            ) from exc

        return normalized

    # ============================================================
    # PHOENIX HELPERS
    # ============================================================

    def require_phoenix_base_url(
        self,
    ) -> str:
        value = (
            self.phoenix_base_url
        )

        if not value:
            raise RuntimeError(
                "PHOENIX_BASE_URL "
                "is not configured."
            )

        return value

    def require_internal_job_token(
        self,
    ) -> str:
        value = (
            self.itsm_internal_job_token
        )

        if (
            value is None
            or not value.strip()
        ):
            raise RuntimeError(
                "ITSM_INTERNAL_JOB_TOKEN "
                "is not configured."
            )

        return (
            value.strip()
        )

    # ============================================================
    # TICKETING HELPERS
    # ============================================================

    def require_jira_base_url(
        self,
    ) -> str:
        value = (
            self.jira_base_url
        )

        if not value:
            raise RuntimeError(
                "JIRA_BASE_URL "
                "is not configured."
            )

        return value

    def require_jira_email(
        self,
    ) -> str:
        value = (
            self.jira_email
        )

        if (
            value is None
            or not value.strip()
        ):
            raise RuntimeError(
                "JIRA_EMAIL "
                "is not configured."
            )

        return (
            value.strip()
        )

    def require_jira_api_token(
        self,
    ) -> str:
        value = (
            self.jira_api_token
        )

        if (
            value is None
            or not value.strip()
        ):
            raise RuntimeError(
                "JIRA_API_TOKEN "
                "is not configured."
            )

        return (
            value.strip()
        )

    # ============================================================
    # MODEL PROFILE HELPERS
    # ============================================================

    def model_profile(
        self,
        model_key: str,
    ) -> (
        ModelProfileSettings
        | None
    ):
        return (
            self.model_profiles
            .get(
                model_key
            )
        )

    def require_model_profile(
        self,
        model_key: str,
    ) -> ModelProfileSettings:
        profile = (
            self.model_profile(
                model_key
            )
        )

        if profile is None:
            raise RuntimeError(
                "Model profile "
                f"'{model_key}' "
                "is not configured in "
                "MODEL_PROFILES."
            )

        if not profile.enabled:
            raise RuntimeError(
                "Model profile "
                f"'{model_key}' "
                "is disabled."
            )

        model_path = (
            profile.model_path
        )

        resolved_model_path = None

        if model_path is not None:
            resolved_model_path = (
                self.require_path(
                    model_path,
                    (
                        "MODEL_PROFILES"
                        f"[{model_key}]"
                        ".model_path"
                    ),
                )
            )
        elif profile.model_store_name is not None:
            resolved_model_path = self.model_store_cache_path(profile.model_store_name)

        adapter_path = (
            profile.adapter_path
        )

        resolved_adapter_path = None

        if adapter_path is not None:
            resolved_adapter_path = (
                self.require_path(
                    adapter_path,
                    (
                        "MODEL_PROFILES"
                        f"[{model_key}]"
                        ".adapter_path"
                    ),
                )
            )
        elif profile.adapter_store_name is not None:
            resolved_adapter_path = self.model_store_cache_path(profile.adapter_store_name)

        offload_folder = (
            profile.offload_folder
        )

        resolved_offload_folder = None

        if offload_folder is not None:
            resolved_offload_folder = (
                self.resolve_project_path(
                    offload_folder
                )
            )

        return (
            profile.model_copy(
                update={
                    "model_path":
                        resolved_model_path,

                    "adapter_path":
                        resolved_adapter_path,

                    "offload_folder":
                        resolved_offload_folder,
                }
            )
        )

    # ============================================================
    # DIRECTORY HELPERS
    # ============================================================

    @property
    def ad_read_bind_identity(
        self,
    ) -> (
        str | None
    ):
        return (
            self.ad_bind_user
            or self.ad_bind_dn
        )

    @property
    def ad_write_bind_identity(
        self,
    ) -> (
        str | None
    ):
        return (
            self.ad_write_bind_user
            or self.ad_write_bind_dn
        )

    @property
    def resolved_ad_port(
        self,
    ) -> int:
        if self.ad_port is not None:
            return (
                self.ad_port
            )

        if self.ad_use_ssl:
            return 636

        return 389

    # ============================================================
    # PATH HELPERS
    # ============================================================

    def resolve_runtime_path(
        self,
        value: Path,
    ) -> Path:
        return (
            resolve_portable_path(
                value,
                base=PROJECT_ROOT,
            )
        )

    def resolve_project_path(
        self,
        value: Path,
    ) -> Path:
        return (
            resolve_portable_path(
                value,
                base=PROJECT_ROOT,
            )
        )

    def model_store_cache_path(self, artifact_name: str) -> Path:
        return resolve_portable_path(
            self.model_store_cache_root / artifact_name,
            base=PROJECT_ROOT,
        )

    def require_path(
        self,
        value: (
            Path | None
        ),
        setting_name: str,
    ) -> Path:
        if value is None:
            raise RuntimeError(
                f"{setting_name} "
                "is not configured."
            )

        path = (
            resolve_portable_path(
                value,
                base=PROJECT_ROOT,
            )
        )

        if not path.exists():
            raise RuntimeError(
                f"{setting_name} "
                "does not exist: "
                f"{path}"
            )

        return path


# Provider-endpoint policy is read from os.environ by the extension transport
# (it is re-read per request so an operator change applies without a code
# path through Settings). Export these from .env at startup so a value in
# .env behaves the same as one set in the service environment.
PROCESS_ENV_FROM_DOTENV = (
    "EXTENSION_ALLOWED_ORIGINS",
    "EXTENSION_INSECURE_HTTP_ORIGINS",
)


def export_process_env_from_dotenv(
    path: Path = PROJECT_ROOT / ".env",
) -> list[str]:
    """Backward-compatible startup entry point for the machine's policy."""
    return export_process_policy(path)


def export_process_policy(path: Path = PROJECT_ROOT / ".env") -> list[str]:
    """Apply Lua-declared policy first, then legacy policy only where undeclared.

    For undeclared policy fields, a value already present in the process
    environment wins. Returns exported names, never their values.
    """
    import os

    from dotenv import dotenv_values

    from services.lua_adapters.profile import process_policy
    declared = process_policy()
    remaining = set(PROCESS_ENV_FROM_DOTENV) - set(declared)
    values = dotenv_values(path) if remaining and path.is_file() else {}
    exported = []
    for name in PROCESS_ENV_FROM_DOTENV:
        if name in declared:
            os.environ[name] = declared[name]
            exported.append(name)
            continue
        value = values.get(name)
        if value and name not in os.environ:
            os.environ[name] = value
            exported.append(name)
    return exported


@lru_cache(maxsize=4)
def _settings_for_profile(identity: str | None) -> Settings:
    """
    Return the process-cached validated Settings instance.
    """

    export_process_env_from_dotenv()
    return Settings()


def get_settings() -> Settings:
    from services.lua_adapters.profile import configuration_identity
    return _settings_for_profile(configuration_identity())


get_settings.cache_clear = _settings_for_profile.cache_clear
get_settings.cache_info = _settings_for_profile.cache_info
