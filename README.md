# Agentic AI Runtime

Python/FastAPI service for the Agentic Developer Hub and ITSM platform. It turns chat requests into specialist proposals, validates them against server-side policy, and executes supported tools after any required approval.

This is an evolving local-first **MVP candidate**. Model output is a proposal, never authorization. SRS 1.8 remains the authoritative MVP trust and execution baseline until the release gate is signed off.

## Features

- Hub and specialist routing for directory accounts, access, tickets, Jira and Jira Service Management, Atlassian administration, developer workspaces, knowledge, assets, networking, platform operations and Proxmox.
- Compact routing for selected model connections: local catalog search narrows the prompt, while the full registry still validates every proposed tool action.
- Typed tools for LDAP/Jira integrations, workspace inspection, builds/tests, and governed Git changes. Provider availability depends on configuration.
- Durable approvals that retain the exact proposed action, plus a completion outbox for reliable delivery to Phoenix.
- Authenticated WebSocket progress from the AI runtime to Phoenix, alongside durable job and approval state that can be restored after reconnecting.
- Content-free, job-bound inference observations for the Operations view: measured stage duration, scheduler wait and available token counts, with missing measurements kept explicit.
- A bounded account → Jira ticket → completion mail workflow on durable jobs, with verified account data, separate approvals, and saved continuation recovery.
- Temporary passwords are never mailed to a new account's (not yet existing) mailbox: the requester reveals them once in Janus and hands them over ([how](docs/account-ticket-workflow.md#handing-over-the-temporary-password)).
- Optional user-reviewed workflow contracts check complete operation lists, dependencies and exact target pins before dispatch for both local and outbound reasoning. Normal chat remains available; free-text submissions do not receive this completeness check.
- Local Transformers models, quantization profiles, LoRA adapters, and serialized GPU scheduling.
- Per-account model connections: compatible chat-completion APIs, including Groq; installed local profiles; and Pi/OpenCode inference adapters.
- File-based Lua adapters for model, connection, source and tool protocols. The catalog reports the resolved source digest; the host retains credentials, network access and execution policy.
- Shared provider usage queues, editable quota settings, and verified reasoning controls for supported connections.
- Validated uploads of local safetensors model folders, private reference datasets (including bounded selectable-text PDF/DOCX extraction), and reviewed JSONL training data.
- Local full-text retrieval for reference datasets, with source and trust metadata kept separate from execution authority.
- A bounded crawler that turns an allowed site into reference text with per-page provenance; it honours robots.txt and stays on the starting site, and each fetch crosses the Lua-gated HTTP client.
- Owner skills: Markdown guidance (SKILL.md format) that shapes the answers Janus writes, including built-in skills seeded once per owner.
- Proxmox VE reads (cluster, nodes, virtual machines and containers, storage, recent tasks) and approval-gated guest power actions (start, shut down, reboot, force stop) with task and read-back receipts ([Proxmox](docs/proxmox.md)), and governed lab mailboxes on a local SMTP/IMAP server.
- Nightly, verified backups of Janus state with a documented restore ([backups](docs/backups.md)).
- Training/evaluation infrastructure for curated datasets, candidate adapters, behavioral checks, and promotion gates.
- Advisory infrastructure drift: a saved desired topology is compared with what the read-only operations adapters observe (allow-listed containers, configured health endpoints, the configured OpenWrt router). The report is labelled simulated and never changes a device. KiCad netlists are inspected as text for connectivity findings, with no EDA tool or hardware attached.

## How the repositories fit together

![How one request travels through Janus: browser, Phoenix, the Lua gateway, hub routing, a specialist, the trusted guard, your approval, the MCP tool, the verified result and the answer](docs/assets/request-flow.svg)

```text
agenticFrontend (Nim/Karax browser)
    -> agenticBackend / itsm_backend (Phoenix API + SurrealDB)
        -> agenticaiPersonal / itsm-agent (this service)
            -> policy, approvals, tools and configured providers
```

Phoenix owns authentication, chats, and durable user-facing jobs. This service owns inference and guarded execution. The browser communicates with Phoenix only. Internal service calls use a shared token. `scripts/render_request_flow.py` regenerates the animation; a test keeps the committed file equal to its output.

## Roadmap

```mermaid
flowchart TB
  classDef done fill:#f2f2f2,stroke:#0b0b0b,stroke-width:2px,color:#0b0b0b
  classDef open fill:#0b0b0b,stroke:#f2f2f2,stroke-width:3px,stroke-dasharray:6 4,color:#f2f2f2

  subgraph S1["1 · Correctness and latency"]
    direction TB
    A1["Busy chats<br>kept safe"]:::done
    A2["Resource-aware<br>admission"]:::done
    A3["Job cancel"]:::done
    A4["Compact<br>local routing"]:::open
  end
  subgraph S2["2 · Every feature works"]
    direction TB
    B1["Live mutation<br>sweeps"]:::done
    B2["Learning evaluation<br>and promotion"]:::open
  end
  subgraph S3["3 · Knowledge"]
    direction TB
    C1["Automatic crawl<br>with citations"]:::done
  end
  subgraph S4["4 · Extensions and stores"]
    direction TB
    D1["Extension schemas<br>and records"]:::done
    D2["Model, Skill, Tool<br>and Plugin stores"]:::done
    D3["Built-in skills"]:::done
    D4["Owner switch<br>for MCP tools"]:::done
    D5["Owner switch<br>for Lua plugins"]:::open
    D1 ~~~ D4
    D2 ~~~ D5
  end
  subgraph S5["5 · Operations and release"]
    direction TB
    E1["Always-on stack<br>and backups"]:::done
    E2["Directory lab<br>over LDAPS"]:::done
    E3["Password hand-over<br>in Janus"]:::done
    E4["Proxmox read tools<br>and dashboard"]:::done
    E5["Proxmox host<br>on the tailnet"]:::open
    E6["Full tool matrix,<br>both profiles"]:::open
    E1 ~~~ E4
    E2 ~~~ E5
    E3 ~~~ E6
  end
  subgraph Key["Key"]
    direction TB
    K1["Built and verified"]:::done
    K2["Open"]:::open
  end
  S1 ==> S2 ==> S3 ==> S4 ==> S5
  S5 ~~~ Key
```

Light boxes are built and verified; dark dashed boxes are open. "Busy chats kept safe" covers refusing to delete a chat with an unfinished request and holding a chat's next turn while an approval is open. The trust model and the next architecture work packages are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Stack

Python, FastAPI, Pydantic, PyTorch/Transformers, MCP, HTTPX, and SQLite for local approval, completion, and extension storage. LDAP and Jira are optional provider integrations; the networking adapter exposes read-only OpenWrt capabilities.

## Local setup

Use a Python environment with a PyTorch build compatible with your hardware. Local model memory requirements depend on the configured checkpoint and quantization. Model weights and provider credentials are not bundled.

```bash
python -m venv .venv
# Activate .venv using your shell's activation command.
python -m pip install -r requirements-dev.txt
```

An installation that uses model connections only can install `requirements-hosted.txt` instead: the same service without PyTorch and its companions. Dependencies are not fully locked, so a fresh environment may need version alignment.

Create a private `.env` in this repository, using [config/settings.py](config/settings.py) as the configuration reference. There is currently no tracked environment template here. Configure at least:

| Setting | Purpose |
| --- | --- |
| `PHOENIX_BASE_URL` | Backend origin, commonly `http://127.0.0.1:4000` |
| `ITSM_INTERNAL_JOB_TOKEN` | Same private token as Phoenix |
| `JOB_METRICS_ENABLED` | Optional content-free Operations observations; default `true` |
| `MODEL_PROFILES` | JSON profiles with actual model paths and runtime settings; `{}`, the default, means this installation has no model of its own |
| `HUB_MODEL_KEY` | Hub profile; default `hub-main` |
| `DIRECTORY_BACKEND` | Explicitly choose `ldap` for directory operations |
| `TICKETING_BACKEND` | Explicitly choose `jira` for tickets |
| `ASSET_BACKEND` | Explicitly choose `sqlite` with a persistent `ASSET_SQLITE_PATH` |
| `KNOWLEDGE_BACKEND` | Explicitly choose `local` with a reviewed snapshot path and SHA256 |

Provider defaults are `unconfigured`: the service starts, and the tools of a provider nobody chose answer that it is not set up, naming the missing setting. A missing setting never activates seeded demo results. `mock` remains an explicit demo/test choice; it does not verify real ITSM actions. A configured real provider never falls back to a mock on failure.

Module imports and callable-signature registration do not start the MCP server or read the deployment dotenv file. Deployment policy loads explicitly during FastAPI/MCP startup (or a requested cached-settings initialization). Signature registration uses isolated in-memory dependencies and does not execute tools or establish provider readiness. Proposal validation separately uses the deployment's configured logical repository aliases; unit tests declare those aliases explicitly.

Without any profile, every model step runs on the user's own connection, and a step that connection may not receive (networking data, unless its settings allow it) says what to change. Once a profile is configured, the profiles must cover the enabled [agent definitions](subagents/agents), including the networking model, whatever connection a user selects. Configure repository/workspace mappings before using developer tools.

```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Inspect `http://127.0.0.1:8000/ready` after startup. Run one AI process per extension/model storage root. Start Phoenix separately with matching service settings.

Optional training dependencies:

```bash
python -m pip install -r requirements-training.txt
```

## Models, harnesses, and datasets

The frontend lets signed-in users save, probe, and select their own model connections. Without a selected connection, configured local models are used. API credentials are encrypted in the owner-scoped extension store; hosted services still require suitable account access, credentials, and quota.

Pi and OpenCode provide inference only: their native tool execution is disabled. Application policy, approvals, and ToolGateway continue to govern tools. The networking specialist keeps its existing model and receives no additional private dataset context.

The MVP focuses on completing supported ITSM actions through this guarded tool path. Explicit inference stages apply separate routing/reasoning budgets to external adapters; the full tool catalog goes to a selected connection only when its request limit admits it. See [compact routing and verification](docs/compact-routing.md) for current evidence and remaining acceptance work.

Reference uploads accept text/Markdown; training uploads accept reviewed JSONL. Importing training data does not start training or promote a model. Private model/dataset jobs are excluded from automatic shared training capture. See [user extensions](docs/user-extensions.md) for formats, upload limits, allowed origins, storage, and API commands.

## Tests

```bash
python -m pytest -q tests/unit
```

Real-model, GPU, provider, and container integration checks require their own configured environments. A successful connection probe confirms that request only; it is not a tool-use or model-quality evaluation.

The [tool acceptance matrix](docs/tool-acceptance-matrix.md) inventories every registered tool; `python scripts/tool_acceptance_matrix.py --require-full-coverage` prints the current counts. Proposal coverage, approval, provider execution, and durable app-flow evidence are separate checks. Fixtures alone never count as model or tool success.

## Current boundaries

- This is an MVP candidate with model-dependent routing and argument accuracy; configured integrations are not proof of live connectivity, and release status depends on the cross-repository acceptance gate.
- Live account → Jira → mailer acceptance and complete execution coverage across local models and outbound adapters remain incomplete. WebSocket progress and passing proposal contracts do not establish successful provider actions or email delivery.
- Dataset retrieval uses local full-text search, not embeddings or an external vector database.
- PDF/DOCX ingestion extracts selectable text only in an isolated, resource-limited worker; scanned-image OCR, macros, images and attachments are not processed, and source binaries are not retained.
- The n8n/workflow surface validates manifests only. It neither runs workflows nor registers webhooks.
- The Plugin Store (a section of the Store page) lists the runtime Lua plugin inventory. Phoenix keeps owner-scoped extension records with registration, review, activation, revocation, an on/off switch and an audit trail, but stores no plugin source yet and Lua dispatch does not read those records, so a record does not change which plugins run. The MCP Tool Store lets each owner turn individual tools off (the gateway then refuses them with `tool_disabled_by_owner`); it reports registered capabilities, not provider health.
- Uploaded models reject custom executable code and pickle weights. Format admission does not guarantee inference quality or sufficient GPU memory.
- Ambiguous mutation outcomes require reconciliation; they are not automatically retried.
- Several AI processes sharing one extension/upload storage are not supported.

## More detail

- [Any model, any machine: how Janus stays independent](docs/architecture/provider-agnostic-architecture.md)
- Deployment: [one machine](docs/deployment/standalone-local.md), [services on Proxmox](docs/deployment/hybrid-proxmox.md), [external providers](docs/deployment/external-providers.md), [containers and Coolify](deploy/README.md)
- Operation: [memory of local models](docs/operations/model-resource-management.md), [privacy and secrets](docs/operations/privacy-and-secret-management.md)
- [User models, harnesses, datasets, and workflow validation](docs/user-extensions.md)
- [Extension stores, MCP catalog and Lua plugin lifecycle](docs/extension-stores.md)
- [Account → Jira ticket → mailer](docs/account-ticket-workflow.md)
- [Compact routing, inference stages, and ITSM verification](docs/compact-routing.md)
- [Cross-repository acceptance checks](docs/cross-repo-acceptance.md)
- [MVP release gate](docs/mvp-release-gate.md)
- [Architecture and trust model](ARCHITECTURE.md)
- [Security policy](SECURITY.md)
- [Capability learning architecture](docs/CAPABILITY_LEARNING_ARCHITECTURE.md)
- [Training methods](docs/training-methods.md)
