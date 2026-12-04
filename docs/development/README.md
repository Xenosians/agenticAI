# Developing Janus: the AI service

This guide is for people who continue Janus's AI service (`agenticaiPersonal/itsm-agent`). It explains how the
service is put together and walks through the changes you will make most often, with code taken from the
repository. The other two repositories have their own guides:

- Backend (Phoenix): `agenticBackend/itsm_backend/docs/development/README.md`
- Frontend (Nim/Karax): `agenticFrontend/docs/development/README.md`

The workspace-level map of all three is `docs/developer-guide.md` in the parent workspace, when you have it.

Placeholders used below: `<node>` is a Proxmox node name, `<owner-id>` an account id, `<host>` a machine name.
Never put real hosts, accounts, addresses or credentials into code, tests or documentation.

## Contents

1. [Set up and run](#1-set-up-and-run)
2. [How a request travels](#2-how-a-request-travels)
3. [The rules that keep Janus safe](#3-the-rules-that-keep-janus-safe)
4. [Walkthrough: add a read tool](#4-walkthrough-add-a-read-tool)
5. [Walkthrough: add a change (a tool that needs approval)](#5-walkthrough-add-a-change-a-tool-that-needs-approval)
6. [Walkthrough: add or extend a specialist](#6-walkthrough-add-or-extend-a-specialist)
7. [Walkthrough: background automation](#7-walkthrough-background-automation)
8. [Testing](#8-testing)
9. [Debugging a request](#9-debugging-a-request)
10. [Style and conventions](#10-style-and-conventions)

## 1. Set up and run

Requirements: Python 3.12, a CUDA GPU with at least 6 GB for the local models (optional: an outbound model works
without one), and Lua 5.4 for the adapter runtime.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Fast tests: no services, no GPU, no network.
python -m pytest -q tests/unit/tools/test_proxmox_tools.py
python -m pytest -q tests/unit          # the full unit gate (about 15 minutes)

# Run the API (the backend calls it; browsers never do).
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Configuration comes from the environment (`config/settings.py`, read with pydantic-settings) and from the
machine's **Lua profile**, which names every link the service may use: directory, Jira, routers, Proxmox, models,
crawl sources. Credentials live in a private JSON secret file referenced by name, never in code or the profile.
See `docs/lua-machine-profiles.md` and `docs/lua-adapters.md`.

Useful settings while developing:

| Setting | Meaning |
| --- | --- |
| `MODEL_PROFILES` | JSON map of model keys to backend, path, quantization, `router_prompt_profile` |
| `HUB_MODEL_KEY` | The model that routes and answers (default `hub-main`) |
| `router_prompt_profile` (in a profile) | `standard` (full catalog) or `compact` (candidate packets; needed for small local models) |
| `CONTINUAL_LEARNING_ENABLED` and the other `CONTINUAL_*` | Background learning; off unless set |

## 2. How a request travels

```text
Phoenix  --POST /v1/jobs/execute (internal token)-->  api/app.py: execute_job
  Hub router (subagents/core/orchestration/router.py)
     reads the user's words, picks a specialist and ONE capability, writes a semantic intent
     -> SemanticGuard + trusted intent contract (intent_contract.py) check it
  Specialist worker (subagents/core/orchestration/worker.py)
     its model proposes [{"name": <tool>, "arguments": {...}}]   (parser.py)
  ToolGateway (subagents/core/tooling/gateway.py)
     unknown tool / unknown arguments / grounding / policy / approval
  read  -> runs now through the Lua "tool" boundary and the MCP server (tools/<area>/mcp.py)
  change -> the exact action is saved; the job waits for the owner's approval
  PrimaryAssistant.synthesize (primary_assistant.py) writes the answer from the trusted readings
```

Two things surprise newcomers:

- **The model never runs anything.** It only proposes. Code decides whether the proposal is allowed, and the
  owner approves every change.
- **Readings beat prose.** A tool can declare `"synthesis_evidence": "answer"`; then its formatter's words are the
  answer (or the evidence the model may only summarize). This prevents a small model from restating a peak as an
  average.

## 3. The rules that keep Janus safe

Every change you make must keep these true. Tests enforce most of them; reviewers enforce the rest.

1. **The model only proposes.** Policy code (`SemanticGuard`, `ToolGateway`, a tool's `policy_resolver`) decides.
2. **Every target comes from the user's words or a live lookup.** `grounded_arguments` must appear in the request
   (or be resolved from the provider's own inventory, `target_resolution.py`). A model never invents a VMID, a
   user name or a node.
3. **A change needs the owner's approval of the exact saved action.** An approval is bound to the arguments that
   will run; nothing is re-planned after approval.
4. **An unclear outcome is `outcome_unknown`, never a retry.** Read back the state instead of sending again.
5. **Secrets never leave their store.** No credential, address or key in code, logs, answers or tests.
6. **Format repair only where exactly one result is possible.** Closing a missing bracket is fine; guessing an
   argument value is not.
7. **Defaults come from the schema, in code.** An optional parameter's `default` is declared in the catalog and
   in the executable signature; the model may leave it out.

## 4. Walkthrough: add a read tool

A read tool answers a question and changes nothing. The example is the real `proxmox_node_maintenance`
("does node `<node>` need a reboot, is any service down?"). Adding one touches six places; the full-registry
contract test fails until all of them agree.

### 4.1 The provider call (`services/<area>/`)

Write the call to the real system in the service client. It returns plain data, never formatted text, and never
secrets.

```python
# services/proxmox.py
def node_maintenance(self, node: str) -> dict:
    """One node's maintenance state: version, kernels, services, certificates and update source.

    Each section is its own read; one Proxmox refuses is listed in `unreadable` and is None, never healthy.
    """
    ...
    return {"schema": "proxmox-node-maintenance.v1", "node": node, "version": version,
            "kernel": kernel, "services": services, "issues": issues, "unreadable": unreadable}
```

Rule of thumb: when a section cannot be read, say so in the data (`unreadable`). A missing reading must never look
like a healthy one.

### 4.2 The catalog entry (`tools/<area>/catalog.py`)

The catalog is what the model reads and what policy enforces. For reads, the area's `_read` helper fills the
policy fields:

```python
# tools/proxmox/catalog.py
def _read(description, resource_type, permission, grounded=(), parameters=None) -> dict:
    return {"description": description, "resource_type": resource_type, "operation_kind": "read",
            "effect": "read", "permission": permission, "risk": "read", "requires_approval": False,
            "grounded_arguments": list(grounded), "required_arguments": list(grounded),
            "parameters": parameters or {}, "condition_fields": ["ok", "status"], "result_formatter": format_read}

"proxmox_node_maintenance": {
    **_read(
        "Show the maintenance state of one exact Proxmox node: whether it needs a reboot (a newer installed "
        "kernel waits), which Proxmox services are down (not running), its Proxmox VE version and kernel, ...",
        "proxmox.node.maintenance", "proxmox.node.maintenance", ("node",),
        {"node": {"type": "str", "description": "Exact node name returned by proxmox_nodes."}}),
    "result_formatter": format_node_maintenance,
    "synthesis_evidence": "answer",
},
```

Write the description for the router: **the questions it answers come first**. The compact catalog cuts each
description at 200 characters, so the words that decide routing must be in the first sentence. Give the tool a
`resource_type` no other tool of the same specialist uses.

An optional parameter declares its default in both the catalog and the function signature:

```python
"timeframe": {"type": "str", "default": "day",
              "description": "Window: hour, day, week or month (day if the user names none)."}
```

### 4.3 The formatter

The formatter turns the provider's data into the words the user reads. Keep figures exact and name what could
not be read:

```python
def format_node_maintenance(result: dict) -> str:
    if not result.get("ok"):
        return "The Proxmox read did not succeed."
    data = result["data"]
    lines = [f"Node {data['node']} runs Proxmox VE {data['version']} on kernel {data['kernel']['running']}; ..."]
    ...
    return "\n".join(lines)
```

### 4.4 Effect and permission (`tools/semantic_catalog.py`)

```python
"proxmox_node_maintenance": {"resource_type": "proxmox.node.maintenance", "operation_kind": "read",
                             "effect": "read", "permission": "proxmox.node.maintenance"},
```

The registry refuses a tool that is missing here.

### 4.5 The executable function (`tools/<area>/mcp.py`)

The MCP server runs the call. The signature is authoritative for which arguments are required and which have
defaults; it must match the catalog.

```python
# tools/proxmox/mcp.py
@server.tool()
def proxmox_node_maintenance(node: str) -> ProxmoxReadResult:
    """Show one exact node's version, kernel, services, certificates and update source."""
    return proxmox(lambda current: current.node_maintenance(node))

@server.tool()
def proxmox_node_load(node: str, timeframe: str = "day") -> ProxmoxReadResult:
    """Show one exact node's average and peak load over the last hour, day, week or month."""
    return proxmox(lambda current: current.node_load(node, timeframe))
```

`proxmox(...)` wraps every read: a missing configuration becomes a "not set up" result, and a provider error a
bounded error result, never an exception that leaks details.

### 4.6 The provider family and the specialist

- `services/integration_readiness.py`: the tool belongs to its provider family (for Proxmox, through
  `PROXMOX_TOOLS`), so the Capabilities page shows whether it is set up.
- `subagents/agents/proxmox-specialist.md`: add the tool to the `tools:` list (see section 6).

### 4.7 Tests

```python
# tests/unit/tools/test_proxmox_tools.py
def test_node_maintenance_is_a_grounded_read_in_the_specialist():
    definition = Path("subagents/agents/proxmox-specialist.md").read_text(encoding="utf-8")
    tool = TOOLS["proxmox_node_maintenance"]
    assert (tool["effect"], tool["requires_approval"], tool["grounded_arguments"]) == ("read", False, ["node"])
    assert tool["synthesis_evidence"] == "answer"
    assert "  - proxmox_node_maintenance\n" in definition
    assert provider_for_capability("proxmox_node_maintenance") == "proxmox"


def test_node_maintenance_reads_in_words():
    formatter = TOOLS["proxmox_node_maintenance"]["result_formatter"]
    result = {"ok": True, "status": "success", "provider": "proxmox", "data": MAINTENANCE}
    assert formatter(result).splitlines()[1] == (
        "Needs attention: kernel 7.0.14-29-pve is installed but not running; a reboot starts it.")
```

Then run the contract tests that tie everything together:

```bash
python -m pytest -q tests/unit/tools/test_full_registry_contract.py tests/unit/tools/test_proxmox_tools.py
```

## 5. Walkthrough: add a change (a tool that needs approval)

A change does something to a real system, so it adds three things to a read: a **policy resolver** that reads the
target before approval, **trusted policy arguments** that freeze what was read, and an **approval formatter** that
tells the owner exactly what will happen. The example is the real guest power family (`proxmox_guest_start`, ...).

### 5.1 The catalog entry

```python
# tools/proxmox/catalog.py
POWER_TRUSTED_ARGUMENTS = ["expected_type", "expected_name"]

def _power(action: str, description: str) -> dict:
    return {
        "description": description,
        "resource_type": "proxmox.guest",
        "operation_kind": "action",
        "effect": "mutation",
        "permission": f"proxmox.guest.{action}",
        "risk": POWER_RISKS[action],
        "requires_approval": True,                 # always true for a change
        "policy_owns_preconditions": True,
        "policy_resolver": _power_policy(action),  # reads the guest before approval
        "trusted_policy_arguments": list(POWER_TRUSTED_ARGUMENTS),
        "grounded_arguments": ["node", "vmid"],    # must be in the user's words
        "required_arguments": ["node", "vmid"],
        "parameters": {
            "node": {"type": "str", "description": "Exact Proxmox node name of the guest, as the user named it."},
            "vmid": {"type": "int", "description": "Exact VMID of the guest, as the user named it."},
        },
        "condition_fields": ["ok", "status", "verification_ok"],
        "approval_formatter": _power_approval(action),
        "result_formatter": _power_result(action),
    }
```

### 5.2 The policy resolver

The resolver runs **before** the approval exists and only reads. It either refuses with a reason the owner can
act on, or returns the exact `execution_arguments` the approval will carry:

```python
def _power_policy(action: str):
    def evaluate(node: str, vmid: int) -> dict:
        """Read-only: freeze the exact guest (type and name) and refuse what cannot apply now."""
        ...
        target = service.power_target(node, vmid, action)
        data = target["data"]
        if not data["allowed"]:
            return refused("denied", data["reason"])        # e.g. "VM 990 is already running"
        return {
            "ok": True, "status": "ready", "risk": POWER_RISKS[action], "requires_approval": True,
            "execution_arguments": {"node": node, "vmid": vmid,
                                    "expected_type": data["type"], "expected_name": data["name"]},
            "error": None,
        }
    return evaluate
```

The provider later refuses to act if the guest no longer matches `expected_type` and `expected_name`, so an
approval can never be applied to a different guest that took the same VMID.

**Return only the named arguments plus your declared trusted ones.** A resolver that forwards every parameter hands
back `None` for each omitted optional and the gateway refuses it as an undeclared trusted argument. Test it the
way the gateway calls it:

```python
# tests/unit/tools/test_proxmox_change_tools.py
from subagents.core.tooling.gateway import resolve_policy_execution_arguments

def test_an_optional_the_user_did_name_is_bound_exactly(changes):
    tool = TOOLS["proxmox_snapshot_create"]
    arguments = {"node": "<node>", "vmid": 990, "snapshot": "before", "description": "pre-upgrade"}
    resolved, error = resolve_policy_execution_arguments(
        tool_name="proxmox_snapshot_create", tool=tool, original_arguments=dict(arguments),
        policy_result=tool["policy_resolver"](**arguments))
    assert error is None
    assert resolved == {**arguments, "expected_type": "lxc", "expected_name": "janus-lab"}
```

### 5.3 The provider call reports what it read back

A change returns `verification_ok` from a read-back of the real state, not "the request was accepted". If the
outcome cannot be confirmed, return `outcome_unknown`; Janus never retries a change blindly.

### 5.4 Checklist for a change

- [ ] `requires_approval: True`, `effect: "mutation"`, a `risk` level
- [ ] a read-only `policy_resolver`; refusals carry a reason in plain words
- [ ] `trusted_policy_arguments` freeze what the policy read; the provider checks them before acting
- [ ] `approval_formatter` names the exact action and target
- [ ] the result formatter reports the read-back, not the request
- [ ] tests: refusal paths, the frozen target, an unconfigured provider, and the gateway stopping at approval

## 6. Walkthrough: add or extend a specialist

A specialist is a Markdown file with YAML front matter in `subagents/agents/`. The router reads its description to
pick it; its worker model reads its instructions and tool list.

```markdown
---
name: proxmox-specialist
description: Reads Proxmox VE cluster, node, QEMU virtual machine, LXC container, storage and recent task state, ...
tools:
  - proxmox_cluster_status
  - proxmox_nodes
  - proxmox_node_maintenance
  - proxmox_guest_start
model: <model profile key>
---

Instructions for the worker: which arguments each tool takes, what never to add, how to ask for a missing value.
```

Things that break if you forget them:

- The description is YAML: a colon inside it breaks loading. Quote it or rephrase.
- Every listed tool must exist in the running process. The service re-reads agent files on every background tick
  but keeps the tool catalog it imported at start, so restart the service after adding a tool.
- Two tools of one specialist may not share a `resource_type`.
- Say in the instructions which arguments a change takes. A model that adds a trusted argument itself is denied as
  `unknown_arguments` before approval.

**Training data.** Each specialist has `learning/config/specialists/<name>.json` with `examples` (authored
request → tool call pairs) and `eval_cases` (held out). A new tool needs at least three examples and one held-out
case phrased the way people really ask:

```json
{"tool_name": "proxmox_node_maintenance",
 "user_request": "Does node <node> need a reboot after the last updates?",
 "arguments": {"node": "<node>"}, "tags": ["read", "maintenance"]}
```

```json
{"name": "maintenance-reboot-paraphrase",
 "user": "is <node> waiting on a reboot for a new kernel?",
 "allowed_tools": ["proxmox_node_maintenance"], "allowed_arguments": {"node": ["<node>"]},
 "expected_tool": "proxmox_node_maintenance", "expected_arguments": {"node": "<node>"}}
```

The background trainer uses these files; the live service parses them with the running code, so ship a new field
in the code before you use it in the data.

## 7. Walkthrough: background automation

Janus can act on its own between requests: learn, train specialists, crawl, run CI, scan a lab. All of it lives in
`learning/continual/automation/` and follows four rules:

1. **Off unless the deployment turns it on.** Each feature has its own setting (for example
   `CONTINUAL_SELF_LEARNING=1`). An enterprise deployment that sets nothing gets none of it.
2. **Idle only.** A background step never runs while a request is running or waiting for the GPU.
3. **Everything is recorded.** Each automatic action is one row in the automation ledger
   (`learning/continual/automation/ledger.py`) with its reason and, when it can be undone, the exact undo. The owner
   can pause all automation; a pause stops new work, while safety steps (canary rollbacks, stopping lab VMs) still
   run.
4. **Bounded by code, not by the model.** Limits live in trusted code (lab leases, the Lua change guard, budgets).

The controller (`service.py`, `ContinualAutomationService`) calls one scheduled step per feature on every tick.
A new feature follows the pattern of the idle self-learner:

```python
# learning/continual/automation/service.py
SELF_LEARNING_SECONDS = 1800.0

async def _scheduled_self_learning(self) -> dict | None:
    """One self-learning pass every SELF_LEARNING_SECONDS, only when no request runs."""
    now = time.monotonic()
    if self.self_learner is None or now < self._next_self_learning or self.runtime.active_jobs:
        return None
    self._next_self_learning = now + SELF_LEARNING_SECONDS
    try:
        result = await self.self_learner.learn_once()
    except Exception as exc:
        print(f"[CONTINUAL] self-learning failed error={type(exc).__name__}: {str(exc)[:200]}")
        return None
    self._latest_self_learning = {**result, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return result
```

and the feature itself checks the pause and records what it did:

```python
# services/knowledge/self_learning.py
async def learn_once(self) -> dict:
    if self.ledger.paused() is not None:
        return {"outcome": "paused"}
    ...
    self.ledger.record("self_learning_pass", subject=f"{gap.domain}: {gap.term}",
                       reason=f"{len(kept)} pages kept as reference, {trainable} licensed for training")
```

Test it with fakes for everything outside the process (search, crawler, store) and the real ledger:

```python
def test_a_paused_owner_stops_self_learning(learner):
    learner, store, ledger, searched, read, _ = learner
    ledger.pause(by="owner", reason="test")
    assert asyncio.run(learner.learn_once())["outcome"] == "paused"
    assert searched == [] and read == [] and store.datasets == []
```

A fake must honour the real contract. The crawler's `withhold(admissible)` passes each page's stored **text**, so
a fake that passes page objects hides a real bug. Copy the contract from the real class, not from memory.

## 8. Testing

| What | Command | Notes |
| --- | --- | --- |
| One area | `python -m pytest -q tests/unit/tools/test_proxmox_tools.py` | seconds |
| Everything | `python -m pytest -q tests/unit` | about 5,500 tests, ~15 minutes |
| Deployment checks | `python -m pytest -q deploy/tests` | configuration validator |

Write the failing test first, watch it fail for the right reason, then make it pass. Keep tests independent of
the machine: a test must not depend on free disk space, CPU features, mains power, the network or the clock. Fix
such values inside the test and test the rule separately:

```python
def test_a_model_is_fetched_into_a_new_folder_and_checked(tmp_path, monkeypatch):
    # Free space is a fact of the machine running the tests: fix it here, test the rule on its own.
    monkeypatch.setattr(model_store.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * 1024**3))
    ...
```

Routing changes need more than unit tests. Feed a recorded model response through the real router without a GPU:

```python
router = LLMRouter(registry, RecordingInference(recorded_plan), "hub-main", strict_contract=True,
                   router_prompt_profile="compact", candidate_selector=FixedSelector(candidates))
routes = asyncio.run(router.route_with_repair("Is node <node> waiting on a reboot?"))
assert [route.semantic_intent.allowed_tools for route in routes] == [["proxmox_node_maintenance"]]
```

(see `tests/unit/subagents/core/orchestration/test_compact_routing.py`).

## 9. Debugging a request

The AI log prints one line per stage; grep for these prefixes:

| Prefix | Tells you |
| --- | --- |
| `[JOB]` | a job started or finished, with its status |
| `[ROUTER] Rejected semantic intent` | why the router's plan was refused (then one bounded repair runs) |
| `[WORKER] Proposed tool` | the exact tool and arguments a specialist proposed |
| `[WORKER] Gateway result` | `decision=` the gateway's verdict (`unknown_arguments`, `grounding_failed`, `policy_denied`, ...) |
| `[INFERENCE_METRIC]` / `[GPU_METRIC]` | each model call: stage, time, tokens |
| `[INFERENCE_INPUT] prompt_tokens=` | prompt size; a routing prompt in the tens of thousands means the standard catalog on a small model |
| `[MODEL_CACHE] HIT/MISS` | whether the model was loaded from the prepared cache |
| `[AUTOMATION]`, `[CONTINUAL]` | background actions and their outcomes |

Common causes:

- **Routing takes minutes on a local model:** the hub uses the standard catalog. Set
  `"router_prompt_profile": "compact"` in its model profile.
- **`unknown_arguments`:** the worker added an argument the tool does not take. Fix the specialist's instructions
  and add a training example; never widen the schema to accept it.
- **`Worker returned invalid JSON` / `must be a JSON array`:** a small worker model's formatting. The parser repairs
  only the one case with a single valid result (a missing final `]`).
- **The answer states a wrong figure:** make the tool's formatter state the figure in words and declare
  `synthesis_evidence: "answer"`.

## 10. Style and conventions

- Python 3.12, standard library first; check `requirements*.txt` before importing anything new.
- Small functions with docstrings that say **why**; comments for rules and their reasons, not for what the next
  line does.
- Errors that reach users are plain words with the next step; never stack traces, hosts or secrets.
- Match the line endings of the file you edit (most files are LF; a few are CRLF).
- Product documentation lives here in `docs/`; keep agent notes and local audit files out of the repository.
