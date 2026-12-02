# File-based Lua plugins

Lua files own the portable protocol behavior. Python loads reviewed artifacts,
validates identities and resource bounds, and performs the admitted native
operation. A plugin mapping receipt does not certify that a provider completed
work. The [adapter runtime](lua-adapters.md) describes process isolation and the
host's authority boundaries.

## Packaged protocol files

| Plugin ID | Executed source | Behavior |
| --- | --- | --- |
| `model.local` | `services/lua_adapters/plugins/local_model.lua` | Canonical local request/response shapes and pinned loader descriptors. |
| `model.openai` | `services/lua_adapters/plugins/openai_chat.lua` | OpenAI-compatible chat body, selected format/effort options and visible response text. |
| `model.anthropic` | `services/lua_adapters/plugins/anthropic_messages.lua` | System extraction, adjacent-turn merging, Unicode-aware cache framing, output/thinking/effort fields and visible text-block concatenation. |
| `model.harness` | `services/lua_adapters/plugins/harness_prompt.lua` | Inference-only Pi/OpenCode prompt framing around the canonical conversation JSON. |
| `connection.default` | `services/lua_adapters/plugins/connection.lua` | Credential-free connection descriptors with unchanged admitted targets. |
| `source.default` | `services/lua_adapters/plugins/source.lua` | Data-source/reference protocol; no training or tool authority. |
| `tool.default` | `services/lua_adapters/plugins/tool.lua` | Registered argument/result protocol preserving actual denied, failed and unknown outcomes. |
| `tool.change_guard` | `services/lua_adapters/plugins/change_guard.lua` | The change guard: judges every change when Janus proposes it and again right before it runs (see below). |

No packaged file contains a selected account, endpoint, local-model path or
provider key. Machine link and model selections belong in the reviewed machine
profile; credentials remain in its separate protected secret store.

## Select another reviewed file

A machine profile can select a file for one protocol without rebuilding Python:

```lua
return {
  plugins = {
    ["model.harness"] = {
      file = "plugins/my_harness.lua",
      sha256 = "REPLACE_WITH_THE_FILE_SHA256"
    }
  }
}
```

Replace the digest with the actual lowercase SHA256 of the exact UTF-8 file
bytes; the placeholder is deliberately rejected. Relative files resolve beneath
the machine profile's directory. Unknown plugin IDs, extra artifact fields,
directory escapes, symbolic links, missing files, oversized scripts and changed
digests are refused. An explicitly selected file never falls back to a packaged
file when invalid. The loader rechecks its source bytes at dispatch.

Executable examples live beside this guide:

- [JSON harness framing](examples/lua/json_harness.lua).
- [A lower OpenAI output cap](examples/lua/bounded_openai.lua).

Copy an example into the deployment's reviewed plugin directory, review changes,
compute its digest and select it in the machine profile. Every script runs in the
existing isolated Lua worker; arbitrary `require`, files, network, processes and
credentials are unavailable inside the interpreter.

## Host interfaces

`services.lua_adapters.plugins.run_plugin` and its async counterpart return the
mapped payload plus an actual source/input/output/isolation receipt. The host
binding pins the plugin ID and selected source digest. The higher-level helpers
are `openai_request`, `anthropic_request`, `harness_prompt`, `openai_response` and
`anthropic_response`, each with an `_async` version.

The OpenAI request guard preserves the admitted model and conversation, caps
output, keeps streaming disabled and excludes native tools/functions. The
Messages guard verifies ordered role/content fidelity, exact system text,
output limits and selected thinking/effort options; Lua constructs the wire
body. Harness JSON serialization is host I/O, while prompt framing is Lua.
Custom harness framing must retain the original conversation and stay within
the actual admitted request budget and byte limit before dispatch.

Response helpers receive only visible text projections. Hidden reasoning is
removed by the host before Lua sees the response. Empty or malformed visible
data cannot be turned into a successful completion by a custom script. HTTP
status, provider finish/stop reason, unexpected native-tool blocks, truncation,
usage accounting and actual raw receipt provenance remain separate host checks.
After a real mutation, a mapping failure cannot erase its provider receipt or
authorize resending it.

The machine profile's general `adapt` hook is distinct from a named protocol
codec. It does not replace `model.openai` merely by returning the original
event. The host applies the reviewed profile hook and selected codec at their
appropriate boundaries, then validates both outputs before I/O.

## The change guard (`tool.change_guard`)

Zero trust for changes (owner decisions 20 and 26 November 2026). Every change
Janus proposes is judged by this one policy before it becomes an approval, and
every approved change is judged again right before it runs: the target may
have moved, or the account may have reached its hourly limit, since the owner
decided. A refused proposal never becomes an approval; a refused approved
change is recorded as failed with the guard's reason and is never sent. Reads
are never judged.

The host gathers the facts (`services/change_admission.py`) from the providers
themselves, never from a model: who asks (`principal`: the owner's account, or
Janus on its own), the lab VMs running now (`lab_running`, automation only), the
tool, the phase (`propose` or `execute`),
whether the requesting account is known and how many changes it ran in the last
hour, the change's kind, whether it is destructive and asks for the typed name,
and where its target lives (a guest's pool and tags read from Proxmox, a new
guest's requested pool (a new database guest or profile VM: the pool and tags
in its frozen plan), a tailnet device's tags read from Tailscale). A target
Janus cannot read is unknown and refused.

The packaged policy's defaults:

- deny by default: only the listed change tools (every change tool Janus had on
  1 December 2026, including the image download and profile VM create added that
  day); a new tool stays refused until it is listed;
- at most 20 changes per account per hour;
- a destructive change only with the owner's typed name;
- Proxmox guests only in pool `janus` or tagged `janus-<role>`;
- tailnet devices only when tagged `tag:janus-<role>`: the owner's own untagged
  devices stay out of Janus's reach;
- tailnet-wide changes (DNS, access rules, keys) by the allowlist, still with
  the owner's approval;
- Janus acting on its own (`principal = "automation"`, no person asked; owner
  decisions 2 and 3 December 2026) may only start and stop guests tagged
  `janus-vm` (the profile VMs), never a destructive change, never anything
  else (`automation_not_allowed`, `automation_outside_lab`), and starts one only
  while fewer than two lab VMs run, counted live by the host (`lab_full`; a
  start without that count is refused). Stopping is never limited. The lab
  lease (`services/lab_lease.py`) checks the same limits itself, records each
  start and stop in the automation ledger, and stops every lease at its
  deadline.

To change a rule, copy `services/lua_adapters/plugins/change_guard.lua` next to
the machine profile, edit it, and select it with its digest:

```lua
plugins = {["tool.change_guard"] = {file = "change_guard.lua", sha256 = "<sha256>"}}
```

The policy answers `{allowed, code, message}` and nothing else; a verdict of
any other shape, a Lua error, a timeout or a file whose bytes do not match the
digest refuses the change (`guard_unavailable`). The verdict names the policy's
SHA-256 so a refusal can be traced to exact bytes. Chat refusals carry the
decision code `change_guard_denied`; run-time refusals the approval error code
`change_guard_<code>`.
