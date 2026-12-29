# User models, harnesses and datasets

Local models remain the default. The signed-in account can select another model
or harness in **Models, harnesses and datasets** (Ctrl/Cmd+,). Changes apply to
future requests. Networking uses its existing dedicated local model by default;
each connection can explicitly opt in to handling networking requests too.
The application database is not replaced by user datasets.

## Model connections

- **Model API:** base URL ending at the API root, model identifier and optional
  API key. Uses the common `POST /chat/completions` JSON protocol; no OpenAI
  account or SDK is required. Works with compatible local servers and providers.
- **Installed local model:** choose a enabled profile discovered from the runtime.
- **Model store** (when the operator configured one with `JANUS_MODEL_STORE_FILE`): the picker
  is a searchable dialog listing every store entry with its kind, version and size. A whole
  model loads when the server can load its family, or when the operator already serves that
  model version through a profile of their own (the hub's Ministral, for one); a connection to
  it then uses that profile's loader and its loaded base. An adapter names the store model it
  was trained on (read from its `adapter_config.json`); it loads on that base, both pinned to
  their store versions and checked file by file before they load. Training folders, probes and
  adapters whose base is not in the store are listed with the reason and cannot be chosen.
  Each specialist's **Store** button saves the chosen entry as the account's connection (once;
  choosing it again reuses it) and assigns it to that specialist in one step
  (`assign_role` with `store_model`).
- **Pi / OpenCode:** installed stable CLI adapters, with explicit provider/model
  identifiers. The host currently has OpenCode 1.18.35 and Pi 1.1.0. Native tools,
  extensions and project configuration discovery are disabled. ITSM's existing
  parser, SemanticGuard, approval and ToolGateway remain the execution boundary.
  CLI calls use an isolated temporary home, bounded output and 120-second timeout.
  Their token limits are provider-specific; the adapter does not promise the same
  exact token cap as direct HTTP generation.
- **Uploaded model:** choose a single Transformers model folder containing
  safetensors weights, config and tokenizer files. Only data files are uploaded;
  custom Python code and pickle weights are not accepted. The server validates
  file references, tokenizer loading, supported causal architecture and estimated
  GPU capacity before registering a lazy 4-bit model. Format admission is not
  evidence of inference quality or a guarantee against runtime GPU exhaustion.

API keys are encrypted in the owner-scoped extension store and excluded from
catalog responses. Pi keyed profiles currently support explicit `openrouter/`,
`anthropic/`, `google/`, `groq/`, `mistral/`, `openai/`, `xai/`, and `cerebras/`
prefixes. OpenCode receives the selected provider key through its private process
environment and provider options. Account credentials from the host are not inherited.

### Which stages use the selected connection

Selecting a connection applies to compact semantic routing, specialist reasoning,
direct answers and synthesis. A deterministic local search first narrows the
trusted tool catalog. When it does not know every word of a message, the connection
first names the matching tools from a short list
([everyday words](compact-routing.md#everyday-words)). If that answer cannot be
used, a weak, ambiguous or oversized candidate packet needs the full catalog: on the selected connection when its request limit admits
that, otherwise on the local Hub model. An installation without a local model
cannot answer such a message on a connection with a small limit
([external providers](deployment/external-providers.md#the-request-limit-matters-most)).
Candidate selection does not authorize actions: the full registry, semantic
contract and ToolGateway still validate the proposal.

External semantic routing has a total request ceiling of 5,000 estimated tokens
and an output ceiling of 768. External specialist reasoning, direct answers and
synthesis use ceilings of 6,000 and 1,024 respectively. Lower provider, profile or
caller limits still apply. These are application-side estimates; provider
tokenization and CLI overhead may differ. Mandatory instructions and the current
request are never silently truncated to fit. An oversized mandatory request is
rejected before dispatch, and routing permits at most one contract repair.

Networking stays on its dedicated local profile unless the signed-in owner explicitly chooses
**Use this connection for networking** in that model's settings. This option works
with HTTP, Pi, OpenCode, installed local profiles, and admitted uploaded models.
An outbound connection receives the networking request and disclosed capability
context; private reference datasets remain excluded. Selecting another local
model does not modify or retrain the dedicated networking model.
Private reference evidence is available only to direct answers and synthesis;
it is not injected into routing, networking or the specialist step that chooses
a tool and its arguments, so untrusted text cannot steer that choice. A repair
inherits the original stage's connection, retrieval and budget policy.

See [compact routing and verification](compact-routing.md) for the trust
boundary, live evidence and remaining acceptance work.

The HTTP client permits known provider origins and the local endpoints
`http://127.0.0.1:11434` and `http://127.0.0.1:1234`. An administrator can add exact
origins through `EXTENSION_ALLOWED_ORIGINS` (comma separated). Remote URLs require
HTTPS. Embedded URL credentials, redirects, query strings and fragments are
rejected. Endpoints use bearer authentication when a key is supplied.

## Provider usage settings

Personal connections expose **Usage settings**. Set the token/request-per-minute
limits from your provider account and the maximum time a request may wait for
capacity. Empty limits make no assumption about your account tier. Saved settings
can be changed without re-entering the API key; the owner, resource ID, encrypted
credential and selected connection are preserved.

HTTP, Pi and OpenCode connections using the same provider, model and credential
share a process-local 60-second admission window. Requests wait in FIFO order,
oversized requests fail before dispatch, and cancellation removes a waiting item.
Conflicting settings use the lower limit until the bucket expires after inactivity.
Reservations include failures and never refund estimated tokens. Verified HTTP/Pi
usage totals can increase reservations. This does not coordinate other processes,
other applications, or separate keys sharing a provider account. OpenCode accounting
is estimated per invocation; its internal retries cannot currently be disabled
through a verified installed-interface setting. Pi's automatic retries are disabled.

The UI offers reasoning controls from server capability metadata. Supported Groq
GPT-OSS connections via HTTP/Pi can select low, medium or high effort without
raising output limits. Unsupported combinations are rejected. Provider quotas and
truncation remain explicit errors; partial output is not an executable proposal.

The owner-scoped `model_options` command accepts `id`,
`provider_tokens_per_minute`, `provider_requests_per_minute`,
`admission_max_wait_seconds`, `reasoning_effort`, `thinking_mode`,
`answer_max_tokens`, `custom_instructions`, `request_timeout_seconds`,
`retry_attempts`, `retry_wait_seconds`, `networking_inference` and
`reference_passages`.

Answer and request settings:

| Setting | Range | Applies to |
|---|---|---|
| `custom_instructions` | text, at most 2000 characters, no credentials or personal identifiers | The two steps that write the answer the user reads (direct answer and synthesis), on every kind of connection. Added after Janus's own instructions; it cannot change tools, approvals or permissions. Routing, specialist planning and repair never see it. |
| `answer_max_tokens` | 32–1024 | The same two steps, on every kind of connection. The prompt's word limit follows it. It replaces the default output cap of hosted connections but stays within the stage ceiling and `EXTERNAL_INFERENCE_MAX_OUTPUT_TOKENS`. |
| `request_timeout_seconds` | 5–600 | External connections: one provider request (HTTP, Anthropic Messages, Pi, OpenCode). Defaults: 90 s HTTP, `ANTHROPIC_TIMEOUT_SECONDS` (120 s), 120 s harness. |
| `retry_attempts` | 0–3 | External connections. Only a request the provider turned away is sent again: rate limited, overloaded, server error, or the connection could not be made. A timeout is not retried, because the provider may still be working on it. |
| `retry_wait_seconds` | 0–10 (default 1) | The wait before the first retry; each later retry waits twice as long. |

`networking_inference` accepts only `dedicated_local` or `selected_model`; absence defaults
to `dedicated_local`. Null clears an option, including resetting networking to
its dedicated default. Networking mode can be changed for local/uploaded
connections without adding external usage settings or re-entering credentials.
The catalog publishes detached `networking_inference_options` choices for the UI.

This setting changes inference dispatch only. Strict tool-call parsing,
capability schemas, SemanticGuard, provider grounding, approvals, and execution
remain unchanged. A selected model can still fail to produce a valid call; the
runtime reports that failure and never discards invented arguments to force a
successful result. No model weights or existing users' preferences are changed
when deploying this option.

**Local fallback (`LOCAL_MODEL_FALLBACK`, operator setting, off by default).** When it is on and a step's
connection cannot be reached (no connection, a timeout, or the provider turning the request away after its
retries), that step runs on the local model it uses without a connection, and the request's remaining steps stay
local instead of waiting on the same connection again. A connection that answered and failed (authentication,
truncated or malformed output) keeps its error, so a fault the owner must fix is never hidden. The job result lists
each such step under `local_fallbacks` (`stage`, `repair_of`, `reason`), and its inference metrics show the
connection's failed attempt next to the local one. A deployment without local models, or one whose answers must
never come from them, leaves it off.

## Datasets and retrieval

Upload UTF-8 text, Markdown, CSV, JSON or a supported plain-text source/config
file for reference retrieval, or JSONL examples for training, up to 2 MB. The
Data tab also accepts PDF and DOCX files as RAG references. The AI service
extracts selectable text in a separate worker process with the Lua workers'
sandbox: once it has loaded its parsers it can open no file, socket or process,
and it is limited by CPU time (5 s), memory (512 MiB), wall time (15 s), page
count (100), expanded DOCX size and extracted-text size. Password-protected PDFs,
PDFs whose author forbids text extraction, malformed documents and files without
selectable text are refused; a PDF encrypted only to declare permissions (an empty
user password, common for vendor manuals) is read. Scanned-image OCR, macros,
images and embedded attachments are not processed. The original binary
is not retained: the owner-scoped dataset stores extracted text, its digest, the
source file digest/name and parser version, then uses the normal licence, review,
privacy-scan, owner and version checks. Document uploads are reference-only;
training still accepts JSONL and passes its schema and split validation.

Plain-text references include common Python, Lua, Elixir, Nim,
JavaScript/TypeScript, SQL, shell, HTML/CSS, YAML, TOML, INI/CFG and log files.
Alternatively, provide an allowed dataset API URL that returns
`{"text":"..."}` and an optional bearer API key, or crawl a documentation site
(below). Supply source and usage permission
metadata and confirm review. The shared sanitizer and additional conservative
secret/identifier checks apply to contents and metadata; manual review remains
necessary.

### Crawling a site

`dataset_crawl` reads one site into a reference dataset: payload `url` (the page
to start from), `name`, `license`, `reviewed` and optional `replaces`. A user may
crawl the sites the machine profile lists under `sources`, plus the sites they
registered themselves when the profile allows it (`user_sites`); where any crawl
may connect stays the operator's decision, per machine ([Lua machine
profiles](lua-machine-profiles.md#knowledge-sources)). The catalog lists the
owner's sites as `crawl_sites` (`origin`, and `managed` for the machine's own) and
whether registration is open as `crawl_site_registration`.

`crawl_site_add` (payload `origin`, such as `https://docs.example.org`) remembers
a site for the requesting owner; `crawl_site_remove` forgets it. The address is
encrypted at rest and never shown to another owner. Refusals carry a stable code:
`crawl_site_invalid` (not an exact `scheme://host[:port]`),
`crawl_site_needs_https`, `crawl_site_limit` (50 sites) and
`crawl_site_registration_disabled`.

The crawl stays on that
origin beneath the starting path, honours `robots.txt` (with `Crawl-delay`) and
robots meta tags, follows a redirect only when its target passes the same checks
as a link (at most three hops), reads only HTML, Markdown and plain text, and
stops at 25 pages, depth 3, 1.5 MB of text or 110 seconds, keeping the pages read
so far. Each request crosses the Lua connection boundary, and each connection is
checked on the address it actually uses (`crawl_site_unreachable` when that
address is outside what the machine allows).

Pages are reduced to visible text: scripts, styles, navigation, headers, footers
and forms are dropped. The admitted text is one reference dataset in which each
page begins with its title and address, and the dataset records each page's
address and SHA-256 together with skip counts (`robots`, `noindex`, `duplicate`,
`redirect`, `unsupported_content`, `too_large`, `unavailable`, `sensitive`). A
page that admission would refuse (a possible credential or personal identifier,
including in its title) is withheld and counted as `sensitive`, so one page
cannot block the rest of a site; when every page is withheld nothing is saved
(`crawl_all_pages_withheld`). Crawled third-party text is reference knowledge
only and is never admitted for training. A refused crawl returns a `crawl_*`
code and saves nothing. Crawling again with `replaces` stores a new version, so
a changed site never silently rewrites earlier citations.

Reference datasets are owner-private. Search returns chunks with source, digest
and trust metadata. Evidence enters model context separately from user-authored
history, never the semantic authority or permission inputs. Networking inference
does not receive this additional dataset. Retrieval currently uses local FTS;
embedding/vector-provider connectors remain future work.

### Which reference data a request uses

Without a chosen source (`select` with no `dataset_id`), a request searches the
latest version of every ready reference dataset its owner has; choosing one
dataset limits requests to it. Training datasets and other owners' data are
never searched. The `knowledge_search` tool adds the same owner's matching
passages to its result on the host, quoted as reference text.

Each owner's passages are indexed once, when a dataset is admitted, in that
owner's own SQLite FTS5 table (named by a keyed digest, never the owner's id), so
a search reads the index instead of the dataset text and another owner's data
never changes what is found or how it ranks. Deleting a dataset removes its
passages; a store created before the index gains it on first use.

A passage is returned only when its own text holds enough of the question's
words: every word of a one- or two-word question, otherwise at least two and a
third of them, and no fewer than any other passage holds. Words match their other
forms ("freezes" finds "freeze"), grammatical words are ignored, and a page title
helps find a passage but cannot qualify it alone. A question the documents do not
answer therefore gets no passage rather than unrelated text, and the model is
told to say when the passages it was given do not state what was asked.

New reference versions are cut into passages at paragraph, heading and sentence
boundaries (`passage-1200.v1`, about 1,200 characters); versions admitted before
keep their 2,000-character windows (`window-2000.v1`), so their citations still
reopen the same text. A request that found or was given any of its owner's
reference passages is private and never captured for training.

### Which models may read them

A model Janus loads itself (`local`, `uploaded`) always may read the owner's
passages: the text stays on this machine. Any other connection (`http`, `pi`,
`opencode`) gets them only when its own `reference_passages` setting is `send`.
The default is `keep_local`, also for a connection saved before the setting
existed and for a model server at an address on this machine, which can hand a
request on to its maker's cloud. Null clears the setting. The catalog publishes
the choices as `reference_passage_options`.

For a connection that may not receive them:

- the answer step learns that passages matched and stayed here, never their text
  or source;
- a knowledge search's result reaches the model without its passages, and Janus
  adds them to the answer itself; when only passages were found, no model is asked;
- an earlier answer of the same chat that cites passages is replaced by a short
  note, for routing too when any connection of the request may not receive them.
  Phoenix marks such a turn with `quotes_reference_data`; the mark itself never
  enters a prompt.

A step that falls back to its local model reads them as usual.

### Cited answers

A completed answer records `result.references`: one citation for each reference
passage its model calls were given or its knowledge search returned, in that order,
at most ten and without passage text. A citation has exactly `locator`, `dataset_id`, `chunk`,
`sha256`, `content_sha256`, `source` and `license`. Phoenix keeps only well-formed
citations whose locator matches their own dataset, chunk and version, and stores
them with the chat turn so they survive a reload. Each request starts with an
empty list, so a continuation never inherits another request's citations.

`resolve` with payload `{"id", "chunk", "sha256"}` reopens one cited passage for
its owner only, at that exact version. A malformed citation is refused before the
store is read. The reopened passage is still `untrusted_retrieval`: the client
shows it quoted under the answer, never as an instruction.

Training JSONL rows must contain only a `messages` array of role/content pairs,
ending with an assistant target. At least 10 distinct inputs are required.
Conflicting targets are rejected and inputs are split deterministically into
training and validation groups. **Download reviewed training dataset** exports
records with provenance and split metadata for the existing adaptation recipes.
Import does not start training or promote a model. Jobs using a private model,
skills or any of the owner's reference passages are excluded from automatic
shared trajectory training capture.

### Dataset versions

A changed dataset is uploaded as a new version: choose **Upload as → New version
of …** (payload field `replaces`, the id of the version being replaced). Each
version has its own id and content digest and records `version`, `lineage_id`
(the first version's id), `previous_id` and `previous_sha256`. Earlier versions
are kept unchanged, so a citation made against one still resolves; the catalog
marks a replaced version with `superseded_by`. Only the latest version of a
history can be replaced, the purpose cannot change, an identical upload is
refused, and histories are owner-private.

Training splits are fixed across versions: an input keeps the split an earlier
version gave it, even if a version dropped it and a later one restores it. New
inputs fill validation up to a fifth of the version, so evaluation examples
never become training examples. The export carries the version identity.

### Lua row transforms

An optional Lua script can reshape your own JSON Lines rows before they are
admitted, for example to turn ticket fields into chat messages. On the Data tab,
open **Transform rows with Lua**, choose the file, edit the script and press
**Preview**. **Apply and upload** is offered only after a preview of the
current script. Command `dataset_transform` takes `script` and `text` (the JSON
Lines rows). Without `apply`, it returns the counts, at most five transformed
rows and the isolation layers used, and admits nothing. With `apply: true` and
the usual dataset fields, the output is admitted exactly like a `dataset`
upload. The same secret/PII scan, license, review and training-row checks apply
to what the script produced. The dataset records `transform` provenance: the
script and input digests and the row counts.

```lua
return function(row)            -- row is one JSON object
  if row.internal then return nil end   -- nil drops the row
  return {messages = {
    {role = "user", content = row.question},
    {role = "assistant", content = row.answer},
  }}
end
```

The script never runs in the AI service or the browser. Each transform starts a
separate worker process (`services/extensions/transform_worker.py`). The worker
inherits no environment beyond `PATH` and the locale, so it has no credentials
or tokens. Before the script runs it locks itself down:

- no new privileges and no child processes;
- no file writes and no new descriptors (no file or socket can be opened);
- CPU-time and address-space limits;
- where the host allows it, a private network namespace and an empty Landlock
  rule set (no file access, no TCP).

The script sees only `assert`, `error`, `ipairs`, `next`, `pairs`, `rawequal`,
`rawlen`, `select`, `tonumber`, `tostring` and `type`, and selected pure
functions of `string`, `table`, `math` and `utf8`. It cannot use `io`, `os`,
`require`, `load`, `debug`, `coroutine`, `pcall`, metatables, `print` or random
numbers. Only text chunks load; precompiled bytecode is refused.

Limits per transform: script 20,000 bytes, input 2,000,000 bytes and 10,000 rows,
output 2,000,000 bytes, 20 million Lua instructions, 64 MiB Lua memory, 10 s CPU
and 20 s wall time.

The row transform uses a versioned extension manifest, invocation schema and
result schema from Phoenix's canonical `contracts/v1/extensions` directory.
The AI image packages the same schema files and refuses an invalid or incompatible
manifest, mismatched invocation, or malformed result before admitting any rows.
These contracts describe shape and resource ceilings only; they do not register
extensions or grant access. Registration, revocation and audit remain separate
work.

Only JSON data leaves the worker: tables with text keys, arrays with keys 1..n,
text, finite numbers and booleans, nested at most 16 deep. A refusal crosses
the API as `{code, message}`; the codes are `transform_syntax_error`,
`transform_contract_invalid`, `transform_failed` (with the row number),
`transform_instruction_limit`, `transform_memory_limit`, `transform_time_limit`,
`transform_output_invalid`, `transform_output_empty`,
`transform_output_too_large`, `transform_input_invalid`,
`transform_input_too_large` and `transform_script_*`. The catalog's
`transforms` entry says whether this host can run them; transforms need Linux
and the `lupa` package (MIT, bundles Lua 5.4).

Lua is not a security boundary: the isolation comes from the separate
locked-down process, and admission still decides what is stored. Row
transforms are one use of Lua; every model, connection, link and tool also
passes through the mandatory Lua adapter layer (see
[Lua protocol adapters](lua-adapters.md)).

## Skills

A skill is reusable written guidance for the answers Janus writes, as a
`SKILL.md` file: YAML front matter, then the guidance (the format other agents
use, so a skill written for them can be uploaded as it is):

```markdown
---
name: password-reset
description: How to answer password reset requests.
triggers: [password reset, locked out]
always: false
---
Confirm the user's identity before anything else...
```

- **Where it applies.** Only the steps that write the answer the user reads
  (direct answer and synthesis), on the local models and on selected
  connections alike. Routing, tool choice, arguments, approvals and specialist
  steps never see a skill, so a skill changes how an answer is written, never
  which operation runs or what needs approval. It is guidance, not evidence.
- **When.** A skill applies when the request mentions one of its `triggers` (or
  its name) as whole words; `always: true` applies it to every request. One
  answer carries at most two skills and 6,000 characters of their text; skills
  the request names come first.
- **Checks.** Names are lowercase letters, digits and dashes; the guidance is
  at most 4,000 characters; credentials and personal identifiers are refused
  with the same scanner as datasets. A refusal returns a `skill_*` code and a
  fixed message, never the skill's text.
- **Versions.** Saving a changed skill adds a version and uses it; saving the
  same content adds none. The last 10 versions are kept and any can be
  restored. A skill can be turned off without deleting it. Each owner keeps at
  most 50 skills, private to them.
- **Reported.** The job result lists the skill versions that guided the answer
  (name, version, id and digest, never the text) and the chat shows them under
  the answer. A job guided by the owner's skills is private, like one using
  their connection or dataset, and is never captured for training.

Extension actions: `skill_list`, `skill_save` (`text`), `skill_enable`
(`name`, `enabled`), `skill_restore` (`id` of a version) and `skill_delete`
(`name`); `list` includes the owner's `skills`.

## Future workflow connectors

`workflow_validate` accepts a version-1 manifest with name and ordered nodes:

```json
{"version":1,"name":"Read account","nodes":[{"id":"read","capability":"account_status","arguments":{"user_id":"operator"}}]}
```

Validation uses the executable capability catalog, checks arguments/dependencies,
and returns `governed-workflow.v1`. It does **not** execute workflows or register
an n8n webhook. A future runner must supply an authenticated service identity,
pass the existing guard/approval/gateway boundary and reconcile unknown outcomes
without automatically repeating mutations.

## Deployment and API

Phoenix exposes authenticated GET/POST `/api/v1/extensions`. Browser mutations
require CSRF. Phoenix derives the owner from the session and calls the AI's
`/internal/v1/extensions` with the internal token. The synchronous and durable AI
execution endpoints also require that token. Keep both services' tokens aligned.

Commands: `list`, `model`, `select`, `delete`, `probe`, `dataset`, `dataset_url`,
`dataset_crawl`, `crawl_site_add`, `crawl_site_remove`, `dataset_transform`, `search`, `resolve`,
`export_dataset`, `workflow_validate`, `upload_begin`,
`upload_chunk`, `upload_finish`. Each command has `action` and `payload`; only the trusted internal
envelope contains `owner`.

Configuration:

- `EXTENSION_STORAGE_ROOT`: defaults to `~/.local/share/agentic-extensions` on the
  AI host. Preserve `credentials.key` with the database when backing up.
- `USER_MODEL_ROOT`: defaults to `~/.cache/janus/models/user-imports`, outside
  the project tree. Uploads are grouped by hashed owner and upload ID; maximum bundle
  size is 20 GB. Removing a connection does not delete its stored model files.
  Operators should monitor disk usage and remove abandoned uploads when safe.
- `OPENCODE_BINARY`, `PI_BINARY`: explicit installed CLI locations if different
  from `~/.local/share/agentic-harnesses/node_modules/.bin`.

Restart the backend and AI after deploying changes; serve the rebuilt frontend.
Run one AI application process per extension/model storage root. Upload filesystem
work is serialized off the request loop so large-file inspection cannot block job
heartbeats; coordinating shared upload storage across multiple workers is not supported.
Ctrl/Cmd+K opens the command palette; Ctrl/Cmd+, opens connections. The palette
also exposes new chat, search, inspector, refresh and composer focus.

## Free-provider verification

The live unauthenticated OpenCode Zen probe and supported OpenCode CLI probe both
returned HTTP 403. They are not counted as successful external inference tests.
OpenRouter offers free model routes, including `openrouter/free`, but requires an
account/API key and imposes usage limits. No working strong, unlimited, no-key
cloud API is assumed. Local inference remains available without a cloud key.

Official references: [OpenCode providers](https://opencode.ai/docs/providers/),
[OpenCode Zen](https://opencode.ai/docs/zen/),
[OpenRouter free route](https://openrouter.ai/openrouter/free/apps).
