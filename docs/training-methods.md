# Training methods and retrieval

Run commands from the AI repository with the `qwen-infra` Python environment.
`python scripts/training_methods.py` prints the supported method/role matrix.
Support means an implementation exists, not that every optimizer has been validated
on this laptop or that all SRS acceptance criteria are complete.

| Method | Entry point | Admitted input | Current execution evidence |
|---|---|---|---|
| SFT + PEFT/LoRA/QLoRA | `scripts/train_recipe.py --recipe recipe.json --allow-training` | Reviewed, hash-pinned messages; independent train/validation | Every specialist trains with the one portable worker: `python -m learning.cli.train_specialist <name> --device cpu\|cuda` (the name picks the dataset and model) |
| Self-supervised causal adaptation | Same recipe CLI, objective `causal_adaptation` | Reviewed licensed text; next-token loss | Implemented; optimizer run not performed |
| Full parameter tuning | Same recipe CLI, tuning `full` | Same objective-specific evidence | Implemented; conservatively requires at least 16 GiB free VRAM |
| DPO | `scripts/train_preferences.py --settings settings.json --train TRAIN --validation VALIDATION --allow-training` | Existing verified preference partitions with matching base/tokenizer provenance | Real train/evaluate/save path; not run on this laptop |
| PPO | `scripts/train_ppo.py --checkpoint-id ID --cycle-id ID --training-suite router-routing --settings settings.json --allow-training` | Verified Hub adapter and separate training episodes | Existing bounded sequence PPO, deterministic routing reward and value head; no live tool execution |
| RAG | `KNOWLEDGE_BACKEND=local` | Reviewed public JSONL snapshot and SHA256 | Actual lexical FTS5 retrieval; not weight training |
| Continual learning | `python -m learning.cli.run_continual_cycle --help` and existing automation service | Reviewed evidence, replay, checkpoint and promotion contracts | Governed orchestration; no automatic production promotion added |

PEFT is a family of parameter-efficient techniques; LoRA and QLoRA are tuning
configurations, not additional learning objectives. LangChain is not a training method.

## Idle training on a shared machine

The continual automation service (`learning/continual/automation`) trains only
after Janus has been idle, and it keeps out of the way of the person using the
machine (`limiter.py`):

- A cycle starts only on mains power, with `CONTINUAL_MIN_FREE_RAM_GIB` of RAM
  available and `CONTINUAL_MIN_FREE_GPU_GIB` of GPU memory that the cycle can
  use (free memory plus the serving models it unloads). Nothing is claimed
  when there is no room.
- Training holds at most `CONTINUAL_GPU_MEMORY_FRACTION` of GPU memory and
  pauses `CONTINUAL_STEP_PAUSE_SECONDS` between optimizer steps.
- After every optimizer step, and during the pause, it stops when a request
  is running or waiting, on battery, or at shutdown. The cycle then ends
  `interrupted`, its inputs return to pending, and the next attempt waits a
  full idle window.
- A finished cycle registers an unpromoted candidate checkpoint; promotion
  stays a separate decision.

Set `CONTINUAL_REQUIRE_MAINS_POWER=false` only on machines without a battery
report. The service is off unless `CONTINUAL_LEARNING_ENABLED` and
`CONTINUAL_AUTO_TRAIN` are set.

A Hub cycle trains the Hub model itself with QLoRA: the 4-bit model, LoRA
and optimizer state, and the activations and logits of SFT and DPO examples
must fit inside the GPU memory cap. A 3B Hub model does not fit in 85 % of a
6 GiB GPU, so on such a machine leave idle training off or train a smaller
model; raising the cap removes the room the limiter exists to keep.

### Small specialists

The specialists choose and fill in the tool calls, so they gain the most from
training, and the small ones fit beside normal use of a workstation.
With `CONTINUAL_SPECIALIST_TRAINING=true` an idle cycle trains one small
specialist (`learning/continual/automation/specialists.py`):

- Targets are the reviewed configs in `learning/config/specialists` whose base
  model weights fit in `CONTINUAL_SPECIALIST_MAX_WEIGHTS_GIB` (default 2).
  Training files named `<config>-*.jsonl` beside a config belong to it.
- A specialist is trained when its inputs changed since its last candidate:
  the reviewed examples and extra files, its tools and its worker prompt. An
  interrupted run is tried again; specialists take turns.
- The one training worker (`learning/worker`), the same code that trains on
  Proxmox and other machines, trains it in a child process and needs no
  queued learning events: QLoRA SFT under the fit guard (4 epochs, 1,536
  tokens), then DPO on the model's own wrong answers. A stage is kept only
  when it beats the specialist it started from on the held-out cases; when
  none does, the cycle ends `rejected` without a candidate.
- Every training stage runs under the fit guard (owner, 1 December 2026), not
  SFT alone. SFT is scored on its validation rows, DPO on preference pairs held
  out from training (`guard.validation_fraction`, at least one), and PPO on the
  mean reward over the job's validation prompts (the guard sees `1 - reward`).
  A stage stops on overfitting (the held-out figure stalls while the training
  figure keeps improving), a plateau, underfitting or a non-finite figure, and
  keeps the adapter of its best held-out evaluation: SFT through its
  checkpoints; DPO and PPO save none, so the best adapter weights are kept in
  memory and put back. Each stage's result reports `guard` (best step, fit
  verdict, why it stopped, `restored_best_step`). With nothing to hold out
  (one preference pair, one prompt), DPO and PPO do not train.
- The job carries the limits above: the worker pauses
  `CONTINUAL_STEP_PAUSE_SECONDS` (at most 60) between optimizer steps and
  holds at most `CONTINUAL_GPU_MEMORY_FRACTION` of GPU memory. For a request,
  battery or shutdown the cycle asks the worker to stop; it stops at its next
  step, held-out case or pause, and is killed if it has not stopped within two
  minutes. A stopped run leaves nothing behind; a failed run keeps its log
  (`runs/<job>.log`).
- The worker gets no service secrets and downloads nothing: its job folder
  links the base model's local weights and holds the training data.
- Janus's own held-out gate then checks the candidate next to the specialist
  serving now. It is kept as `candidate` only when it passes every case and
  does at least as well; otherwise as `rejected`. Either way it is not
  registered or served; putting one into service stays a separate decision.

`CONTINUAL_HUB_TRAINING=false` leaves the Hub cycle off while specialists
train. On a 6 GiB laptop GPU the worker took the access specialist from 0 to
13 of 13 held-out cases in 219 s, peaking at 1.4 GiB of GPU memory and 3.5 GiB
of RAM (SFT 88 s; DPO found no wrong answers to learn from).
DPO and PPO default to a 12 GiB free-VRAM preflight in their new CLI entry points.
These are conservative policies, not claims that every model needs that much memory.

## Generic recipe

The recipe schema is `learning.training.recipes.AdaptationRecipe`. Required fields:
`objective`, `model_path`, `dataset`, `dataset_sha256`, `allowed_sources`,
`allowed_licenses`, `output_root`. `tuning` defaults to `qlora`; `role` defaults
to `specialist`. Paths must refer to acquired local weights and separate output.
Run without `--allow-training` to validate the dataset without loading a model.

Each JSONL row requires `id`, `source`, `license`, `reviewed: true`, `split`
(`train` or `validation`), plus `messages` for SFT or `text` for causal adaptation.
Duplicate content, cross-split leakage, changed hashes, malformed records and
privacy-scanner findings are rejected. SFT masks the prompt loss; oversized
examples fail instead of silently losing their assistant target. Outputs include
metrics and artifact hashes and remain candidates.

## Native templates and adapter scope

The shared Hub SFT/DPO/PPO encoder also rejects oversized examples and requires
the full serving prompt to remain a prefix of the completed training sequence.
It masks every prompt token and retains the complete assistant answer and EOS.
Native template errors fail the run instead of silently changing serialization.
Transformers mappings and the Mistral native assistant-continuation API are
supported; a generic text fallback is reserved for tokenizers without a native
chat template.

Text adaptation of Mistral3 checkpoints targets language projections. The vision
tower and multimodal projector remain frozen. Fresh and resumed adapters check
their actual trainable parameter scope before optimization; unsafe existing
adapters are rejected without rewriting their saved targets or ranks.

Training requirements pin `datasets==5.0.1`, matching the existing DPO API gate.
Other dependency declarations are not a complete reproducible environment lock.
These compatibility and rejection checks do not establish model quality or mean
that a new SFT, DPO or PPO job has run.

The Ministral specialist's suffix-only loss sums supervised-token loss and
normalizes it by the entire gradient-accumulation window's target count. Unequal
target lengths and a short final window therefore retain the same weighting as
full causal loss. CPU Trainer/LoRA gradient tests verify this calculation; they
do not establish GPU performance or distributed training acceptance.

## Jira corpus preparation

`jira_sft_corpus.py` preserves the historical `legacy` layout by default. To
prepare a separate candidate using the runtime's isolated local task layout:

```sh
python scripts/jira_sft_corpus.py --output /path/to/new-corpus \
  --worker-prompt-profile compact_grounded --prompt-layout runtime_task
python scripts/jira_sft_corpus.py --output /path/to/new-corpus \
  --worker-prompt-profile compact_grounded --verify-only
```

This layout narrows each capability catalog to its declared tool, binds only
grounded argument fields and places the original request last. Verification
reconstructs each record's messages from current trusted metadata and checks
split hashes. Training manifests retain the layout; historical artifacts remain
readable. It covers isolated local tasks, without prior conversation, outbound
connection role changes or verified account continuation content.

Jira encoding now uses the same strict prompt/completion boundary as Hub
training. Mandatory instructions and target tokens are never clipped. Native
templates own their EOS; the fallback adds one terminal EOS. Oversized examples
identify the record and fail admission. A corpus schema check alone does not
establish that its sequences fit the chosen training budget.

With the cached Jira tokenizer, the 376-record candidate spans 1,172–1,402
tokens; 23 exceed the CLI's 1,280-token default. The old full-catalog candidate
spans 1,773–1,963 tokens, all above that limit. Neither corpus fits the trainer
function's 1,024-token default. That tokenizer-only admission check discarded no
records and performed no optimization. A training run must declare its sequence
budget and resource settings separately; this measurement is not permission to
increase either.

The existing merged model passed 24/33 isolated protocol cases with its legacy
prompt and 3/33 with the experimental grounded prompt. Both quality gates
failed. Preparing a corrected corpus does not activate that prompt, retrain the
model, prove live Jira execution or complete the MVP.

## Jira training guard

`jira_sft_train.py` measures validation loss before training and every
`--checkpoint-interval` optimizer steps, saves a checkpoint at the same
interval and keeps the newest and the best. It stops after
`--early-stopping-patience` checkpoints without a lower validation loss and
ends on the best adapter. `--resume-run RUN_DIR` continues an interrupted run
from its newest checkpoint only when the run's `run-config.json` (corpus
hashes, prompt layout, step budget, sequence length, LoRA and optimizer
settings) matches. The training manifest records the validation summary.
The shared specialist trainer (`specialist_sft.py`) still has no validation
checkpoint selection.

`jira_sft_preflight.py` accepts the same candidate prompt and numeric recipe
options as `jira_sft_train.py` (the defaults are unchanged). Pass the same
`--worker-prompt-profile`, `--max-length`, `--max-steps`, learning rate,
accumulation, LoRA and checkpoint/patience options to both commands. Preflight
verifies both corpus splits and uses the trainer's strict encoder, including
saved `runtime_task` messages, complete targets and template/EOS boundaries.
An oversized record rejects the check by identity rather than being clipped or
reported as ready. It also requires CUDA/BF16 and instantiates the actual
validation/checkpoint `TrainingArguments`; a pass establishes prerequisites,
not optimizer completion, a quality gate or live tool execution. Tokenizer-only
sequence admission remains separate from hardware readiness. No preflight
operation changes the serving prompt or model binding.

New Jira runs also pin the resolved base-model path and fresh content hashes for
the checkpoint, configuration and tokenizer. Resume checks bypass the runtime's
fingerprint cache, so replacing bytes at the same path is a mismatch. Older runs
without that recorded identity cannot establish which original base was used;
they are preserved for reconciliation and cannot be made resumable by assigning
today's fingerprint to their old configuration.

Recipe validation and resume-file checks precede CUDA checks and model loading.
The newest checkpoint must retain its adapter, optimizer, scheduler, RNG and
Trainer state, plus the validation-best adapter and matching early-stop state.
An incomplete newest checkpoint is rejected without falling back to an older
one. These are metadata and nonempty-file checks; Trainer still validates and
loads the binary states later. Completed optimization or an existing training
manifest requires artifact reconciliation instead of repeating optimizer steps.
The initial validation loss is diagnostic: the untrained adapter is not a saved
best-checkpoint candidate, and a low validation loss does not replace held-out
tool evaluation or authorized live acceptance.

## Jira evaluation case sets

`jira_sft_register_candidate.py` registers a trained checkpoint as the separate
`jira-func-candidate` profile. It refuses any profile key an agent definition
serves, such as the specialist's `jira-func-trained`. Changing production is
then a separate promotion step, taken only after both evaluations.

`jira_specialist_model_eval.py` scores the built-in `development` cases by
default. They guided corpus changes, so a pass there is development evidence.
`--cases learning/evaluation/evals/jira-specialist-holdout.json` scores the
held-out set instead. Its coverage plan was fixed before any candidate was
scored on it. A unit test rejects any held-out request that shares a request
template or a free-text value (ticket key, label, search text, name) with a
training record.
Shared values from closed vocabularies are allowed (status, priority, ticket
type, template, relationship). Every report records `case_set` and
`case_set_sha256`. Promotion needs both sets at a strict pass. Do not tune
the corpus on held-out failures: that turns the set into development data, and
promotion then needs a newly written held-out set.

### Account-to-ticket continuation

After an approved account creation, the Jira specialist receives one extra
system message: the verified `user_id` and email, with the instruction to
compose the ticket summary from them. `ticket_continuation_message` in
`agent/onboarding.py` builds it for the runtime, the corpus and the evaluation,
so all three render the same prompt. The runtime-task corpus includes
continuation records (`verified_account` set) whose target summary names that
account. The legacy layout cannot carry this message and omits them.

`--cases learning/evaluation/evals/jira-continuation-holdout.json` scores this
step. A proposal passes only with the bound project copied exactly, a
non-empty summary naming the verified `user_id` or email, and no other
argument. A unit test rejects any of these cases whose request, account or
project appears in training. Continuation prompts reach 1,445 tokens, so train
with `--max-length 1536`; serving does not truncate the prompt.

Account ids take three shapes: derived from the names (`fqureshi`), with a
numeric suffix when that id is taken (`wzhao5`), and generated, digit-heavy
family names for service and lab accounts (`pkx41d0e7`). A model taught only
plain names copied the request into the summary for unseen plain names and
repeated one phrase until its token limit on a generated id, so the corpus
pairs every request wording with every id shape (40 records; within each
wording every fifth is held for validation). The separate held-out set
`jira-continuation-ids-holdout.json` covers each shape with names, ids,
projects and requests that are absent from training (unit-enforced).

### Ticket search wording

`--cases learning/evaluation/evals/jira-search-holdout.json` scores ticket
searches: search words beside a project, status or priority, digits, longer
phrases, searches without a project, and project-only requests that must not
gain search words. Its requests, projects and words are absent from training
(unit-enforced), and every expected value passes the gateway's quoting rule
(`docs/ticketing.md`). The strict check compares words exactly, including
case; the gateway and Jira's text search ignore case.

## Learning plans for a future web/app control

`services/learning_control` prepares SFT, DPO and PPO candidate plans and
continual-learning evidence cycles as data only. It starts no process, loads no
model and promotes nothing. The caller supplies the session owner and a trusted
registry that resolves resource ids; request bodies carry ids, never paths or an
owner. Another owner's resource is reported exactly like a missing one.

| Method | Required inputs (resource kind) | Entry point recorded in the plan |
|---|---|---|
| SFT | model, `adaptation_recipe`, `evaluation_suite` | `scripts/train_recipe.py` |
| DPO | model, `dpo_settings`, `preference_train`, `preference_validation`, `evaluation_suite` | `scripts/train_preferences.py` |
| PPO (Hub only) | model, `ppo_settings`, `adapter_checkpoint`, `simulator_episodes`, `evaluation_suite` | `scripts/train_ppo.py` |
| Evidence cycle | `trajectory_ledger`, `correction_ledger`, `review_ledger`, `context_ledger` | `learning/cli/run_continual_cycle.py` |

Method, role and tuning follow the matrix above. A plan is refused when inputs
have different base/tokenizer/prompt/catalog identities, when training and
evaluation records overlap (including DPO train/validation), or when the
evaluation suite is empty. Unreviewed, unlicensed or reference-only sources mark
it `blocked`. A resource observation counts only when it is less than five
minutes old and matches the plan's model and configuration. Without one, the
resource state is `unknown`. Every plan also lists trainer admission, host
dispatch, fixed evaluation and separate promotion as outstanding gates, so a
prepared plan is not evidence that training ran or may run.

### Readiness check and candidate runs in the app

The app's Learning page (command palette → "Learning readiness") reads the
owner's models and training dataset versions, checks one selection and, when
that check is `ready`, starts one candidate SFT run:

| Route | Purpose |
|---|---|
| `GET /api/v1/learning` (Phoenix) → `POST /internal/v1/learning/catalog` | SFT/DPO/PPO methods, the owner's models (with `training_available`) and training dataset versions with train/validation counts |
| `POST /api/v1/learning/preflight` (Phoenix, CSRF) → `POST /internal/v1/learning/preflight` | Pins the model and the dataset version by digest and returns `ready`, or `blocked` with every gate that still blocks a run, plus the check's `preflight_sha256` |
| `GET /api/v1/learning/runs` → `POST /internal/v1/learning/runs` | The owner's 20 newest runs with progress, losses and outcome |
| `POST /api/v1/learning/runs` (CSRF) → `POST /internal/v1/learning/runs/start` | Starts a run from exactly that check: the six selection fields plus its `preflight_sha256` |
| `POST /api/v1/learning/runs/:id/cancel` (CSRF) → `POST /internal/v1/learning/runs/cancel` | Stops the owner's active run |

Phoenix supplies the owner from the session, forwards only the declared fields
and checks every receipt before the browser sees it.

A check is `ready` only for SFT with LoRA or QLoRA on owned local weights the
host can read: a sealed upload, or an enabled installed profile with a complete
checkpoint (no adapter-only profile). Outbound connections are inference-only
(`outbound_connection_is_inference_only`); ready local models whose weights are
missing are `local_weights_unavailable`. DPO and PPO stay readiness-only and
keep their method gates. A replaced or changed dataset version is refused.

A new submission re-runs the check. It is refused with `learning_check_changed` when the
answer's digest differs from the one the owner saw, `learning_run_not_ready`
when it is no longer ready, and `learning_host_busy` (HTTP 409) while another run
trains or its process is still releasing resources; one trainer holds the host
at a time. Every start must include a lowercase 32-hex `submission_id`, created
and persisted by the caller before dispatch. The exact owner/request identity
always returns its original run, including after completion, service restart or
dataset supersession. Changing the request under that identity is a 409
`learning_submission_conflict`. A read-only resolve-by-submission endpoint can
recover a lost acknowledgement without submitting another run.

`learning-run.v2` receipts carry the submission and canonical `request_sha256`;
the digest is SHA-256 of the sorted compact UTF-8 JSON of the complete run
request, including `submission_id`, without the separately authenticated owner.
Historical records retain their original outcomes and have null submission/hash
fields; no recovery identity is invented for them.

The registry writes the run's
inputs under `LEARNING_RUN_ROOT/<run_id>/`: `recipe.json` and `dataset.jsonl`
(the admitted train/validation split, server-chosen; requests never carry a
path). Inputs and the run claim are persisted before launch. A standard-library
launcher records the exact child PID, kernel-boot/start identity and launch
token before executing `scripts/run_candidate_training.py` in the same process.
The trainer runs detached
with only `PATH`, `HOME`, locale, cache and CUDA variables, offline model
loading and no provider or service credentials.

The launcher writes `process.json`; the trainer reports progress in `status.json`; the registry alone writes
`run.json`, and a finished record never changes. A trainer failure is shown as
one known code (`insufficient_gpu_memory`, `cuda_unavailable`,
`chat_template_unsupported`, `example_too_long`, `dataset_admission_failed`,
otherwise `training_failed`); details stay in the run's private `trainer.log`.
A trainer that exits without a result, or whose process id was reused, is
`interrupted` when the exact process is known to have exited. An unobserved or
ambiguous launch is `outcome_unknown` and retains its host lease, requiring
reconciliation rather than automatic relaunch. Missing or corrupted
authoritative records make the registry unavailable instead of appearing empty.
Legacy active records without a reliable process identity likewise require
reconciliation. Cancellation remains `cancelling` until process exit is
observed; a process handle prevents signalling a reused PID. A completed report
must match the expected step budget, manifest, recipe and actual artifact hash
before its candidate digest is accepted. A terminal report does not release a
still-running trainer's host lease. The completed candidate never changes
what serves requests (`serving_changed` and `promotion_enabled` are always
false); evaluating and promoting a candidate remain separate steps.

`LEARNING_RUN_ROOT` defaults to `.runtime/learning/runs`. The container sets
`/state/learning/runs`, because the image's file system is read-only.

### Accepted corrections as training data

A correction an owner writes on a task answer ("Give feedback" → correct
result) becomes training data only after a reviewer accepts it, and only when
the owner saves it. The Learning page's "Accepted corrections" section shows
how many can be saved:

| Route | Purpose |
|---|---|
| `GET /api/v1/learning/corrections` (Phoenix) → `POST /internal/v1/learning/corrections` (`apply: false`) | Preview: `ready`, `too_few` or `unchanged`, the usable and withheld counts, and the latest saved version |
| `POST /api/v1/learning/corrections` (CSRF) → the same route with `apply: true` | Saves the next version of the owner's "Accepted corrections" training dataset (`saved`) |

Phoenix sends only the owner's corrections that a reviewer accepted, each with
the request it corrects and when it was accepted. Pending, dismissed and
critique-only feedback never crosses. Each request becomes one example: the
owner's request, then the correction as the assistant target. When a request
was corrected more than once, the latest accepted correction is its target.
A correction the privacy scan flags is withheld and counted. Saving goes
through the ordinary training admission, so it needs at least 10 distinct
requests, keeps every input in the split an earlier version gave it, and
records which feedback the rows came from (`corrections.feedback_ids`).
Uploaded training datasets are never replaced. Saving never starts a run; choose
the new version above it, then check readiness as for any dataset.

## Public retrieval snapshot

Set `KNOWLEDGE_SNAPSHOT_PATH` and `KNOWLEDGE_SNAPSHOT_SHA256` alongside the local
backend. Each JSONL document requires `document_id`, `kind` (`knowledge` or
`runbook`), `title`, `summary`, `content`, `source`, `license`, `reviewed: true`,
and `visibility: public`; `tags` is optional. Search returns observed documents
and provenance. Private documents fail admission: the current service contract
has no authenticated caller identity. This is not full private enterprise RAG.
Documents are untrusted content and cannot authorize tools.

## Networking evaluation

Base model: `Qwen/Qwen2.5-0.5B-Instruct`, pinned revision
`7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0. Base weights and adapters
live under `../models/`, outside the AI repository. Acquisition provenance is
stored beside the model. The original guided test improved from 1/8 to 8/8,
but an independent unhinted check revealed a training-context shortcut. Its
original report is retained in `.runtime/evaluation/networking-unhinted-v1.json`.
The revised training adds unhinted positive examples from the training partition
only; held-out prompts and expected outputs are unchanged. Both evaluations and
human review of negative responses are required before production promotion.
