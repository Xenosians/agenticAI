# Any model, any machine: how Janus stays independent

Janus owns the accounts, permissions, approvals, workflows and data. A model only writes text that Janus checks. Changing
or removing a model therefore changes no permission and loses no data. This page shows where that is decided in the code,
and what is still missing. The parts and their trust boundaries are in [ARCHITECTURE.md](../../ARCHITECTURE.md).

## Where to find what

| Question | Page |
|---|---|
| Run everything on one machine | [Standalone](../deployment/standalone-local.md) |
| Run the services on Proxmox | [Hybrid](../deployment/hybrid-proxmox.md) |
| Use Claude, Groq or another provider | [External providers](../deployment/external-providers.md) |
| Fit models on a graphics card | [Model memory](../operations/model-resource-management.md) |
| Know what leaves the machine | [Privacy and secrets](../operations/privacy-and-secret-management.md) |

## How a model step finds its model

```text
step (choose tool, specialist, networking, write answer)
  -> stage policy        may this step use a connection, and may it read datasets?
  -> the user's choice   the specialist's own connection, else the selected one, else a local model
  -> the connection      limits, waiting, retries, one adapter per protocol
  -> plain text          checked by Janus before anything runs
```

| Part | Code |
|---|---|
| Rules per step | `subagents/llm/runtime/stages.py` |
| The user's choice | `services/extensions/context.py` |
| The one entrance for every model call | `subagents/llm/runtime/inference.py` |
| Request limits | `services/extensions/budget.py` |
| Adapters for connections | `services/extensions/transport.py` (OpenAI-compatible), `anthropic.py`, `harness.py` (Pi, OpenCode) |
| Adapters for local models | `subagents/llm/runtime/factory.py`, `subagents/llm/backends/` |
| Memory and queue of local models | `subagents/llm/runtime/model_manager.py`, `residency.py`, `scheduler.py` |

To add a provider, extend these. Do not add a second registry, queue or model manager.

## What holds, and the test that proves it

| Promise | Test |
|---|---|
| Starts without a local model | `tests/unit/subagents/test_hub_without_local_models.py`, `tests/unit/subagents/llm/runtime/test_inference_without_local_models.py` |
| Installs without PyTorch | `tests/unit/config/test_hosted_requirements.py` |
| Starts when no directory, ticket or asset system is chosen | `tests/unit/test_mcp_unconfigured_providers.py` |
| Each specialist can have its own connection | `tests/unit/services/test_role_assignments.py` |
| Passages of datasets stay here by default | `tests/unit/services/test_reference_passage_policy.py` |
| Slang, Indonesian and "it" become registered tools and checked values | `tests/unit/subagents/core/orchestration/test_everyday_words.py` |
| A step moves to a local model only when the operator allows it | `tests/unit/subagents/llm/runtime/test_local_fallback.py` |
| A failure has the same name on every kind of connection, and an unfinished answer is refused | `tests/unit/services/test_provider_failures.py` |

Without a local model, a Proxmox setting or a graphics card, the whole stack was also run in containers on
29 December 2026: start, sign-in, and a message answered with the request to connect a model. A real answer from a hosted
provider has not been tried in that stack yet.

## What is still missing

Most important first:

1. No check of free memory before a local model loads.
2. A specialist set to its local model still hands its result to the main connection for the answer.
3. A connection cannot be switched off without deleting or deselecting it, and its health is not stored.
4. Everyday words are measured on one Claude connection only. Local models do not get the new reading step.
5. With local models, four specialists still name fixed model profiles, which then all have to exist.
6. The AI service runs on Linux only.
