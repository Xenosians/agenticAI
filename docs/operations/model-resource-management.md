# Memory of the models Janus loads itself

This page is for installations with entries in `MODEL_PROFILES`. Without any, Janus loads nothing and none of this applies.

## What protects the graphics card today

- **One operation at a time.** Loading and generating wait in one queue. More urgent steps go first, equal ones in order of
  arrival. A running generation is not interrupted: after a cancelled job, the next step starts when it has ended.
- **A limit on the number of loaded models.** When it is reached, the model used longest ago is unloaded. A pinned model
  never is. If only pinned models are loaded, the new load is refused.
- **An upload check.** A model that a user uploads must fit the card's *total* memory by an estimate (about 0.75 bytes per
  parameter plus 1 GiB).

## What is missing

**Janus does not check free memory before it loads a model.** Counting models is not enough, because their sizes differ,
and the longer the text, the more memory a generation needs. When memory runs out, the job fails with the technical error
of the library; Janus itself keeps running. The local queue has no length limit and no timeout. Until this exists, choose
the settings below by measuring.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `MODEL_MAX_LOADED_MODELS` | 2 | How many models may be loaded at once |
| `MODEL_PIN_HUB` | `true` | The main model always stays loaded |
| `MODEL_PINNED_KEYS` | none | More models that always stay loaded |
| `MODEL_HUB_GENERATES_ALONE` | `false` | Unload every model that is not pinned before the main model generates |
| `MODEL_SHARED_BASE_ENABLED` | `false` | Models that differ only in their adapter share one loaded base |
| `MODEL_TRIM_ACCELERATOR_CACHE_AFTER_GENERATION` | `false` | Give unused graphics memory back after each generation |
| `HUB_ROUTER_MAX_NEW_TOKENS`, `SPECIALIST_MAX_NEW_TOKENS`, `PRIMARY_RESPONSE_MAX_NEW_TOKENS`, `PRIMARY_SYNTHESIS_MAX_NEW_TOKENS` | 512, 256, 384, 768 | How long the output of each step may be |

Per model, in its profile:

| Field | Default | Meaning |
|---|---|---|
| `quantization` | `auto` | `bnb4` loads the weights in 4 bits; `none` changes nothing |
| `router_prompt_profile` | `standard` | `compact` sends the main model a short list of matching tools instead of all of them |
| `worker_prompt_profile` | `standard` | `compact` shortens the instructions for small specialist models |
| `enabled` | `true` | `false` turns off the model and the specialists that use it |

## A card with 6 GB

- One model at a time: `MODEL_HUB_GENERATES_ALONE=true`. On an RTX 4050 the main model was much slower beside a second one:
  29% of its long generations fell below one token per second, against 8% alone.
- `quantization` set to `bnb4` for models of 3 to 4 billion parameters.
- `router_prompt_profile` set to `compact`, unless the model was trained on the full list.
- `MODEL_SHARED_BASE_ENABLED=true` when several specialists use the same base model.

Look at the free memory (`nvidia-smi`) during the longest request you expect, not right after loading.

## Without a graphics card

Use a connection to a capable model. A very small one on an ordinary server is not enough. llama.cpp with a 0.5B model wrote
about 31 tokens per second on a laptop processor without a graphics card, but as the only connection it answered none of
seven test questions: three needed the full list of tools, which is larger than its request limit, and for the other four it
wrote no valid plan. Loading models inside Janus without a graphics card is not tested, and uploads are refused there.

## Model files

Keep them on the machine that runs the model. A model from the optional
[model store](../user-extensions.md#model-connections) is fetched once, checked file by file and kept. Nothing is downloaded
from Hugging Face by default.
