# External providers: no local model needed

Every model step can run on a connection that a user adds in **Store**. The server then needs no graphics card, no model
files and no PyTorch (`requirements-hosted.txt`). Keys stay on the server: they are stored encrypted, and the browser only
learns that a key is set. The settings of a connection are described in
[user extensions](../user-extensions.md#model-connections).

## Which addresses are allowed

| | Address |
|---|---|
| Ready to pick in Store | Groq, Anthropic, OpenRouter, Ollama and LM Studio on this machine |
| Also allowed from the start | Mistral, Google's Gemini API, OpenCode |
| Everything else, OpenAI included | List its origin in `EXTENSION_ALLOWED_ORIGINS` (comma separated) |

Remote addresses need HTTPS. For a server that has none, also list its origin in `EXTENSION_INSECURE_HTTP_ORIGINS`: the key
and every prompt then cross that network unprotected. A [machine profile](../lua-machine-profiles.md) that declares `models`
replaces the built-in list, so it must name every address itself.

## The request limit matters most

Janus first picks a few matching tools on the server, without a model. When a message has words it does not know (another
language, slang, "hello"), your connection first picks tool names from a short list, about 3,500 estimated tokens. Only if that
answer cannot be used does Janus need the full list, about 21,000. Janus limits what it sends per request:

| Connection | HTTP | Pi, OpenCode |
|---|---|---|
| Anthropic, or a gateway that speaks its format | 32,000 | 32,000 for `anthropic/` models |
| OpenRouter | 9,000 | 8,000 |
| Groq | 7,000 | 6,000 |
| Any other | 7,000 | 5,000 |

When the full list is needed, it goes to the local model if there is one. **Without one, the message fails** on a connection
with a small limit, and Janus says so. A capable model rarely gets there. If yours does, choose a connection with a large
limit, or raise the limit if your account allows it:

| Setting | Applies to |
|---|---|
| `EXTERNAL_GROQ_HTTP_REQUEST_TOKEN_BUDGET`, and the same with `OPENROUTER` or `CUSTOM` | One provider. `CUSTOM` is any address without a provider label of its own |
| `EXTERNAL_HTTP_REQUEST_TOKEN_BUDGET` | Every HTTP connection |
| `EXTERNAL_HARNESS_REQUEST_TOKEN_BUDGET` | Pi and OpenCode |

The full list needs a value of at least 24,000. These are Janus's own estimates, not the provider's count.

## What a user decides per connection

| Question | Default |
|---|---|
| May it receive passages from my datasets? | No |
| May it handle networking requests? | No. Without a local model, networking requests then fail with a message that names the setting |
| How long may a request take, and how often is a refused one sent again? | 90 to 120 seconds, never again |

What a connection receives is listed in [privacy and secrets](../operations/privacy-and-secret-management.md).

## When a provider fails

- A request is sent again only if the provider turned it away, and only as often as the connection allows. Rate limits,
  an overloaded provider and server errors (500 to 599, except 504) count as turned away. A timeout does not, because
  the provider may still be working on the request.
- An answer the model did not finish is refused, whatever stopped it: the length limit, a content filter or an error.
  If the provider gives no reason for stopping, the answer counts as finished. OpenCode does not pass on reasons it
  does not know, so those count as finished too.
- Janus never switches to another provider. `LOCAL_MODEL_FALLBACK`, off by default, lets a step run on a local model when
  its connection cannot be reached. The opposite never happens: a failing local model sends nothing out.
- A job keeps its state. The user sees the reason and can send the message again.

## Known differences between providers

| | Anthropic format | OpenAI-compatible |
|---|---|---|
| Answer appears while it is written | Yes | No |
| Guaranteed JSON for the planning step | No | Two Groq models only |

No provider's own tool calls are used. All of them write the same text format, which Janus checks before anything runs.
