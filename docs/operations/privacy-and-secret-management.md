# Privacy and secrets

## What leaves this machine

Nothing goes to a model outside this machine unless a user selected a connection to one, or assigned one to a specialist. A
model at a *local address* counts as outside too, because such a server can pass a request on to its maker's cloud.

| Step | What the selected connection receives | Turned off by |
|---|---|---|
| Choosing the tool | The message, recent messages of the chat, descriptions of tools | Not selecting a connection |
| A specialist's step | The message, the user's own recent messages, that specialist's tools | Setting that specialist to its local model |
| A networking step | The same as a specialist's step | Off by default: "Networking model" in the connection's settings |
| Writing the answer | The message, recent messages, the results of the tools | Not selecting a connection |
| Passages from the user's datasets | Only in the answer step | Off by default: "Reference data" in the connection's settings |

**Setting a specialist to its local model keeps its own step local, not its result.** The main connection usually writes the
answer from that result. To keep a kind of work entirely on this machine, do not select an outside connection.

Janus never moves on to another provider, and a failing local model never causes an outside request
([details](../deployment/external-providers.md#when-a-provider-fails)). There is no setting that asks before each
transmission, and none that keeps certain kinds of data back.

Tools contact the systems they are for, such as Jira, the directory or Proxmox, whatever model is used.

## Where secrets are

| Secret | Where | Protection |
|---|---|---|
| Keys of model connections and of linked systems | AI: `EXTENSION_STORAGE_ROOT/extensions.sqlite3` | Encrypted with `credentials.key` in the same directory |
| Temporary passwords of new accounts and mailboxes | Backend database | AES-256-GCM with `CREDENTIAL_ENCRYPTION_KEY_B64` |
| Account passwords | Backend database | PBKDF2-SHA-256 |
| Session, reset and verification tokens | Backend database | Only their SHA-256 |
| Token between backend and AI, database password | The private settings files | File permissions only |

- `credentials.key` lies beside the data it protects. Whoever can read that directory, or a [backup](../backups.md), can read
  the keys.
- **Neither encryption key can be replaced yet.** With a new key, everything encrypted with the old one is unreadable:
  users would have to enter their keys again.
- Docker administrators can read the settings of a container.

## What is stored unencrypted

Chats, jobs, tool results, datasets and their passages, and settings. Protect the disk and the backups accordingly.

The AI also keeps each result the backend refused, for 30 days ([why](../operations.md#a-result-that-could-not-be-saved)).

## Logs, metrics and traces

- Metrics and the run graph keep names, times and counts. They never keep messages, arguments, answers or model output. In
  the run graph, each user sees only their own runs.
- The backend logs no request contents at its normal level. At debug level it would log messages and answers; only
  passwords, tokens and keys are filtered then.
- The nginx container logs no query string, because password links carry a token there.
- The AI logs names of tools and steps, and errors. An error can quote a word from a request, so treat that log as private.
- A chat never shows the text of an unexpected error, because it can hold a path or an address. It shows a fixed sentence
  and points to that log.
- Capturing requests for training is off by default. A request that used an outside connection or a dataset is never
  captured.

## If something leaks

| What | Do this |
|---|---|
| A provider key | Revoke it at the provider, then save a new one on the connection |
| `ITSM_INTERNAL_JOB_TOKEN` | Change it in the backend and the AI together, then restart both |
| `credentials.key` or a backup of it | Revoke every key stored in Janus at its provider |
| A user's password link | Set a new password with a new link. That ends every older link and signs the account out everywhere |

See also the [security policy](../../SECURITY.md).
