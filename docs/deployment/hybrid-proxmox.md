# Hybrid: the services on Proxmox, the models elsewhere

Proxmox is one place to run Janus, never a requirement. Janus starts without any Proxmox setting, and the same files run on
any Linux server. Using Janus to *manage* a Proxmox cluster is separate: see [Proxmox](../proxmox.md).

## What goes where

| Part | Place | Why |
|---|---|---|
| Page, backend, AI service, database | A small VM | Together they need little memory while the models run elsewhere |
| Models | A provider, or a machine with a graphics card | A server without one is too slow for anything but very small models |
| Model files | The disk of the machine that runs the model | Copy them once and check their digests. Never load them over the network for each request |
| Backups | A disk other than the VM's own | See [backups](../backups.md) |

Measured on 29 December 2026, idle, with `requirements-hosted.txt` and no model of its own:

| Container | Memory |
|---|---|
| AI service | 188 MiB |
| Backend | 141 MiB |
| Database | 69 MiB |
| Tailnet device | 29 MiB |
| nginx | 10 MiB |
| **Together** | **about 437 MiB** |

These are idle figures. Memory under load was not measured. No container has a memory limit yet.

## The VM

- Use a VM rather than an unprivileged container: Docker inside such a container needs extra rights on the Proxmox host.
- 2 cores, 3 GiB of memory and 60 GiB of disk were enough for the stack beside a deployment panel (Coolify), with about
  600 MiB left. Without the panel, less is needed.
- With memory ballooning, plan with the lower value: that is what the VM keeps when the host runs short.

Then follow [deploy/README.md](../../deploy/README.md), directly or [through Coolify](../../deploy/README.md#on-coolify).

## Reaching the page

Without a public address, port forwarding or a public tunnel, let the stack join a Tailscale network as
[a device of its own](../../deploy/README.md#reaching-it-from-other-machines) (`--tailnet --private-ca`). It publishes no
port on the VM.

## Reaching a model on another machine

The model server needs an address that the AI *container* can reach, HTTPS and a key. List its address in
`EXTENSION_ALLOWED_ORIGINS`, then add it in Store. Two things commonly stop this:

- **Names.** Containers use the VM's name service. A `*.ts.net` name resolves only if the VM itself uses the tailnet's.
- **Rules.** The stack's tailnet device only lets visitors in; the AI does not send through it. The VM needs its own way to
  the model server, and a tailnet policy may forbid tagged machines to open connections at all.

Check it from inside the stack before you add the connection. Any HTTP status, 401 included, means it is reachable:

```sh
docker compose --env-file /path/deployment.private.env -f deploy/compose.yaml exec agentic \
  python -c "import urllib.request as r; print(r.urlopen('https://model.example/v1/models', timeout=10).status)"
```

## Known limits

- The Compose file always starts its own database. A database on another machine works only when the backend runs as a
  process, with `SURREALDB_URL`.
- `MODELS_ROOT` must name a directory even when there are no local models. An empty one is enough.
- The optional [model store](../user-extensions.md#model-connections) accepts only addresses ending in `.ts.net`.
