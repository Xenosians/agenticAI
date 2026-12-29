# Single-host deployment foundation

This folder defines the application deployment layout for the three sibling
repositories. It is separate from the existing SurrealDB/Samba/mailbox lab
Compose files. It does not start containers, acquire weights, alter a serving
profile, initialize a database or configure Windows/WSL by being present.

## Layout

```text
agenticaiPersonal/itsm-agent/
  Dockerfile                    Python AI runtime and one Uvicorn worker
  docker/entrypoint.py           preserves normal application startup
  docker/healthcheck.py          validates the actual /ready response
  requirements-container.txt    API additions to existing dependencies
  requirements-hosted.txt       the service without PyTorch, for model connections only
  deploy/
    compose.yaml                database, backend, frontend, agentic (AI) and explicit schema task
    compose.gpu.yaml            optional existing-GPU-runtime reservation
    compose.profile.yaml        read-only machine profile and host secret references
    compose.trust.yaml          optional deployment-scoped private CA trust bundle
    compose.tailnet.yaml        optional tailnet device of its own, instead of a published port
    tailnet-serve.json          what that device passes on to nginx
    *.env.example              deployment and separate private runtime inputs
    validate.py                configuration-only check; never calls compose up
    janus.py                   one command: build, up (in order, waiting for health), status, stop
    coolify.py                 prints the stack as one Compose file for Coolify
    tests/test_deployment.py    rejection, context and rendering checks
    kubernetes/README.md        conditional adoption criteria
agenticBackend/itsm_backend/
  Dockerfile                    production Phoenix release
  docker/entrypoint.sh          start, explicit schema command, or one account link
  docker/healthcheck.sh         Phoenix liveness, not AI/provider acceptance
agenticFrontend/
  Dockerfile                    compiles Nim/Karax, then serves static assets
  docker/entrypoint.sh          validates/generates public browser configuration
  docker/nginx.conf.template    HTTPS, REST and browser/internal WebSockets
```

The stack's only published port is frontend HTTPS, bound to loopback by default.
The backend, database, AI endpoint and private callback listener stay on the
project network. No Docker socket, host network or privileged container is
provided. Network egress remains necessary for explicitly configured model,
Jira and mail providers; a private container network is not an egress policy.

The project network's subnet is pinned (`SERVICE_SUBNET`, default
`172.29.0.0/24`; choose a free private range if it overlaps another network).
The backend trusts `X-Forwarded-For` only from that subnet, where nginx is, and
nginx replaces whatever a client sent with the address the connection came
from, so per-client sign-in limits see the real client address and a client
cannot pick its own. The same subnet is the backend's `INTERNAL_ALLOWED_CIDRS`:
the AI hands its results over from there, through nginx's private listener,
which adds no forwarding header because Phoenix never treats a relayed request
as internal. If another proxy or load balancer sits in front of the
frontend, every client would share its address for that limit; configure
nginx's `set_real_ip_from`/`real_ip_header` for that proxy first. Sign-in
allows 5 failures per account and 20 per client address within 15 minutes,
and 5 password-reset requests per client; the backend's `AUTH_SIGN_IN_*` and
`AUTH_PASSWORD_RESET_REQUESTS` settings change these. The
frontend serves its files under a strict Content Security Policy (own scripts,
styles and connections only; no framing, plugins or form posts) with HSTS,
`nosniff` and a closed Permissions-Policy; the API never allows caching.

## Inputs to prepare

1. Place the sibling checkouts at their documented workspace paths, or override
   `AGENTIC_CONTEXT`, `BACKEND_CONTEXT` and `FRONTEND_CONTEXT` explicitly.
2. Copy `.env.example` to an ignored private deployment file. Fill the image
   references with reviewed versions/digests for the target architecture. No
   floating registry default is selected by these files. The image contracts are:
   - Python 3.12 on Debian bookworm, or a compatible reviewed CUDA/PyTorch base;
   - an Elixir/OTP builder and Debian runtime on the same Debian release and
     architecture, because release native libraries must match;
   - a Nim builder containing Nim/Nimble compatible with the repository and Git;
   - an official Alpine-based nginx runtime and a compatible SurrealDB 3 image.
   Application/transitive dependency locking and actual image-build acceptance
   remain required before a release. API dependency pins match the inspected
   runtime; `requirements-container.txt` is not a complete lock.
   Each application image is named after its Compose service: `agentic` (this
   AI repository), `backend` and `frontend`, set by `AGENTIC_IMAGE`,
   `BACKEND_IMAGE` and `FRONTEND_IMAGE` (the example tags them `:local`).
   `SURREALDB_IMAGE` stays an upstream SurrealDB image.
3. Populate separate private `agentic.env`, `backend.env` and `database.env` files from
   their examples. Never copy a host `.env` blindly. Container provider hosts,
   paths, timeouts, logical model keys, endpoint allowlists and tool policies must
   be reviewed for that deployment. Internal service tokens must agree. Database
   credentials must agree between its own file and backend configuration; the
   database does not receive mail or model-provider keys.
4. Provide an existing trusted TLS certificate chain/private key for a DNS
   hostname you control. `PUBLIC_ORIGIN` must exactly match the browser origin
   and published port, for example `https://itsm.example:8443` (illustrative only).
   Use a lowercase DNS hostname; omit `:443` when using the default HTTPS port.
   The same hostname is a service-network alias for HTTPS callbacks on private
   port 9443. Both browser and AI must trust the certificate. Use a publicly
   trusted chain, or the explicit private-CA overlay below. No client disables
   verification or installs trust into the host or dependencies. TLS files mounted into the
   frontend must be readable by its UID/GID **101:101**, including its private key.
   Prepare appropriately protected deployment copies; do not make a system key
   world-readable to work around permissions.
5. Pre-create dedicated database/AI state/tool-workspace directories. Bind mounts
   refuse implicit host directory creation. Database and AI use UID/GID
   **10001:10001** and need the intended read/write access; acquired weights are
   mounted read-only under `/models`. The approved workspace is the only host
   tool workspace mounted at `/workspace`. No startup script changes host owners
   or permissions. Do not point a test stack at existing live data directories.

Secrets are runtime env-file inputs, not build arguments or copied image files.
Docker administrators can inspect container environment variables. Protect the
host files and daemon access; this layout is not a secret-vault implementation.
The ignore policies exclude nested env/key/PEM files as well as known runtime,
model and deployment-private folders. Explicit safe `*.env.example` files are
retained. Never add a secret to an example file.

## Local and outbound inference

Both use the same AI service and execution boundary. With `MODEL_PROFILES={}`
this installation has no model of its own: startup warms nothing, and every
model step runs on the account's connection. A step that connection may not
receive says what to change. Set `PYTHON_REQUIREMENTS=requirements-hosted.txt`
to build that image without PyTorch. Once a profile is configured, startup warms
the Hub and every enabled specialist needs its profile, whatever connection an
account selects. Supply acquired weights and valid profile definitions with
container paths such as `/models/...` for local profiles. The Dockerfiles and
Compose file never change `MODEL_PROFILES`, select an account connection, replace
the networking specialist or silently substitute a mock provider.

Model downloads are disabled by default. Uploaded user models, encrypted extension
metadata/key, approvals, completion outbox and model caches live under the AI's
dedicated `/state` mount. Continual-control SQLite, capture ledgers, mailbox
provisioning locks and the continual automation's learning evidence/artifacts
use that mount too (`JANUS_RUNTIME_LEARNING_ROOT=/state/learning`). The control store is initialized even
when learning is disabled; persisting it does not enable training. An explicitly
selected SQLite asset provider also needs an explicit `/state/...` database path.
Candidate SFT runs started from the Learning page write their inputs, status and
adapter under `LEARNING_RUN_ROOT` (`/state/learning/runs`). The trainer reads base
weights from an enabled local profile's `model_path` (such as `/models/...`) or a
sealed upload under `/state`, needs a GPU (see the overlay below), and never
changes what serves requests.
Lua runs in separate locked-down worker processes inside the AI container: the
mandatory adapter stage in front of every model, connection, link and tool
(`docs/lua-adapters.md`) and the optional dataset row transforms
(`docs/user-extensions.md`). The worker opens a private network namespace and
applies Landlock only where the container runtime allows them; its descriptor,
process and file-write limits apply everywhere. To replace the generic boundary
script, use the machine-profile overlay below. Named protocol behavior lives in
the packaged `.lua` files described by [Lua plugins](../docs/lua-plugins.md),
with optional reviewed overrides selected in that profile. A mismatched digest
refuses dispatch rather than skipping Lua.
Run one AI worker per mutable storage root. A second
container sharing that root is not supported by this foundation.

The optional GPU overlay reserves one GPU through an already configured compatible
runtime. It installs no driver/toolkit and does not alter memory budgets. Review
the base image, PyTorch build and host compatibility first. CPU-only configuration
validation is not proof the configured local models can run on CPU or fit a GPU.

Shell/Git/provider readiness is still deployment-specific: configure logical
repositories and the command allowlist for `/workspace`, provide reviewed build
tools when needed, and set actual reachable provider endpoints. `127.0.0.1` inside
a container means that container. Existing lab providers are not implicitly
attached, enabled or reconfigured. Container-operation tools need a separately
reviewed provider endpoint; no blanket Docker socket is exposed.

## Portable machine configuration

Use `compose.profile.yaml` when this deployment selects its links, model profiles
and protocol files through a [machine profile](../docs/lua-machine-profiles.md).
Prepare a directory containing `machine.lua` and any selected `plugins/*.lua`
files. Set `LUA_PROFILE_ROOT` to that directory and `LUA_PROFILE_SHA256` to the
lowercase SHA256 of the exact `machine.lua` bytes. Review each selected plugin's
digest separately in the Lua declaration. The directory is mounted read-only
at `/run/janus/profiles`; source paths and local-model paths in the declaration
must refer to their actual container locations.

Set `LUA_LINK_SECRETS_FILE` to the separate protected JSON secret-reference store.
It is mounted read-only at `/run/secrets/itsm-links.json` and must be readable by
UID10001 with mode0600 (no group/other permission bits). Prepare that deployment
copy explicitly; the container never changes host ownership. A profile with no
credential references can use an empty JSON object. Credentials are resolved by
the host after Lua runs, and never enter the Lua worker or image.

Declared link sections replace every setting they control, including omitted
credentials; stale runtime env-file entries cannot supplement them. Undeclared
sections retain the application's existing configuration. Missing files,
symlinks, invalid references or changed digests refuse configuration. Model and
provider admission still validate actual resources and permissions; a valid Lua
declaration does not prove readiness.

For a private issuing CA, set `TLS_CA_BUNDLE_FILE` and add `compose.trust.yaml`.
The reviewed PEM bundle must include the ordinary public trust roots alongside
the private CA, so external provider verification stays available. It is mounted
read-only for AI's explicit `ITSM_HTTP_CA_BUNDLE` and frontend health's
`CURL_CA_BUNDLE`. Clients still verify issuer, validity and hostname. Browser
trust is a separate client configuration: isolated acceptance uses a dedicated
browser trust store and hostname mapping, never global trust/DNS edits or ignored
certificate errors. The AI HTTP helper reads the dedicated setting even while
environment proxy discovery stays disabled. Do not add a private key to a trust
bundle.

## Validate, then deliberately build/bootstrap/start

From the AI checkout, configuration validation uses Docker Compose without
building, starting or reading the private runtime env files into its output:

```sh
python deploy/validate.py --env-file /absolute/path/deployment.private.env
```

Use `--gpu`, `--machine-profile`, `--private-ca` and/or `--tailnet` to validate the selected
overlays too. A successful result says
`configuration_validated`, `images_built: false`, `runtime_started: false` and
`e2e_verified: false`. It does not establish certificate validity, provider
connectivity, usable weights or a passing deployment.

### One command

`deploy/janus.py` runs the whole sequence below for you, in order, and stops at
the first step that fails:

```sh
python deploy/janus.py build  --env-file /absolute/path/deployment.private.env
python deploy/janus.py up     --env-file /absolute/path/deployment.private.env [--gpu] [--machine-profile] [--private-ca] [--tailnet]
python deploy/janus.py status --env-file /absolute/path/deployment.private.env
python deploy/janus.py stop   --env-file /absolute/path/deployment.private.env
```

`up` validates the configuration, starts the database, runs the schema task
(every statement is `IF NOT EXISTS`, so running it on every start is safe),
starts backend and frontend, then the AI (`agentic`), and waits for each health check
before the next step. It never builds or pulls images. `stop` keeps every data
directory. Add `--dry-run` to print the steps without running them.

### The first account

Sign-up is closed in production. Once the stack is up, this prints a single-use
link that sets the password of a new account:

```sh
docker compose --env-file /absolute/path/deployment.private.env -f deploy/compose.yaml \
  exec backend janus-backend account you@example.com
```

An address listed in `AUTH_ADMIN_EMAILS` becomes an administrator. For an
existing account the link sets a new password, which is also the way back in on a
stack without outgoing mail. Whoever opens the link controls the account, so give
it to that person alone.

### Reaching it from other machines

The stack does not depend on how users reach it. Choose one; nothing in the
application changes:

| Situation | What to set | Notes |
| --- | --- | --- |
| Only this machine | `PUBLIC_BIND_IP=127.0.0.1` (the default) | Nothing is reachable from the network. |
| Private mesh VPN (Tailscale, Headscale, WireGuard) | `PUBLIC_BIND_IP` = the host's VPN address, `PUBLIC_HOST` = its VPN DNS name | Install the VPN client on the host, not in a container. Tailscale's free Personal plan needs only an account; there is no API key to configure. `tailscale cert <name>` issues a publicly trusted certificate for the name (renew it within 90 days). Only VPN members can connect. |
| A tailnet device of its own | `--tailnet --private-ca` and the `TAILNET_*` settings | The stack joins your Tailscale network itself and publishes no port of the host. See below. |
| Company port forward | `PUBLIC_BIND_IP` = the LAN address the router forwards to; `EDGE_TRUSTED_PROXIES` = the router's address if it rewrites the source | Use a DNS name and certificate you control. |
| Cloud server or load balancer (AWS and similar) | `PUBLIC_BIND_IP=0.0.0.0` or the private address; `EDGE_TRUSTED_PROXIES` = the load balancer's subnet | Restrict the security group to the load balancer, and keep the certificate on nginx (TLS end to end). |

`EDGE_TRUSTED_PROXIES` is a comma-separated list of addresses or ranges that may
name the real client in `X-Forwarded-For`. Leave it empty when users connect
directly: then the connecting address is the client, and no request can choose
its own address for the per-client sign-in limits. A range that trusts every
address (`/0`) is refused.

**A tailnet device of its own.** `compose.tailnet.yaml` adds Tailscale's official
image as one more container. The page is then
`https://<TAILNET_HOSTNAME>.<tailnet>.ts.net`, with a certificate that Tailscale
issues and renews, and only members of the tailnet can open it: no port of the
host, no public address, no Funnel. The container runs without root, without
capabilities and without `/dev/net/tun`. It passes visitors on to nginx over
HTTPS and checks nginx's certificate, which a private CA of the stack may have
issued (`--private-ca`); nginx accepts the visitor's address from this device
only. Turn on HTTPS certificates in the Tailscale admin console first. The auth
key is used once; afterwards the identity of the device is in
`TAILNET_STATE_ROOT`, so keep that directory private and do not run two copies.

**When the network itself cannot be trusted** (for example ISPs that redirect
DNS or rewrite addresses): every browser and service connection is HTTPS and
checks the certificate's name, so a redirected DNS answer reaches a server that
cannot present the right certificate, and the connection fails instead of
leaking anything. Outbound provider calls do the same; the AI never disables
verification. A mesh VPN additionally hides which names you look up, because
its own DNS answers come over the encrypted tunnel. What this cannot fix is an
ISP blocking a destination outright; that needs a different route (a VPN exit
or a server outside that network).

### On Coolify

[Coolify](https://coolify.io) can run the stack instead of `janus.py`. Print one
Compose file and paste it into a new "Docker Compose Empty" service:

```sh
python deploy/coolify.py --env-file /absolute/path/deployment.private.env --private-ca --tailnet
```

It renders and validates the same files first. The paths in the deployment file
are those of the server Coolify deploys to:

1. Load the three application images there (`docker save ... | ssh ... docker load`).
   They are never pulled or built on it.
2. Create the private files and directories there, readable by root and the
   container users only. Copy `tailnet-serve.json` as well and name it in
   `TAILNET_SERVE_FILE`. The printed file names them and holds none of their
   values; Coolify leaves mounted files alone when they must already exist.
3. Create the service and deploy it. The database structure is prepared before
   the backend starts, in every deployment.

Set a value that must stay private in those files, not in Coolify's own
environment variables: Coolify hands those to every container of the stack. For an
update, load the new images, replace the Compose text and deploy again.

Every night Coolify deletes images that no container uses. The application images
cannot be pulled again, so `janus.py build` gives them the label
`coolify.managed=true`, which Coolify skips. If you build them another way, set
that label yourself; otherwise a stack that is stopped overnight cannot start.

When the operator's reviewed inputs are ready, the deliberate deployment sequence
is below. These commands are documentation, not actions already performed:

```sh
docker compose --env-file /absolute/path/deployment.private.env -f deploy/compose.yaml build
docker compose --env-file /absolute/path/deployment.private.env -f deploy/compose.yaml up -d database
docker compose --env-file /absolute/path/deployment.private.env -f deploy/compose.yaml --profile bootstrap run --rm schema
docker compose --env-file /absolute/path/deployment.private.env -f deploy/compose.yaml up -d backend frontend agentic
```

For a reviewed GPU deployment, add `-f deploy/compose.gpu.yaml` to each relevant
command. Add `-f deploy/compose.profile.yaml` and/or
`-f deploy/compose.trust.yaml` to those same commands when selected. Do not start
the normal services until explicit schema bootstrap passes.
The schema task starts Req only and calls the existing canonical schema helper;
it does not start application workers, dispatch jobs or send mail. On a fresh
database it first defines the configured namespace and database (SurrealDB does
not create them on first use); every statement is `IF NOT EXISTS`. A failure
prints only its reason codes.

The backend remains a production release with secure cookies, the exact public
origin/CORS policy and HTTPS forwarding. `MAILER_MODE=local` remains prohibited
by production configuration. Configure a real mail provider, or set
`MAILER_MODE=none` on an installation without one: it then sends and queues no
mail, and a forgotten password needs the operator. Production also leaves
development-only lab mail routing disabled. Provider acceptance/inbox delivery require their own
correlated acceptance evidence.

Single-host releases use `RELEASE_DISTRIBUTION=none`; automatic Erlang node
distribution is not needed here. `RELEASE_TMP=/tmp/janus-release` keeps release
runtime-configuration files on the writable tmpfs rather than the read-only
application filesystem. Future distributed deployment needs a reviewed network
and runtime cookie policy; an image-generated release cookie is not a production
credential to share across nodes.

The frontend terminates TLS and preserves WebSocket upgrade headers. Its image,
including the web root, is read-only at runtime: the entrypoint renders the
browser's `config.js` (the public origin) into `/tmp/janus-frontend` on the
tmpfs, and nginx serves it with `Cache-Control: no-store`. Public
requests cannot route to `/api/internal/` or `/ai_socket`; AI callbacks and the
AI status socket use the separate non-published TLS listener. That listener also
proxies the exact `/api/health` read used by Operations, while refusing other
public API paths. Internal token,
owner, job and attempt checks remain Phoenix application controls.

## Verification and recovery gates

Run the offline checks from the AI repository:

```sh
python -B deploy/tests/test_deployment.py
```

They validate Compose with synthetic inputs, verify negative policy cases,
exercise health/entrypoint response handling and use Docker's real build-context
filter against dummy secret files in a scratch export. No application image,
model, provider, mail recipient or application database is involved. If required
tools are absent, skips remain explicit and cannot be counted as deployment proof.

Still required before deployment acceptance:

- Build the real application images from pinned reviewed inputs, then scan and
  record exact image/dependency/source identities.
- Verify real TLS, schema initialization, auth/chat, uploads/retrieval and both
  local/outbound tool paths inside the isolated stack.
- Prove browser and AI WebSocket reconnect, in-flight approvals, terminal state
  and process restart preserve durable identities without repeated effects.
- Back up the database, AI state, encrypted extension metadata **and its
  credentials.key**, approved workspace and model/artifact identities. Test a
  restore in separate directories before relying on a backup.
- Roll back images/configuration only with compatible persistent schema and
  verified artifacts. Never delete approvals/outboxes or automatically resend an
  uncertain task/mail/report to make a deployment look healthy.

Health checks measure service liveness/readiness. They are not the 84-tool
acceptance gate. Kubernetes adoption remains conditional in its companion guide.

References: [Compose application model](https://docs.docker.com/compose/intro/compose-application-model/),
[Mix releases and one-off eval](https://hexdocs.pm/mix/Mix.Tasks.Release.html),
[SurrealDB readiness CLI](https://surrealdb.com/docs/surrealdb/cli/isready).
