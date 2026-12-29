# Standalone: everything on one machine

Janus needs no Proxmox, no Tailscale, no graphics card and no model of its own for this. A model can be a connection to a
provider, a model server on the same machine, or a model Janus loads itself.

| | Containers | Processes |
|---|---|---|
| Meant for | Use | Development |
| Needs | Linux with Docker Compose, a DNS name and a certificate for it | Linux (WSL works), Python 3.12, Elixir, Nim, a SurrealDB server |
| Details | [deploy/README.md](../../deploy/README.md) | [Below](#processes) |

The AI service runs on Linux only: every model call passes through a worker that locks itself down with Linux system calls.

## Containers

1. Prepare the inputs listed in [deploy/README.md](../../deploy/README.md#inputs-to-prepare): a private deployment file,
   one settings file each for AI, backend and database, a certificate, and empty data directories.
2. Without a model of its own, set `MODEL_PROFILES={}`, leave `HUB_MODEL_KEY` out of the AI's settings file, and set
   `PYTHON_REQUIREMENTS=requirements-hosted.txt` in the deployment file. The image then contains no PyTorch.
3. Build and start:

   ```sh
   python deploy/janus.py build --env-file /path/deployment.private.env
   python deploy/janus.py up    --env-file /path/deployment.private.env
   ```

4. Create [the first account](../../deploy/README.md#the-first-account).

`PUBLIC_BIND_IP=127.0.0.1` is the default, so only this machine reaches the page. For other machines, see
[Reaching it from other machines](../../deploy/README.md#reaching-it-from-other-machines).

## Processes

Start them in this order. Each repository's README lists its settings.

| Step | Repository | Commands |
|---|---|---|
| 1. Database | backend | `docker compose up -d surrealdb`, or your own SurrealDB 3 server |
| 2. Backend | backend | `mix deps.get`, `mix itsm.schema.ensure`, `mix phx.server` |
| 3. AI | this one | `python -m pip install -r requirements-hosted.txt` (or `requirements.txt` for local models), then `python -m uvicorn api.app:app --host 127.0.0.1 --port 8000` |
| 4. Page | frontend | `nimble install -d`, `nimble build`, `python3 scripts/serve.py` |

These values must agree:

| Value | Where |
|---|---|
| `ITSM_INTERNAL_JOB_TOKEN` | The same in the backend and the AI |
| `PHOENIX_BASE_URL` | In the AI: the backend's address, usually `http://127.0.0.1:4000` |
| `AI_SERVICE_URL` | In the backend: the AI's address, usually `http://127.0.0.1:8000` |
| `APP_FRONTEND_URL`, `CORS_ALLOWED_ORIGINS` | In the backend: the page's address, usually `http://127.0.0.1:8080` |

Run one AI process per storage directory.

## Choosing a model

- **A provider:** see [external providers](external-providers.md).
- **A model server on this machine** (Ollama, LM Studio): add it in Store. `http://127.0.0.1:11434` and
  `http://127.0.0.1:1234` are allowed from the start. Inside a container `127.0.0.1` is the container itself, so there the
  server needs an address the container can reach, listed in `EXTENSION_ALLOWED_ORIGINS` and, for plain HTTP, also in
  `EXTENSION_INSECURE_HTTP_ORIGINS`.
- **A model Janus loads itself:** see [model memory](../operations/model-resource-management.md).

## Checking it

- AI: `http://127.0.0.1:8000/ready`. Backend: `http://127.0.0.1:4000/api/health`.
- Sign in and send a message. Without a model, Janus answers "No AI model is connected yet." and says where to add one.
  That answer proves the whole path from the page to the AI and back.
