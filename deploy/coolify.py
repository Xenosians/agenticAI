"""Print the stack as one Compose file for Coolify, which then runs it instead of deploy/janus.py.

    python deploy/coolify.py --env-file /path/deployment.env [--gpu] [--machine-profile] [--private-ca] [--tailnet]

The usual Compose files are rendered and validated (deploy/validate.py), then fitted to what Coolify does:

- It connects every container to a second network of its own, and a service name is known on every network. Phoenix
  recognises nginx and the AI by the stack's own network. So the private names (`backend`, `agentic` and so on) become
  aliases there, and the services themselves get other names.
- It starts everything at once, so the schema step runs before the backend in every deployment.
- It must not look for the application images in a registry: load them on that server first.

Paths are those of the server Coolify deploys to; they need not exist here. The file names the private files and holds
none of their values.
"""
from __future__ import annotations

import json
import sys

from validate import DeploymentError, read_arguments, render_compose, validate_model

PREFIX = "janus-"
APPLICATION = {"schema", "backend", "frontend", "agentic"}


def coolify_model(model: dict) -> dict:
    services = {}
    for name, rendered in model["services"].items():
        service = {key: value for key, value in rendered.items()
                   if value is not None and key not in {"build", "profiles"}}
        network = dict(service["networks"]["service"] or {})
        service["networks"] = {"service": {**network, "aliases": [name, *network.get("aliases", [])]}}
        waits_for = dict(service.get("depends_on", {}))
        if name == "backend":
            waits_for["schema"] = {"condition": "service_completed_successfully"}
        if waits_for:
            service["depends_on"] = {PREFIX + other: rule for other, rule in waits_for.items()}
        if name in APPLICATION:
            service["pull_policy"] = "never"
        services[PREFIX + name] = service
    # Without a fixed name, Coolify's project name keeps this network apart from other stacks.
    network = {key: value for key, value in model["networks"]["service"].items() if key != "name"}
    return {"services": services, "networks": {"service": network}}


def yaml_lines(value: dict | list, depth: int = 0):
    """Block YAML with every scalar written as JSON, which YAML reads the same way."""
    pad = "  " * depth
    for key, item in value.items() if isinstance(value, dict) else ((None, item) for item in value):
        nested = isinstance(item, (dict, list)) and bool(item)
        if key is not None:
            yield f"{pad}{key}:" if nested else f"{pad}{key}: {json.dumps(item)}"
            if nested:
                yield from yaml_lines(item, depth + 1)
        elif nested:
            first, *rest = yaml_lines(item, depth + 1)
            yield f"{pad}- {first.strip()}"
            yield from rest
        else:
            yield f"{pad}- {json.dumps(item)}"


def main() -> int:
    options = read_arguments(__doc__)
    try:
        model = render_compose(**options)
        validate_model(model)
    except DeploymentError as error:
        print(json.dumps({"status": "configuration_rejected", "code": str(error)}), file=sys.stderr)
        return 1
    print("\n".join(yaml_lines(coolify_model(model))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
