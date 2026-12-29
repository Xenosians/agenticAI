from __future__ import annotations

import inspect
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable

from mcp.server import MCPServer


@dataclass(frozen=True)
class RuntimeToolSchema:
    name: str
    parameters: tuple[str, ...]
    required_arguments: tuple[str, ...]
    optional_arguments: tuple[str, ...]
    defaults: tuple[tuple[str, Any], ...] = ()


_LOCK = RLock()
_SCHEMAS: dict[str, RuntimeToolSchema] = {}


def _schema_from_callable(fn: Callable[..., Any]) -> RuntimeToolSchema:
    signature = inspect.signature(fn)
    parameters: list[str] = []
    required: list[str] = []
    optional: list[str] = []
    defaults: list[tuple[str, Any]] = []

    for name, parameter in signature.parameters.items():
        if name in {"self", "cls"}:
            continue

        parameters.append(name)

        if parameter.default is inspect.Signature.empty:
            required.append(name)
        else:
            optional.append(name)
            defaults.append((name, parameter.default))

    return RuntimeToolSchema(
        name=fn.__name__,
        parameters=tuple(parameters),
        required_arguments=tuple(required),
        optional_arguments=tuple(optional),
        defaults=tuple(defaults),
    )


def register_tool_callable(fn: Callable[..., Any]) -> RuntimeToolSchema:
    schema = _schema_from_callable(fn)

    with _LOCK:
        previous = _SCHEMAS.get(schema.name)
        if previous is not None and previous != schema:
            raise ValueError(
                f"MCP capability '{schema.name}' was registered with conflicting signatures."
            )
        _SCHEMAS[schema.name] = schema

    return schema


def runtime_tool_schema(name: str) -> RuntimeToolSchema | None:
    with _LOCK:
        return _SCHEMAS.get(name)


def runtime_required_arguments(name: str) -> list[str] | None:
    schema = runtime_tool_schema(name)
    if schema is None:
        return None
    return list(schema.required_arguments)


def runtime_optional_arguments(name: str) -> list[str] | None:
    schema = runtime_tool_schema(name)
    if schema is None:
        return None
    return list(schema.optional_arguments)


def runtime_registered_tools() -> list[str]:
    with _LOCK:
        return sorted(_SCHEMAS)


def clear_runtime_schemas() -> None:
    """Clear captured executable schemas.

    Intended for isolated contract tests and deterministic registry
    reconstruction. Production capability declarations remain owned by
    create_mcp_server().
    """

    with _LOCK:
        _SCHEMAS.clear()


def _text_only(annotation) -> bool:
    """True for ``str`` and an optional ``str`` (``str | None``): text, with no list or object form."""
    import types
    import typing

    if annotation is str:
        return True
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return False
    members = set(typing.get_args(annotation))
    return str in members and members <= {str, type(None)}


def _keep_text_arguments(server, fn) -> None:
    """Text given to a text parameter reaches the tool as written (live 6 Dec 2026).

    The MCP SDK JSON-decodes a string argument whenever the parameter's annotation is not exactly ``str``, so text
    that happens to be JSON ('{"name": "alpha"}' as a CLI run's stdin) given to a ``str | None`` parameter became a
    dict and failed validation: the live jq run ended "The MCP tool outcome could not be confirmed". Here a text-only
    parameter keeps its string; a list or object parameter still accepts a JSON-encoded string.
    """
    manager = getattr(server, "_tool_manager", None)
    tool = manager.get_tool(getattr(fn, "__name__", "")) if manager is not None else None
    metadata = getattr(tool, "fn_metadata", None)
    if metadata is None:
        return
    text = {name for name, field in metadata.arg_model.model_fields.items() if _text_only(field.annotation)}
    text |= {field.alias for name, field in metadata.arg_model.model_fields.items()
             if field.alias and name in text}
    if not text:
        return
    decode = metadata.pre_parse_json

    def pre_parse_json(data):
        parsed = decode(data)
        return {key: data[key] if key in text and isinstance(data[key], str) else value
                for key, value in parsed.items()}

    object.__setattr__(metadata, "pre_parse_json", pre_parse_json)


class ContractAwareMCPServer(MCPServer):
    """
    MCPServer wrapper that captures executable Python signatures.

    Requiredness comes from the real callable contract (default/no default),
    not from the language model and not from per-tool orchestration branches.
    """

    # Tools of a provider nobody has chosen yet, by name (tools/unconfigured_providers.py); set before registration.
    unconfigured_tools: dict = {}

    def tool(self, *args, **kwargs):
        parent_decorator = super().tool(*args, **kwargs)

        def decorator(fn):
            register_tool_callable(fn)
            from services.lua_adapters.host_boundaries import adapt_tool_callable
            provider = self.unconfigured_tools.get(fn.__name__)
            run = fn if provider is None else provider.refusing(fn)
            registered = parent_decorator(adapt_tool_callable(run))
            _keep_text_arguments(self, fn)
            return registered

        return decorator

    async def list_tools(self):
        """The registered tools, with descriptions an MCP client can read (owner list 4 Dec 2026: "enrich mcp").

        Every tool's description is the trusted catalog's text (owner, 8 Dec 2026: one source of truth); a tool the
        catalog does not describe keeps its own. Every argument without a description takes the catalog's. The
        listing works on copies: the registered schemas, required arguments, types and defaults never change.

        Every tool also carries the standard MCP annotations (owner, 5 Dec 2026: "all mcp is standarized right?"),
        from the trusted catalog only: risk "read" is read-only; a change is destructive unless the catalog calls it
        a create. The idempotent and open-world hints, which the catalog does not state, stay unset.
        """
        import copy

        from mcp.types import ToolAnnotations

        from tools.registry import get_tool

        listed = []
        for tool in await super().list_tools():
            catalog = get_tool(tool.name) or {}
            description = tool.description
            # The trusted catalog is the one source of a tool's description (owner, 8 Dec 2026: the MCP tool
            # definitions are the single source of truth): routing, approvals and the extension catalog read it, so
            # an MCP client reads the same text. A docstring is only the fallback for a tool the catalog does not
            # describe.
            if isinstance(catalog.get("description"), str) and catalog["description"].strip():
                description = " ".join(catalog["description"].split())
            schema = copy.deepcopy(tool.input_schema or {})
            parameters = catalog.get("parameters") if isinstance(catalog.get("parameters"), dict) else {}
            trusted = set(catalog.get("trusted_policy_arguments") or [])
            for argument, prop in (schema.get("properties") or {}).items():
                if not isinstance(prop, dict) or (prop.get("description") or "").strip():
                    continue
                text = (parameters.get(argument) or {}).get("description") if isinstance(
                    parameters.get(argument), dict) else None
                if argument in trusted:
                    # Filled by Janus's policy from a live read before approval; a caller leaves it out.
                    prop["description"] = ("Set by Janus's policy from a live read before approval; leave it out."
                                           + (f" {' '.join(text.split())}" if isinstance(text, str) else ""))
                elif isinstance(text, str):
                    prop["description"] = " ".join(text.split())
            update = {"description": description, "input_schema": schema}
            if tool.annotations is None and isinstance(catalog.get("risk"), str):
                read = catalog["risk"].strip().lower() == "read"
                update["annotations"] = ToolAnnotations(
                    read_only_hint=read, destructive_hint=None if read else catalog.get("operation_kind") != "create")
            listed.append(tool.model_copy(update=update))
        return listed

    async def call_tool(self, name, arguments, context=None):
        """Run one tool as the account the trusted host named in the request metadata.

        The owner is set for exactly this call: a sync tool's worker thread
        copies the context, and the value is reset afterwards, so it never
        leaks into the next call. A call without the key runs with no owner.
        """
        from agent.mcp_client import OWNER_META_KEY, SUBMISSION_META_KEY
        from services.extensions.context import request_owner, request_submission_id

        owner = None
        submission_id = None
        if context is not None:
            try:
                meta = context.request_context.meta
            except ValueError:
                meta = None
            value = meta.get(OWNER_META_KEY) if isinstance(meta, dict) else None
            owner = value if isinstance(value, str) and 0 < len(value) <= 200 else None
            submitted = meta.get(SUBMISSION_META_KEY) if isinstance(meta, dict) else None
            submission_id = submitted if isinstance(submitted, str) and 16 <= len(submitted) <= 128 else None
        token = request_owner.set(owner)
        submission_token = request_submission_id.set(submission_id)
        try:
            return await super().call_tool(name, arguments, context)
        finally:
            request_submission_id.reset(submission_token)
            request_owner.reset(token)
