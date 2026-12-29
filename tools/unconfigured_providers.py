"""Tools of a provider nobody has chosen yet (its ``*_BACKEND`` setting is "unconfigured").

A new installation has no directory, ticketing, asset or knowledge provider, and it must start anyway
(provider-agnostic handoff, 11 and 14.1). Such a tool stays registered with its real signature, because the trusted
catalogue and the executable functions must agree, and each call answers in the tool's own result type that the
provider is not set up, naming the missing setting. A simulated provider is still only ever an explicit choice.
"""
from __future__ import annotations

import functools
import typing

from services.integration_readiness import PROVIDER_FAMILIES
from tools.provider_reads import not_configured

CHOSEN_BY = {
    "directory": "directory_backend",
    "ticketing": "ticketing_backend",
    "assets": "asset_backend",
    "knowledge": "knowledge_backend",
}


class ProviderNotConfigured(RuntimeError):
    """A provider that is not set up was used outside a tool call (an MCP resource, for example)."""


class UnconfiguredProvider:
    """Stands where the provider would be: it holds no data, and every use of it is refused."""

    def __init__(self, label: str, setting: str, capabilities: frozenset[str]):
        self.capabilities = capabilities
        answer = not_configured("", label, [setting])
        self.answer = {key: answer[key] for key in ("ok", "status", "error_code", "error")}

    def __getattr__(self, name: str):
        if name.startswith("__") or name == "answer":
            raise AttributeError(name)
        raise ProviderNotConfigured(self.answer["error"])

    def refusing(self, fn):
        """``fn`` with its own signature and result type, answering that its provider is not set up."""
        try:
            result_type = typing.get_type_hints(fn)["return"]
        except NameError:
            result_type = fn.__annotations__["return"]

        @functools.wraps(fn)
        def refuse(*_args, **_kwargs):
            return result_type(**self.answer)

        return refuse


def unconfigured_providers(settings, given: dict) -> dict[str, UnconfiguredProvider]:
    """The families whose provider is neither chosen in the settings nor given by the caller."""
    families = {family.id: family for family in PROVIDER_FAMILIES}
    return {
        name: UnconfiguredProvider(families[name].name, field.upper(), families[name].capabilities)
        for name, field in CHOSEN_BY.items()
        if given.get(name) is None and getattr(settings, field) == "unconfigured"
    }
