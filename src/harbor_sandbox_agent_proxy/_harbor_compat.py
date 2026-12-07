"""Harbor model-connection compatibility boundary for the sandbox-agent proxy.

Harbor 0.23 and 0.24 declare model connections in ``harbor.agents.model_connection``.
Harbor 0.25 and later declare them in ``harbor.agents.agent_auth_resolution``, where
each name list is a ``*_candidate_names`` field, an agent's own names sit in its
spec's ``agent_provider_access``, and the Google provider entry is ``gemini``. This
module reads either shape, so the rest of the package sees one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module
from types import ModuleType
from typing import Any, Final, NamedTuple, cast

__all__ = [
    "AGENT_AUTH_RESOLUTION",
    "ModelConnectionSpec",
    "ConnectionVariables",
    "agent_variables",
    "provider_variables",
    "resolved_provider",
]

_AUTH_RESOLUTION_MODULE: Final = "harbor.agents.agent_auth_resolution"


def _connection_module() -> ModuleType:
    try:
        return import_module(_AUTH_RESOLUTION_MODULE)
    except ModuleNotFoundError as error:
        if error.name != _AUTH_RESOLUTION_MODULE:
            raise
        return import_module("harbor.agents.model_connection")


_connection: Final = _connection_module()

AGENT_AUTH_RESOLUTION: Final = _connection.__name__ == _AUTH_RESOLUTION_MODULE
"""Whether the installed Harbor declares connections in ``agent_auth_resolution``."""

ModelConnectionSpec = cast(type[Any], _connection.ModelConnectionSpec)
"""Harbor's declaration of how an agent selects a provider and its variables."""

_PROVIDERS = cast(Mapping[str, Any], _connection.PROVIDERS)
_resolve_model_connection = cast(
    Callable[[str | None, Any, Callable[..., tuple[str, str] | None]], Any],
    _connection.resolve_model_connection,
)
_HARBOR_GOOGLE: Final = "gemini" if AGENT_AUTH_RESOLUTION else "google"


class ConnectionVariables(NamedTuple):
    """The API-key and base-URL environment variables one declaration names."""

    api_key_envs: tuple[str, ...]
    base_url_envs: tuple[str, ...]


def provider_variables(provider: str) -> ConnectionVariables | None:
    """Return the variables Harbor's provider table lists for the relay ``provider``.

    ``google`` is the relay's name for Harbor's Google entry under either name.
    """
    access = _PROVIDERS.get(_HARBOR_GOOGLE if provider == "google" else provider)
    return None if access is None else _variables(access)


def agent_variables(spec: Any) -> ConnectionVariables:
    """Return the variables an agent's own ``MODEL_CONNECTION`` declaration names."""
    return _variables(spec.agent_provider_access if AGENT_AUTH_RESOLUTION else spec)


def resolved_provider(spec: Any, model_name: str | None) -> str | None:
    """Return the relay's name for the provider Harbor resolves for ``model_name``.

    The resolution reads no environment variable, so only the declaration and the
    model name select the provider.
    """
    provider = cast(
        str | None, _resolve_model_connection(model_name, spec, _no_env).provider
    )
    return "google" if provider == _HARBOR_GOOGLE else provider


def _variables(access: Any) -> ConnectionVariables:
    if AGENT_AUTH_RESOLUTION:
        return ConnectionVariables(
            tuple(access.api_key_candidate_names),
            tuple(access.base_url_candidate_names),
        )
    return ConnectionVariables(tuple(access.api_key_envs), tuple(access.base_url_envs))


def _no_env(*_names: str) -> tuple[str, str] | None:
    return None
