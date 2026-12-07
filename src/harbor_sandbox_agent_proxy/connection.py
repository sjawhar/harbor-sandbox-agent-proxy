"""Derive proxy connection variables from Harbor agent declarations."""

from __future__ import annotations

import dataclasses
from typing import Final

from harbor.agents.base import BaseAgent
from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.gemini_cli import GeminiCli

from ._harbor_compat import agent_variables, provider_variables, resolved_provider

PROXY_BASE_PATHS: Final = {
    "anthropic": "",
    "google": "",
    "openai": "/v1",
    "openai-responses": "/v1",
}


@dataclasses.dataclass(frozen=True)
class AgentConnection:
    """The model connection variables one Harbor agent declares."""

    provider: str
    api_key_envs: tuple[str, ...]
    base_url_envs: tuple[str, ...]

    def proxy_env(self, *, key: str, port: int) -> dict[str, str]:
        """Point every declared key and base-URL alias to the sandbox relay."""
        base_url = f"http://localhost:{port}{PROXY_BASE_PATHS[self.provider]}"
        return {
            **{name: key for name in self.api_key_envs},
            **{name: base_url for name in self.base_url_envs},
        }


def agent_connection(
    agent_class: type[BaseAgent], model_name: str | None
) -> AgentConnection:
    """Return the relay environment required by the Harbor ``agent_class`` declaration."""
    spec = agent_class.MODEL_CONNECTION
    if spec is None:
        raise ValueError(f"{agent_class.__name__} declares no model connection")
    provider = resolved_provider(spec, model_name)
    if provider not in PROXY_BASE_PATHS:
        raise ValueError(
            f"the relay serves anthropic, google and openai providers, not {provider!r}"
        )
    provider_names = provider_variables(provider)
    if provider_names is None:
        raise ValueError(
            f"the relay serves anthropic, google and openai providers, not {provider!r}"
        )
    agent_names = agent_variables(spec)
    return AgentConnection(
        provider,
        _names(agent_names.api_key_envs, provider_names.api_key_envs),
        _names(agent_names.base_url_envs, provider_names.base_url_envs),
    )


def served_connection_env(*, key: str, port: int) -> dict[str, str]:
    """Point every public-provider verifier variable at the sandbox relay."""
    environment: dict[str, str] = {}
    for provider in ("anthropic", "google", "openai"):
        names = provider_variables(provider)
        if names is None:
            raise RuntimeError(f"Harbor's provider table has no {provider!r} entry")
        environment.update(
            AgentConnection(
                provider, names.api_key_envs, names.base_url_envs
            ).proxy_env(key=key, port=port)
        )
    return environment


def harbor_connection_names() -> frozenset[str]:
    """Every API-key and base-URL variable Harbor declares for a provider the relay serves.

    Beside Harbor's provider table, this holds the names Harbor's own Claude Code, Codex
    and Gemini CLI agents declare for themselves. The wrapped agent's own names are in
    its ``AgentConnection`` too, so the relay's phase sets them whichever agent it is.
    """
    names: set[str] = set()
    for provider in PROXY_BASE_PATHS:
        table = provider_variables(provider)
        if table is None:
            raise RuntimeError(f"Harbor's provider table has no {provider!r} entry")
        names.update(table.api_key_envs, table.base_url_envs)
    for agent_class in (ClaudeCode, Codex, GeminiCli):
        own = agent_variables(agent_class.MODEL_CONNECTION)
        names.update(own.api_key_envs, own.base_url_envs)
    return frozenset(names)


def _names(
    agent_names: tuple[str, ...], provider_names: tuple[str, ...]
) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*agent_names, *provider_names)))
