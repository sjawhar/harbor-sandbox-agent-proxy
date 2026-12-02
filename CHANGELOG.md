# Changelog

## Unreleased

- Keeps one payload-free terminal receipt per phase when the recorded-byte cap refuses a call, including when payload recording is exhausted, and includes it in the JSON outcome.
- Records a Responses call whose input holds the `configuration_update` item that Codex 0.173.0 sends, by leaving that item out of the event's converted messages, and records a request that holds an item Inspect's request converter rejects as an errored event, whose error keeps the first 500 characters of the converter's message. Before, either failed the record, and the handler raised instead of returning the gateway's answer; now the agent gets the answer, and an answered agent call that does not convert refuses the verifier's conversation, with the conversion error in `refusal_reason`.

## 0.1.2

- Records each installed agent caller key before setup and preserves it through relay shutdown so host redaction covers setup-only trials.

## 0.1.1

- The wheel ships a `py.typed` marker, so type checkers read the package's own annotations instead of reporting missing stubs.
- `uv.lock` records the package's own version.

## 0.1.0

- Adds a Harbor relay that keeps model API keys in the host process while an agent runs in a sandbox.
- Provides `RelayAgent` and `RelayEnvironment`, including host methods for routing calls, protecting values, opening an event sink, and selecting bridged MCP tool servers.
- Adds the in-sandbox model proxy, which suspends task tools after the agent turn and records relay activity.
- Adds the `sandbox-agent-proxy` Harbor observer plugin for redacted per-trial outcomes.
- Supports Harbor 0.23.0 through 0.24.x and Inspect AI 0.3.278 or later.
