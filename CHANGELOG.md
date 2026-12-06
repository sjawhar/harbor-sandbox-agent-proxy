# Changelog

## Unreleased

- Keeps one payload-free terminal receipt per phase when the recorded-byte cap refuses a call, including when payload recording is exhausted, and includes it in the JSON outcome.
- Records a Responses call whose input holds the `configuration_update` item that Codex 0.173.0 sends, by leaving that item out of the event's converted messages, and records a request that holds an item Inspect's request converter rejects as an errored event. Before, either failed the record, and the handler raised instead of returning the gateway's answer; now the agent gets the answer. The event of an answered call whose request or response does not convert keeps the first 500 characters of the converter's message, and its relay metadata names the error's type (`conversion_error_type`). Such a call, in either phase, counts in the new `unconverted_calls` count instead of `failed_calls`, and in the agent's phase it refuses the verifier's conversation: `refusal_reason` names the call (its method, its index in the outcome's `calls` and the error's type), not the converter's message.
- Each CI `unit` job now runs every step after the install with the Inspect AI and Harbor versions that its matrix entry names. Before, the later `uv run` steps synced the environment back to the versions in `uv.lock`. The job now sets `UV_NO_SYNC` and prints both versions after the install and before the last pytest step.
- The `providers` extra now requires anthropic 2.0.0, google-genai 3.3.0 and openai 3.4.0 or later. These are the minimum versions that Inspect AI 0.3.295 checks before it converts a call. With an older SDK, Inspect raises `PrerequisiteError` instead of converting the call.
- With Inspect AI 0.3.295, a Responses request that holds an `item_reference` item is now recorded as an errored event. This is the same as with 0.3.278 and 0.3.285. Inspect 0.3.295 raises `BridgePolicyError` for that item instead of `RuntimeError`. The record did not catch `BridgePolicyError`, so the record failed. The handler then raised instead of returning the gateway's answer. Now the agent gets the answer, `conversion_error_type` names the type that Inspect raised, and the call counts in `unconverted_calls`.
- The package is tested with Inspect AI 0.3.278, 0.3.285 and 0.3.295.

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
