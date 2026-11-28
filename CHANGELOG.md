# Changelog

## Unreleased

- `max_attempts` (default 4, as before) bounds the upstream attempts of one call; 1 gives the caller every answer, a retryable one too.
- `recorded_response_headers` (default none) names the response headers each forwarded call records (`RelayCall.response_headers`). Naming `retry-after` also ends an error answer's message with `(retry-after: "<value>")`.
- `usage_detail` (default false) records each call's detail and writes it in its usage line: `caller_model`, `upstream_model`, `response_headers`, `stop_reason`, `stop_category`, `transport_failure` and `response_id`. Without it the usage line keeps its keys, values and bytes.
- `Route.caller_model` names the declared model a host matched, so a host that sends another name upstream keeps both: under `usage_detail`, `RelayCall.caller_model` and the usage line's `caller_model` and `upstream_model`, beside `model`, which keeps its filter.
- Under `usage_detail`, a 502 or 504 the relay makes of a transport failure names its class, `connect_failure`, `read_timeout` or `other` (`RelayCall.transport_failure` and the usage line's `transport_failure`).
- Under `usage_detail`, the usage line names a Messages answer's `stop_reason` and `stop_details.category` (`stop_reason`, `stop_category`).
- Under `usage_detail`, each call keeps the upstream's id for its answer (`RelayCall.response_id` and the usage line's `response_id`): a Messages stream's `message_start` id, kept when the gateway then cuts the stream, else a 2xx answer's `id`.
- With none of the new settings, every call is retried and recorded as before, byte for byte.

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
