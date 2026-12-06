# Changelog

## Unreleased

- `max_attempts` (default 4, as before; at most 100) bounds the upstream attempts of one call; 1 gives the caller every answer, a retryable one too. The backoff between attempts stops doubling at its 20 s cap, so no attempt count overflows it.
- `recorded_response_headers` (default none) names the response headers each forwarded call records (`RelayCall.response_headers`, so outcome.json and a usage line's `recorded_bytes`), also when a transport error cuts the response after it opened, streamed or not. Naming `retry-after` also ends an error answer's message with `(retry-after: "<value>")`; a transport failure's message never ends so, and its wait before the next attempt ignores any `retry-after` on the response it cut.
- `usage_detail` (default false) records each call's detail and writes it in each model call's usage line: `caller_model`, `upstream_model`, `response_headers`, `stop_reason`, `stop_category`, `transport_failure` and `response_id`. With `usage_detail` false and no response header named, the usage line keeps its keys, values and bytes.
- `Route.caller_model` names the declared model a host matched, so a host that sends another name upstream keeps both: under `usage_detail`, `RelayCall.caller_model` and the usage line's `caller_model` and `upstream_model`, beside `model`, which keeps its filter.
- Under `usage_detail`, a 502 or 504 the relay makes of a transport failure names its class, `connect_failure`, `read_timeout` or `other` (`RelayCall.transport_failure` and the usage line's `transport_failure`).
- Under `usage_detail`, the usage line names a Messages answer's `stop_reason` and `stop_details.category` (`stop_reason`, `stop_category`).
- Under `usage_detail`, each call keeps the upstream's id for its answer (`RelayCall.response_id` and the usage line's `response_id`): a Messages stream's `message_start` id, kept when the stream ends in an error event (the gateway's cut), fails to assemble or meets a transport error after it opened, else a 2xx answer's `id`.
- Under `usage_detail`, a Messages stream that fails after it started (an error event, no `message_stop`, a malformed event or a transport error) keeps in its record's `response`, beside the error, the last `usage` input and cache counts and the last `stop_reason` and `stop_details` it reported, never its output count, which no failed stream makes final. An event that leaves a field out does not erase it; one that sends it as null makes it unknown, and an unknown field is left out. Its usage line writes those counts and that stop, and `output_tokens` as null. The caller's error and the default record are as before.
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
