# Changelog

## Unreleased

- An optional `token_budget` in the relay config limits the tokens the agent's model calls may use in one trial (rule `harbor-growth/1`). No budget is set by default, and without one nothing changes.
  - Before each upstream attempt the whole request is reserved: every forwarded JSON byte as an input token, plus the route's declared injection bound, and the request's output limit as output. An attempt is sent only while the spend, the in-flight reservations and its own fit the limit.
  - Each attempt is charged the prompt, output and iteration tokens the provider reported, less a measured prompt prefix when its profile allows credit; an unreported count is charged at its reservation. Charges commit in admission order. The verifier's calls are measured but never charged.
  - Once the limit is reached, or a request cannot fit, later agent calls are refused with a provider error whose message ends with ` [hsap-budget-code:<code>]`. Request shapes whose cost cannot be bounded (images, files, audio, server-held conversation state) are refused the same way. usage.jsonl's `refused` lists the budget's codes too.
  - Every admission, settlement and commit is fsynced to `sandbox-agent-proxy/budget.jsonl`. `budget.read_budget` replays the journal, and `budget.classify_ending` classifies a finished trial while keeping its grade. The journal and snapshot count toward `max_recorded_bytes`.
  - `"enforce": false` is a shadow: calls are forwarded and recorded exactly as with no budget, and each call it would have refused is a `would_refuse` event in `sandbox-agent-proxy/budget-shadow.jsonl`. A background writer behind a bounded queue keeps storage off the request path.
  - A task's `[metadata.sandbox_agent_proxy]` can require an enforcing budget with an exact limit (`token_budget_required`, `token_budget_limit`).

## 0.2.0

- `record` (default `full`) chooses what the relay keeps. No earlier release had usage mode.
  - `full` retains recorded call payloads and Inspect events for outcome.json and the verifier's conversation.
  - `usage` leaves the outcome's `calls` and `events` empty. outcome.json holds no request or response payload. The verifier's conversation is refused, and `refusal_reason` states why. The event sink receives each model event as it happens.
  - Each recorded model call and each bridged tool call refused outside the agent's turn appends usage metadata to `sandbox-agent-proxy/usage.jsonl`.
  - A model row holds `call_id`, `call_id_source`, `dialect`, `trial`, `phase`, `ts_request`, `ts_response`, `model`, `status`, and `refused`. It also holds `input_tokens`, `output_tokens`, `cache_write_tokens`, `cache_read_tokens`, `request_bytes`, `response_bytes`, and `recorded_bytes`. An undeclared model or unavailable token count is null.
  - A host-supplied `x-bet-eval-call-id` is used when it is a token of at most 128 letters, digits, `-`, `_`, `.` or `:`. Its source is `header`. Otherwise a new id has source `generated`.
  - A refused tool row holds `call_id`, `call_id_source`, `trial`, `phase`, `kind` (`tool_refused`), `tool`, and `refused`. The tool is null unless a bridged server serves it.
  - `refused` is null or a closed code: `unauthenticated`, `model_not_declared`, `call_cap`, `recorded_bytes_cap`, `request_too_large`, `request_rejected`, or `tool_outside_agent_phase`.
    Owned refusal reasons are matched whole, so caller text inside a model-declaration reason cannot select another code.
    The complete phase and endpoint model-declaration forms map to `model_not_declared`.
    An unrecognized host-policy reason maps to `request_rejected`, even when it names a declared model.
  - No row holds a request, response, message, or tool arguments. Each protected string value is redacted before serialization.
- The package now requires pydantic 2.13 or later (before, any pydantic 2): `RelayCall` leaves `caller_model`, `response_headers`, `transport_failure` and `response_id` out of its serialization while each holds its default, with pydantic's `Field(exclude_if=...)`.
- `max_attempts` (default 4, as before; at most 100) bounds the upstream attempts of one call; 1 gives the caller every answer, a retryable one too. The backoff between attempts stops doubling at its 20 s cap, so no attempt count overflows it.
- `recorded_response_headers` (default none) names the response headers each forwarded call records (`RelayCall.response_headers`, so outcome.json and a usage line's `recorded_bytes`), also when a transport error cuts the response after it opened, streamed or not. Naming `retry-after` also ends an error answer's message with `(retry-after: "<value>")`; a transport failure's message never ends so, and its wait before the next attempt ignores any `retry-after` on the response it cut.
- `usage_detail` (default false) records each call's detail and writes it in each model call's usage line: `caller_model`, `upstream_model`, `response_headers`, `stop_reason`, `stop_category`, `transport_failure` and `response_id`. With `usage_detail` false and no response header named, a model call's usage line holds only the keys the `record` entry lists.
- `Route.caller_model` names the declared model a host matched, so a host that sends another name upstream keeps both: under `usage_detail`, `RelayCall.caller_model` and the usage line's `caller_model` and `upstream_model`, beside `model`, which keeps its filter.
- Under `usage_detail`, a 502 or 504 the relay makes of a transport failure names its class, `connect_failure`, `read_timeout` or `other` (`RelayCall.transport_failure` and the usage line's `transport_failure`).
- Under `usage_detail`, the usage line names a Messages answer's `stop_reason` and `stop_details.category` (`stop_reason`, `stop_category`).
- Under `usage_detail`, each call keeps the upstream's id for its answer (`RelayCall.response_id` and the usage line's `response_id`): a Messages stream's `message_start` id, kept when the stream ends in an error event (the gateway's cut), fails to assemble or meets a transport error after it opened, else a 2xx answer's `id`.
- Under `usage_detail`, a Messages stream that fails after it started (an error event, no `message_stop`, a malformed event or a transport error) keeps in its record's `response`, beside the error, the last `usage` input and cache counts and the last `stop_reason` and `stop_details` it reported, never its output count, which no failed stream makes final. An event that leaves a field out does not erase it; one that sends it as null makes it unknown, and an unknown field is left out. Its usage line writes those counts and that stop, and `output_tokens` as null. The caller's error and the default record are as before.
- With none of `max_attempts`, `recorded_response_headers` and `usage_detail` set, every call is retried as before, and each call's record serializes to the same bytes as before: `RelayCall` leaves each new field out while it holds its default. The outcome changes only as the entries below say: it gains `terminal_receipts` and the `unconverted_calls` count, and a call whose request or response does not convert is recorded and counted as they say.
- Keeps one payload-free terminal receipt per phase when the recorded-byte cap refuses a call, including when payload recording is exhausted, and includes it in the JSON outcome.
- Records a Responses call whose input holds the `configuration_update` item that Codex 0.173.0 sends, by leaving that item out of the event's converted messages, and records a request that holds an item Inspect's request converter rejects as an errored event. Before, either failed the record, and the handler raised instead of returning the gateway's answer; now the agent gets the answer. The event of an answered call whose request or response does not convert keeps the first 500 characters of the converter's message, and its relay metadata names the error's type (`conversion_error_type`). Such a call, in either phase, counts in the new `unconverted_calls` count instead of `failed_calls`, and in the agent's phase it refuses the verifier's conversation: `refusal_reason` names the call (its method, its index in the outcome's `calls` and the error's type), not the converter's message.
- Each CI `unit` job now runs every step after the install with the Inspect AI and Harbor versions that its matrix entry names. Before, the later `uv run` steps synced the environment back to the versions in `uv.lock`. The job now sets `UV_NO_SYNC` and prints both versions after the install and before the last pytest step.
- The `providers` extra now requires anthropic 2.0.0, google-genai 3.3.0 and openai 3.4.0 or later. These are the minimum versions that Inspect AI 0.3.295 checks before it converts a call. With an older SDK, Inspect raises `PrerequisiteError` instead of converting the call.
- With Inspect AI 0.3.295, a Responses request that holds an `item_reference` item is now recorded as an errored event. This is the same as with 0.3.278 and 0.3.285. Inspect 0.3.295 raises `BridgePolicyError` for that item instead of `RuntimeError`. The record did not catch `BridgePolicyError`, so the record failed. The handler then raised instead of returning the gateway's answer. Now the agent gets the answer, `conversion_error_type` names the type that Inspect raised, and the call counts in `unconverted_calls`.
- With `record` set to `usage`, an answered call whose request or response does not convert counts in `unconverted_calls`, not in `failed_calls`, as in full mode, and its usage line keeps the token counts its answer reported.
- The package is tested with Inspect AI 0.3.278, 0.3.285 and 0.3.295.
- The `harbor` extra now allows Harbor 0.23.0 through 0.28.x (`harbor>=0.23.0,<0.29`; before, `<0.25`). Harbor 0.25 replaced `harbor.agents.model_connection` with `harbor.agents.agent_auth_resolution`, which names each variable list `*_candidate_names`, holds an agent's own names in its spec's `agent_provider_access`, and files Google under `gemini`. The new `_harbor_compat.py` reads both shapes; with Harbor 0.25 and later, the package's import failed before.
- With Harbor 0.25 and later, the sandbox also receives each variable those releases add to an agent's or provider's declaration, pointed at the relay: an Anthropic agent gets `ANTHROPIC_API_BASE`, Codex gets `CODEX_API_KEY`, a Google agent gets `GEMINI_API_BASE`, and the verifier gets `ANTHROPIC_API_BASE`, `GEMINI_API_BASE` and, from Harbor 0.27, `GOOGLE_GEMINI_BASE_URL`.
- The default route also reads `ANTHROPIC_API_BASE` for Anthropic and `GEMINI_API_BASE` and `GOOGLE_GEMINI_BASE_URL` for Google, after `ANTHROPIC_BASE_URL` and `GOOGLE_BASE_URL`, in Harbor's order. Harbor's provider table lists the first two from 0.25 and `GOOGLE_GEMINI_BASE_URL` from 0.27.
- With Harbor 0.25 and later, `RelayEnvironment` finds the trial agent directory among the `auto_mounts` Harbor passes, so it builds the trial's own environment and still refuses a separate verifier environment, whose mounts bind only the verifier directory.
- `RelayEnvironment` now also removes from every exec, service exec and startup environment each API-key and base-URL variable that the installed Harbor declares for Anthropic, OpenAI or Google, or for its own Claude Code, Codex and Gemini CLI agents, unless the relay's current phase sets it. Before, a caller's `GOOGLE_BASE_URL` reached the sandbox unchanged; with Harbor 0.25 and later the removal also covers `ANTHROPIC_API_BASE`, `GEMINI_API_BASE` and `CODEX_API_KEY`. `MANAGED_PROVIDER_VARIABLES` keeps its fixed names and adds the names Harbor declares, so it follows Harbor's tables.
- With Harbor 0.25 and later, Harbor resolves a model name's provider with LiteLLM, which does not read `google/` as Google. An installed agent that declares no default provider and names a `google/<model>` model therefore resolves to no provider, and the relay refuses it. Name such a model `gemini/<model>`, which every supported Harbor resolves to Google. Harbor 0.23 and 0.24 resolve both forms to Google.
- The e2e Messages agent declares only its default provider, `anthropic`; its connection variables are the same.
- CI runs the `unit` and `docker` jobs with Harbor 0.23.0, 0.24.0, 0.25.0, 0.26.0, 0.27.0 and 0.28.0.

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
