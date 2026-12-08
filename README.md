# harbor-sandbox-agent-proxy

`harbor-sandbox-agent-proxy` is a public [Harbor](https://github.com/harbor-framework/harbor)
extension for running an agent inside a Harbor sandbox with no model API key in the
sandbox: the agent's model calls are relayed through a host-side process that holds
the key. It provides:

- `RelayAgent` and `RelayEnvironment` import-path wrappers for a Harbor job;
- a sandbox-side model proxy that uses Inspect AI's existing bridge interfaces;
- a `sandbox-agent-proxy` Harbor observer plugin, which records a redacted
  per-trial outcome at `sandbox-agent-proxy/outcome.json`; and
- an optional per-trial token budget for the agent's model calls, which can also run
  as a shadow that only records where it would have applied.

Everything a host decides is implemented by subclassing `RelayEnvironment`. The
package supplies defaults that work for a plain `harbor run`, so it has no dependency
on a particular host.

The package supports `inspect-ai>=0.3.278`. It centralizes every private Inspect
import in `_inspect_compat.py`; a moved private name raises an import error that names
the incompatible symbol. It supports `harbor>=0.23.0,<0.29`. Harbor 0.25 moved and
reshaped its model-connection declarations; `_harbor_compat.py` reads both shapes, so
the rest of the package sees one. It is tested with Inspect AI 0.3.278, 0.3.285 and
0.3.295, and with Harbor 0.23.0, 0.24.0, 0.25.0, 0.26.0, 0.27.0 and 0.28.0. It requires
pydantic 2.13 or later: `RelayCall` leaves each detail field out of its serialization
while the field holds its default, with pydantic's `Field(exclude_if=...)`.

## Install

```bash
uv add 'harbor-sandbox-agent-proxy[harbor,providers]'
```

## Hosting the relay

Configure both wrappers with the same JSON `relay` object. Its values are data only:
the host names the wrapper classes with import paths, but does not pass
`module:attribute` collaborators. Use the package's `RelayEnvironment` for the
default host, or name a subclass that overrides the host seam:

```json
{
  "agents": [
    {
      "import_path": "harbor_sandbox_agent_proxy.agent:RelayAgent",
      "kwargs": {
        "agent": {"import_path": "my_package.agent:MyAgent"},
        "relay": {"declared_models": ["anthropic/claude-sonnet-4-5"]}
      }
    }
  ],
  "environment": {
    "import_path": "my_package.host:MyRelayEnvironment",
    "kwargs": {
      "environment": {
        "import_path": "harbor.environments.docker.docker:DockerEnvironment"
      },
      "relay": {"declared_models": ["anthropic/claude-sonnet-4-5"]}
    }
  }
}
```

`record` chooses what the relay keeps. With `"full"` (the default), it retains recorded
call payloads and Inspect events for the outcome and the verifier's conversation. With `"usage"` it
keeps neither: the outcome's `calls` and `events` stay empty, so outcome.json holds no
request or response, and the verifier's conversation is refused. The event sink still
receives each model event as it happens. Each model call the relay records, and each
bridged tool call refused outside the agent's turn, appends one line of usage metadata
to `sandbox-agent-proxy/usage.jsonl`:

* A model call's line holds `call_id` and `call_id_source` (`header` when the call's
  `x-bet-eval-call-id` upstream header, which a host's route can set, is a token of at
  most 128 letters, digits, `-`, `_`, `.` or `:`; else `generated`), `dialect`,
  `trial`, `phase`, `ts_request`, `ts_response`, `model` (null unless a declaration
  names it), `status`, `refused`, the four token counts `input_tokens`,
  `output_tokens`, `cache_write_tokens` and `cache_read_tokens`, and `request_bytes`,
  `response_bytes` and `recorded_bytes`. A count the provider did not report as a
  non-negative integer is null, and so is every count of a call with no usable usage.
* A refused tool call's line holds `call_id`, `call_id_source`, `trial`, `phase`,
  `kind` (`tool_refused`), `tool` (null unless a bridged server serves it) and
  `refused`.
* `refused` is null or one of the closed codes `unauthenticated`,
  `model_not_declared`, `call_cap`, `recorded_bytes_cap`, `request_too_large`,
  `request_rejected` and `tool_outside_agent_phase`. A refusal the relay makes itself
  is matched on its whole reason, so the model a caller names never selects another
  code.

No line holds a request, a response, a message or a tool's arguments. Every string value
has each protected value replaced with `[REDACTED]` before the line is written.

The relay retries a transient upstream failure until a call has made `max_attempts`
attempts (4 by default, at most 100; 1 gives the agent every answer, a retryable one
too). Each forwarded call records the response headers that `recorded_response_headers`
names (none by default), also when a transport error cuts the response after it opened,
streamed or not. Naming `retry-after` also ends the message of an error answer that
carried one with `(retry-after: "<value>")`, the header's value as a JSON string, so
the agent's own client can wait as the upstream asked; a transport failure's message
never ends so.
`usage_detail` (false by default) makes each call record a transport failure's class,
the upstream's id for its answer, and the declared model its route matched when the
host's route names it (`Route.caller_model`; the default route names none). It also
makes each model call's usage line carry seven more keys: `caller_model`,
`upstream_model`, `response_headers`, `stop_reason`, `stop_category`,
`transport_failure` and `response_id`; a refused tool call's line keeps its own keys.
Under it, a Messages stream that fails after it started (an error event, no
`message_stop`, a malformed event or a transport error) keeps its `message_start` id,
and its record keeps, beside the error, the last input and cache counts and the last
stop the stream reported. An event that leaves one out does not erase it; one that
sends it as null makes it unknown. Its usage line writes those counts and that stop,
and `output_tokens` as null: no failed stream gives a final output count. With none of
these set, they change no record and no usage line.

`RelayEnvironment` defines four methods a host can override:

* `route(call)` selects the permitted call's `Route`. The default matches a declared
  model, reads `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or the first available Google
  key (`GOOGLE_API_KEY`, `GEMINI_API_KEY`, or `GOOGLE_GENERATIVE_AI_API_KEY`), and
  forwards to the first configured provider base URL
  (`ANTHROPIC_BASE_URL` or `ANTHROPIC_API_BASE`; `OPENAI_BASE_URL` or
  `OPENAI_API_BASE`; or `GOOGLE_BASE_URL`, `GEMINI_API_BASE` or
  `GOOGLE_GEMINI_BASE_URL`) or its public endpoint. It raises `RouteRefused` for a
  model that is not declared and `RuntimeError` when its provider has no host key. A
  host may raise `RouteRefused` to deny a call; other route errors propagate. A host
  that sends another model name upstream than the declared one sets
  `Route.caller_model` to the declared model it matched, so, under `usage_detail`, the
  call's record keeps both names.
* `protected_values()` returns values that must neither enter the sandbox nor appear
  in records. The default returns the configured default-route keys.
* `open_event_sink(trial)` opens the destination for the trial's Inspect events. The
  default writes the redacted JSON outcome at
  `sandbox-agent-proxy/outcome.json`; sink I/O failures propagate.
* `bridged_tool_servers()` returns task-local MCP servers. The default reads
  `[metadata.sandbox_agent_proxy].bridged_mcp_servers` from the task's `task.toml`;
  malformed TOML or metadata raises `ValueError`.

The environment instance holds all per-trial state. `caller_keys` receives each
installed agent's minted caller key before setup and before each run phase, then retains
every key the relay creates; `outcome` is its `RelayOutcome`. A custom event sink can
read both when it closes the outcome. Inspect event metadata is stored under the
`sandbox_agent_proxy` key.

`RelayOutcome.terminal_receipts` is an empty-by-default tuple of frozen
`RecordedByteCapReceipt` records. The relay keeps one receipt per phase on the first
recorded-byte-cap refusal, even when no more call payloads can be recorded. Each
receipt contains only `kind` (`relay_recorded_cap`), `phase` (`agent` or `verifier`),
`time` (UTC Unix seconds as a float), `recorded_bytes`, and `cap`. A request that
cannot fit the remaining recording allowance also produces a receipt when the
recorded total is below the cap. The default JSON sink writes these same fields
under `terminal_receipts`, separately from call payloads. Receipts do not change
which calls are forwarded, any cap, or payload recording; other refusals do not
produce recorded-byte-cap receipts. Hosts using `relay_methods` directly can
receive them through its optional synchronous `record_terminal_receipt` callback.

```toml
[metadata.sandbox_agent_proxy]
bridged_mcp_servers = [
  { name = "task-tools", command = "python3", args = ["/opt/tools.py"] }
]
```

An agent whose own loop runs on the host constructs its model client before Harbor
creates the environment. Its `api_base` is therefore the job composer’s responsibility
to set; the package does not derive it from the relay.

Run Harbor with the observer plugin:

```bash
harbor run --config job.json --yes --plugin sandbox-agent-proxy
```

The included e2e suite drives this command against Harbor's Docker environment and
checks the recorded outcome.

## Per-trial token budget

`token_budget` is an optional limit on the tokens the agent's model calls may use in one
trial. Set the same object in both wrappers' `relay` config (the agent does not open its
relay when the two differ); with no `token_budget`, nothing is accounted and nothing
changes.

```json
"token_budget": {
  "limit": 10000000,
  "rule": "harbor-growth/1",
  "overshoot": "none",
  "unknown_usage": "stop",
  "enforce": true,
  "hsap_commit": "<the package commit the trial runs>",
  "output_ceiling": {"claude-sonnet-4-5": 64000},
  "profiles": {
    "claude-sonnet-4-5": {
      "id": "anthropic-messages/claude-sonnet-4-5/text",
      "credit": "none",
      "bound_source": "<the provider contract that bounds input and output>",
      "bound_version": "<its version>",
      "route_injected_tokens_max": 0,
      "route_bound_source": "<the gateway configuration that bounds what it adds>",
      "route_bound_version": "<its version>"
    }
  }
}
```

`output_ceiling` and `profiles` name every declared model, without its provider prefix; a
host whose route sends another name upstream is accounted under the declared model its
`Route.caller_model` names. A profile's bounds are trusted configuration: the limit holds
only as far as they hold for the routed model and gateway.

**How a call is charged.** Before each upstream attempt, the budget reserves its whole
request: every byte of the forwarded JSON counts as one input token, plus the profile's
`route_injected_tokens_max`, and the request's output limit counts as output (`n` and
Gemini's `candidateCount` multiply it, up to `max_branches`; a thinking budget needs a
`thinking_ceiling`). A request with no output limit is refused unless
`inject_output_limit` sets it to the model's ceiling. The attempt is sent only while the
tokens spent, the reservations of attempts in flight and its own fit the limit. Once it
ends, it is charged the prompt, output and server-side iteration tokens the provider
reported; a count the provider did not report is charged at its reservation, and an
attempt that never reached the provider, or got one of `zero_charge_statuses` with no
usage, is charged nothing. With `"credit": "eligible"` (which needs `credit_evidence`), a
prompt prefix measured for an earlier request of the same conversation is not charged
again; with `"none"`, every prompt is charged in full. Charges commit in the order the
attempts were admitted. The verifier's calls are measured but never charged.

**When the limit is reached.** Once the committed spend reaches `limit`, every later agent
call is refused before it is sent. A request that cannot fit is refused at once when
nothing is in flight, and otherwise waits up to `wait_seconds` (900 by default) for
in-flight attempts to settle. `"overshoot": "one_call"` admits one request that crosses
the limit when nothing is in flight. With `"unknown_usage": "stop"`, an attempt whose
usage is not fully reported also stops admission, and a measured count above its
reservation always does. A refused call gets a provider error, status 400 (429 after a
wait times out), whose message ends with ` [hsap-budget-code:<code>]`; the agent's client
sees it as an ordinary API error. Request shapes whose cost cannot be bounded in advance
(images, files, audio, a server-held conversation such as `previous_response_id` or
`store: true`, or an envelope key the budget does not know) are refused the same way
before confinement. The codes are `token_budget`, `token_budget_insufficient`,
`token_budget_wait`, `budget_closed`, `usage_unknown`, `unsupported_input`,
`unsupported_model_profile`, `output_limit_required`, `invalid_request_value`,
`invalid_reservation`, `reservation_too_large`, `unbounded_thinking` and
`bound_violated`; usage.jsonl's `refused` uses the same codes.

**What it records.** An enforcing budget appends every admission, settlement, commit and
refusal to `sandbox-agent-proxy/budget.jsonl`, fsynced before the call goes on, keeps a
snapshot in `budget.json`, and holds `budget.lock` while it writes. The journal, not the
snapshot, is the record: `harbor_sandbox_agent_proxy.budget.read_budget(trial_dir)`
replays and checks it, and `classify_ending` sorts a finished trial into a natural
ending, a budget ending (a durable refusal whose message is in the agent's terminal
error), an accounting-censored result or a harness failure, keeping the grade in every
case. The outcome and each call's record carry a `budget` object, and so does each usage
line. The journal and snapshot count toward `max_recorded_bytes`.

**Shadow mode.** With `"enforce": false`, the budget only observes: every call is
forwarded, answered and recorded exactly as with no budget, and nothing is refused. Each
call the enforcing budget would have refused, and each accounting or storage failure,
becomes a `would_refuse` event in `sandbox-agent-proxy/budget-shadow.jsonl`, beside a
`usage` event per attempt with its measured counts and reservation. Its policy may be
invalid, which it reports the same way. One background thread writes these files behind
a queue of 256 operations, so storage never delays a call; a full queue drops an
observation, never a call. After the proxy stops, the trial waits at most one second for
the writer, and a final `observation_status` event reports dropped observations, errors
and a timeout: coverage is complete only when it says so. Shadow files do not count
toward `max_recorded_bytes`.

A task can require an enforcing budget with an exact limit; the environment then refuses
to start without one, with a shadow, or with another limit:

```toml
[metadata.sandbox_agent_proxy]
token_budget_required = true
token_budget_limit = 10000000
```

`tests/budget_replay.py` recomputes a trial's charges offline from an export of its
requests and the journal's committed charges, independently of the budget's code.

## Development

```bash
uv sync --all-extras --group dev
uv run pytest -n 4 -q
uv run pytest tests/e2e --e2e -m e2e -n 2 --durations=0
```
