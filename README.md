# harbor-sandbox-agent-proxy

`harbor-sandbox-agent-proxy` is a public [Harbor](https://github.com/harbor-framework/harbor)
extension for running an agent inside a Harbor sandbox with no model API key in the
sandbox: the agent's model calls are relayed through a host-side process that holds
the key. It provides:

- `RelayAgent` and `RelayEnvironment` import-path wrappers for a Harbor job;
- a sandbox-side model proxy that uses Inspect AI's existing bridge interfaces; and
- a `sandbox-agent-proxy` Harbor observer plugin, which records a redacted
  per-trial outcome at `sandbox-agent-proxy/outcome.json`.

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
receives each event as it happens, pending and completed (see [Event sink](#event-sink)).
Each model call the relay records, and each
bridged tool call refused outside the agent's turn, appends one line of usage metadata
to `sandbox-agent-proxy/usage.jsonl`:

* A model call's line holds `call_id` and `call_id_source` (`header` when the call's
  `x-bet-eval-call-id` upstream header, which a host's route can set, is a token of at
  most 128 letters, digits, `-`, `_`, `.` or `:`; else `generated`, and the id is the
  call's uuid, which its model events carry), `dialect`,
  `trial`, `phase`, `ts_request`, `ts_response`, `model` (null unless a declaration
  names it), `status`, `refused`, the four token counts `input_tokens`,
  `output_tokens`, `cache_write_tokens` and `cache_read_tokens`, and `request_bytes`,
  `response_bytes` and `recorded_bytes`. A count the provider did not report as a
  non-negative integer is null, and so is every count of a call with no usable usage.
* A refused tool call's line holds `call_id` (its event's uuid), `call_id_source`, `trial`, `phase`,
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
* `open_event_sink(trial)` opens the destination for the trial's Inspect events
  ([Event sink](#event-sink)). The default writes the redacted JSON outcome at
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

## Event sink

An `EventSink` receives one trial's Inspect events as they happen, and its outcome once
the trial ends. It has three async methods:

* `started(event)` receives a pending event (`pending` true) when the work it stands for
  begins.
* `record(event)` receives each completed event. One that completes a pending event has
  the same `uuid` and replaces it. A later `record` with the same `uuid` supersedes an
  earlier completed one: the end of the agent's turn completes what it left running as
  an error, and a call or tool that finishes after all completes it again, always after
  that error. An event that had no pending one arrives here alone.
* `close(outcome)` receives the trial's `RelayOutcome`, once. Every pending event has
  been completed by then, and the outcome's `events` hold each event's last revision,
  where its first one was.

A sink must not call back into the relay from these methods: the relay writes the errors
a turn or the trial ends with while holding a lock that its `record`, `close` and
`end_agent_phase` wait for.

A failure in `started` or `record` propagates to the relay, which keeps the first one as
the outcome's `record_error`; in the agent's turn it fails the trial. Both record modes
send every event to the sink; `usage` mode keeps none in the outcome. The default
`JsonOutcomeSink` ignores pending events and writes the completed ones, redacted, in
outcome.json.

Each model call the relay forwards reaches `started` as a pending `ModelEvent` before the
gateway sees it: the request's input, tools, tool choice and config, empty `choices` and
no `call`. Its completed `ModelEvent` has the same `uuid`, which is also the call's
`RelayCall.uuid`, and names the call's `retries` (`RelayCall.attempts` less one). A call
refused before forwarding (a wrong key, an undeclared model, a cap) is never started: its
errored event arrives alone, as does the errored event of a call whose request does not
convert. A started call that gets no answer is completed as an errored event as soon as
that is known, and counted in the outcome's `unanswered_calls`: its `error` says its
handler raised or was cancelled, that the agent's turn ended with it in flight, or that
the trial ended. An agent call the end of its turn completed that is answered after all
is completed again by its answer, under the same uuid, and no longer counted.

Each tool call an answered agent call proposes reaches `started` as a pending
`ToolEvent` (the call's id, function and arguments) when that call is recorded, timed
where it ended. The agent's next request that carries the call's result completes it,
as that request starts, with the result, the tool message's error and the time the
agent took (`working_time`). A bridged tool the agent calls in its turn is a pending
`ToolEvent` while it runs, completed with its result, or an `unknown` error when it
raises or a `cancelled` one when it is cancelled, and the time it ran; its relay
metadata names the phase and the bridged server. When an answered call proposed
that served call (under a name the tool is known by, with the same arguments), the
served call completes the proposal's event, so the tool call is one event under the
proposal's id. A bridged tool refused outside the agent's turn is one completed event
with a `permission` error. A proposed call no request answers, and a tool still running,
when the agent's turn ends are completed as errors then; a tool that returns later
completes its event again with its result. The verifier's own tool calls are not
tracked.

Each command Harbor runs in the sandbox through `RelayEnvironment.exec`, and each file
it moves with `upload_file` or `download_file`, is a pending `SandboxEvent` (`exec` with
the command and its cwd, user and timeout, never its environment; `write_file` or
`read_file` with the path, never the content), completed with the exit code and output,
or with the error and, for a command, the exit code -1 when it raises or is cancelled.
Every protected value and caller key is redacted from the command, the path and the
whole of stderr and stdout, and only then is each kept to its first and last 2,000
characters. The relay's own staging and proxy work is not recorded. In full mode the
outcome's `events` also hold the trial's sandbox events, ordered by start.

A host that builds the handlers itself with `relay_methods` passes `started` to receive
a `RelayCallStarted` for each call before its request is sent, with the uuid its
`RelayCall` later carries, and `abandoned` to receive a started call whose handler
raised or was cancelled before its record, with that error.

## Development

```bash
uv sync --all-extras --group dev
uv run pytest -n 4 -q
uv run pytest tests/e2e --e2e -m e2e -n 2 --durations=0
```
