"""A bridged task tool is served only in the agent's turn."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import types
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import anyio
import httpx
import inspect_ai.agent
import inspect_ai.event
import inspect_ai.tool
import pydantic
import pytest
from harbor.environments.base import BaseEnvironment

from harbor_sandbox_agent_proxy import trial_relay
from harbor_sandbox_agent_proxy._inspect_compat import (
    SandboxAgentBridge,
    call_tool,
    list_tools,
)
from harbor_sandbox_agent_proxy.config import RelayConfig
from harbor_sandbox_agent_proxy.connection import AgentConnection
from harbor_sandbox_agent_proxy.model_events import RELAY_METADATA_KEY
from harbor_sandbox_agent_proxy.outcome import EventSink, RelayOutcome, TrialIdentity
from harbor_sandbox_agent_proxy.proxy import _register_bridged_tool_specs
from harbor_sandbox_agent_proxy.relay import RelayCall, relay_methods
from harbor_sandbox_agent_proxy.routing import (
    ModelCall,
    Route,
    auth_headers,
    match_declared,
)
from harbor_sandbox_agent_proxy.task_metadata import BridgedMcpServer
from harbor_sandbox_agent_proxy.trial_relay import TrialRelay, phase_guarded_tool

_SERVER = "task-tools"
_TOOL = "ping"
_ARGUMENTS: dict[str, pydantic.JsonValue] = {"text": "hello"}
_REFUSAL_METADATA = {
    RELAY_METADATA_KEY: {
        "phase": "verifier",
        "server": _SERVER,
        "refused": "outside the agent's turn",
    }
}


def _settings(**overrides: object) -> RelayConfig:
    return RelayConfig.model_validate(
        {
            "declared_models": ["anthropic/claude-test"],
            "max_request_bytes": 1024,
            "max_calls": 10,
            **overrides,
        }
    )


@inspect_ai.tool.tool
def ping(ran: list[str]) -> inspect_ai.tool.Tool:
    async def execute(text: str) -> str:
        """Answer a ping from the task's own server, echoing ``text``.

        Args:
            text: The text to echo back.
        """
        ran.append(text)
        return f"pong: {text}"

    return execute


class _Sink(EventSink):
    def __init__(self) -> None:
        self.pending: list[inspect_ai.event.Event] = []
        self.events: list[inspect_ai.event.Event] = []
        self.outcome: RelayOutcome | None = None

    async def started(self, event: inspect_ai.event.Event) -> None:
        self.pending.append(event)

    async def record(self, event: inspect_ai.event.Event) -> None:
        self.events.append(event)

    async def close(self, outcome: RelayOutcome) -> None:
        self.outcome = outcome


_CONNECTION = AgentConnection(
    "anthropic",
    ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
    ("ANTHROPIC_BASE_URL",),
)


async def _route(call: ModelCall) -> Route:
    return Route(
        "https://upstream.test",
        auth_headers(call.api, "host-key"),
        match_declared(call),
    )


def _bridge(specs: Sequence[inspect_ai.agent.BridgedToolsSpec]) -> SandboxAgentBridge:
    bridge = SandboxAgentBridge(
        state=inspect_ai.agent.AgentState(messages=[]),
        filter=None,
        retry_refusals=None,
        compaction=None,
        port=13131,
        model=None,
    )
    _register_bridged_tool_specs(bridge, specs, 13131)
    return bridge


def _grant(
    bridge: SandboxAgentBridge, arguments: dict[str, pydantic.JsonValue]
) -> None:
    served = inspect_ai.tool.ToolDef(bridge.bridged_tools[_SERVER][_TOOL])
    declared = f"mcp__{_SERVER}__{_TOOL}"
    bridge.register_tool_execution_grants(
        [
            inspect_ai.tool.ToolCall(
                id=f"call-{uuid4().hex}", function=declared, arguments=dict(arguments)
            )
        ],
        [
            inspect_ai.tool.ToolInfo(
                name=declared,
                description=served.description,
                parameters=served.parameters,
            )
        ],
    )


@dataclasses.dataclass
class _Harness:
    relay: TrialRelay
    bridge: SandboxAgentBridge
    sink: _Sink
    sink_events: list[inspect_ai.event.Event]
    ran: list[str]
    failures: list[Exception]
    require_proposal: bool

    async def call(self) -> pydantic.JsonValue:
        if self.require_proposal:
            _grant(self.bridge, _ARGUMENTS)
        return await call_tool(self.bridge)(_SERVER, _TOOL, dict(_ARGUMENTS))


@contextlib.asynccontextmanager
async def _opened(
    monkeypatch: pytest.MonkeyPatch,
    *,
    require_proposal: bool,
    tool: Callable[[list[str]], inspect_ai.tool.Tool] = ping,
    sink: _Sink | None = None,
) -> AsyncGenerator[_Harness]:
    """Open a trial relay whose bridged server serves ``tool`` (built with the list it
    appends each ping it runs to) through Inspect's own bridge, recording into ``sink``."""
    ran: list[str] = []
    sink = sink or _Sink()
    captured: list[Sequence[inspect_ai.agent.BridgedToolsSpec]] = []

    class ToolSource:
        async def tools(self) -> list[inspect_ai.tool.Tool]:
            return [tool(ran)]

    def server(*, name: str, command: str, args: list[str]) -> object:
        del name, command, args
        return object()

    def tools(server: object) -> ToolSource:
        del server
        return ToolSource()

    @contextlib.asynccontextmanager
    async def connection(source: object) -> AsyncGenerator[None]:
        del source
        yield

    def adapter(environment: object, **kwargs: object) -> object:
        del kwargs
        return environment

    @contextlib.contextmanager
    def bind(sandbox: object) -> Generator[object]:
        yield sandbox

    @contextlib.asynccontextmanager
    async def proxy(
        sandbox: object,
        *,
        bridged_tools: Sequence[inspect_ai.agent.BridgedToolsSpec],
        **kwargs: object,
    ) -> AsyncGenerator[object]:
        del sandbox, kwargs
        captured.append(bridged_tools)
        yield types.SimpleNamespace(port=13131)

    async def answered(sandbox: object, *, port: int) -> None:
        del sandbox, port

    monkeypatch.setattr(inspect_ai.tool, "mcp_server_sandbox", server)
    monkeypatch.setattr(inspect_ai.tool, "mcp_tools", tools)
    monkeypatch.setattr(inspect_ai.tool, "mcp_connection", connection)
    monkeypatch.setattr(trial_relay, "HarborSandboxEnvironment", adapter)
    monkeypatch.setattr(trial_relay, "bind_sandbox_environment", bind)
    monkeypatch.setattr(trial_relay, "sandbox_model_proxy", proxy)
    monkeypatch.setattr(trial_relay, "_wait_for_proxy", answered)
    relay_instance = TrialRelay(
        trial=TrialIdentity(name="example__1", directory=Path("/tmp/example__1")),
        config=_settings(),
        route=_route,
        sink=sink,
        connection=_CONNECTION,
        environment=cast(BaseEnvironment, object()),
        bridged_servers=(
            BridgedMcpServer(
                name=_SERVER,
                command="python3",
                args=["/opt/task_tools.py"],
                require_proposal=require_proposal,
            ),
        ),
    )
    await relay_instance.open_agent_phase()
    try:
        (specs,) = captured
        bridge = _bridge(specs)
        failures: list[Exception] = []
        monkeypatch.setattr(bridge, "request_fail", failures.append)
        yield _Harness(
            relay=relay_instance,
            bridge=bridge,
            sink=sink,
            sink_events=sink.events,
            ran=ran,
            failures=failures,
            require_proposal=require_proposal,
        )
    finally:
        _ = await relay_instance.close()


def _refusals(harness: _Harness) -> list[inspect_ai.event.ToolEvent]:
    """The refused calls among the trial's events: each one outside the agent's turn."""
    assert harness.sink_events == harness.relay.events
    refusals: list[inspect_ai.event.ToolEvent] = []
    for event in harness.relay.events:
        assert isinstance(event, inspect_ai.event.ToolEvent)
        if _phase(event) == "agent":
            continue  # a call served in the agent's turn
        assert event.function == _TOOL
        assert event.arguments == _ARGUMENTS
        assert event.result == ""
        assert event.pending is False
        assert event.completed is not None
        assert event.error is not None
        assert event.error.type == "permission"
        assert f"{_SERVER}/{_TOOL}" in event.error.message
        assert event.metadata == _REFUSAL_METADATA
        refusals.append(event)
    return refusals


def _phase(event: inspect_ai.event.ToolEvent) -> object:
    assert event.metadata is not None
    metadata = event.metadata[RELAY_METADATA_KEY]
    assert isinstance(metadata, dict)
    return metadata["phase"]


async def test_a_claude_code_trials_granted_call_is_refused_outside_the_agents_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _opened(monkeypatch, require_proposal=True) as harness:
        _grant(harness.bridge, _ARGUMENTS)
        await harness.relay.end_agent_phase()
        with pytest.raises(inspect_ai.tool.ToolError) as refused:
            _ = await call_tool(harness.bridge)(_SERVER, _TOOL, dict(_ARGUMENTS))

        assert f"{_SERVER}/{_TOOL}" in refused.value.message
        assert "relay phase: verifier" in refused.value.message
        assert not harness.bridge.consume_tool_execution_grant(
            _SERVER, _TOOL, dict(_ARGUMENTS)
        )
        assert harness.failures == []
        assert harness.ran == []
        (event,) = _refusals(harness)
        assert harness.relay.events == [event]
        outcome = await harness.relay.close()

    assert outcome.events == [event]
    assert outcome.counts == {
        "agent_calls": 0,
        "verifier_calls": 0,
        "failed_calls": 0,
        "refused_calls": 0,
        "unconverted_calls": 0,
        "unanswered_calls": 0,
    }


async def test_a_codex_trials_bare_call_is_served_in_the_agents_turn_and_refused_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _opened(monkeypatch, require_proposal=False) as harness:
        call = call_tool(harness.bridge)

        assert await call(_SERVER, _TOOL, dict(_ARGUMENTS)) == "pong: hello"
        assert harness.ran == ["hello"]
        # The served call is recorded, completed, as the trial's only event so far.
        [served] = harness.relay.events
        assert isinstance(served, inspect_ai.event.ToolEvent)
        assert served.result == "pong: hello" and served.error is None
        assert harness.sink_events == [served]

        await harness.relay.end_agent_phase()
        with pytest.raises(inspect_ai.tool.ToolError, match="relay phase: verifier"):
            _ = await call(_SERVER, _TOOL, dict(_ARGUMENTS))

    assert harness.ran == ["hello"]
    assert harness.failures == []
    assert len(_refusals(harness)) == 1


@pytest.mark.parametrize(
    "require_proposal", [True, False], ids=["claude-code", "codex"]
)
async def test_a_later_steps_agent_turn_is_served_between_two_refusals(
    monkeypatch: pytest.MonkeyPatch, require_proposal: bool
) -> None:
    async with _opened(monkeypatch, require_proposal=require_proposal) as harness:
        await harness.relay.end_agent_phase()
        with pytest.raises(inspect_ai.tool.ToolError):
            _ = await harness.call()

        await harness.relay.resume_agent_phase()
        assert await harness.call() == "pong: hello"

        await harness.relay.end_agent_phase()
        with pytest.raises(inspect_ai.tool.ToolError):
            _ = await harness.call()

    assert harness.ran == ["hello"]
    assert harness.failures == []
    refusals = _refusals(harness)
    assert [_phase(event) for event in refusals] == ["verifier", "verifier"]


@pytest.mark.parametrize(
    "require_proposal", [True, False], ids=["claude-code", "codex"]
)
async def test_the_judges_model_calls_are_answered_while_its_tool_calls_are_refused(
    monkeypatch: pytest.MonkeyPatch, require_proposal: bool
) -> None:
    sent: list[dict[str, Any]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"content": []})

    async def record(_call: RelayCall) -> None:
        return None

    async with (
        _opened(monkeypatch, require_proposal=require_proposal) as harness,
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client,
    ):
        await harness.relay.end_agent_phase()
        generate = relay_methods(
            harness.relay.current_policy,
            harness.relay.route,
            record=record,
            client=client,
        )["generate_anthropic"]

        answer = await generate(
            {"model": "claude-test", "messages": []},
            {"x-api-key": harness.relay.verifier_key},
        )
        with pytest.raises(inspect_ai.tool.ToolError):
            _ = await harness.call()

    assert answer == {"content": []}
    assert [body["model"] for body in sent] == ["claude-test"]
    assert harness.ran == []
    assert harness.failures == []
    assert len(_refusals(harness)) == 1


async def _never_refused(event: inspect_ai.event.ToolEvent) -> None:
    raise AssertionError(f"the agent phase refused a tool call: {event!r}")


async def _run_unrecorded(
    server: str,
    function: str,
    arguments: dict[str, pydantic.JsonValue],
    run: Callable[[], Awaitable[inspect_ai.tool.ToolResult]],
) -> inspect_ai.tool.ToolResult:
    del server, function, arguments
    return await run()


async def test_the_guard_changes_nothing_the_bridge_serves_for_the_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inner = ping([])
    guarded = phase_guarded_tool(
        inner,
        server=_SERVER,
        phase=lambda: "agent",
        refused=_never_refused,
        served=_run_unrecorded,
    )
    expected = inspect_ai.tool.ToolDef(inner)
    actual = inspect_ai.tool.ToolDef(guarded)

    assert (
        actual.name,
        actual.description,
        actual.parameters.model_dump(),
        actual.parallel,
        actual.max_output,
        actual.options,
    ) == (
        expected.name,
        expected.description,
        expected.parameters.model_dump(),
        expected.parallel,
        expected.max_output,
        expected.options,
    )
    assert actual.viewer is expected.viewer
    assert actual.model_input is expected.model_input

    unwrapped = _bridge(
        [inspect_ai.agent.BridgedToolsSpec(name=_SERVER, tools=[inner])]
    )
    async with _opened(monkeypatch, require_proposal=True) as harness:
        served = await list_tools(harness.bridge)(_SERVER)

    assert served == await list_tools(unwrapped)(_SERVER)
    assert isinstance(served, list)
    (listed,) = served
    assert isinstance(listed, dict)
    assert listed["name"] == _TOOL
    assert listed["description"] == expected.description


def _served_metadata() -> dict[str, object]:
    return {RELAY_METADATA_KEY: {"phase": "agent", "server": _SERVER}}


async def test_a_served_bridged_tool_is_pending_while_it_runs_then_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through Inspect's bridge: a tool the agent calls in its turn reaches the sink
    pending before it runs, then completed under the same uuid with its result and the
    time it ran."""
    sink = _Sink()
    seen: list[list[tuple[str, bool | None]]] = []

    @inspect_ai.tool.tool(name=_TOOL)
    def watched(ran: list[str]) -> inspect_ai.tool.Tool:
        async def execute(text: str) -> str:
            """Answer a ping, noting what the sink has seen pending.

            Args:
                text: The text to echo back.
            """
            seen.append([(event.event, event.pending) for event in sink.pending])
            ran.append(text)
            return f"pong: {text}"

        return execute

    async with _opened(
        monkeypatch, require_proposal=False, tool=watched, sink=sink
    ) as harness:
        assert await harness.call() == "pong: hello"

    assert seen == [[("tool", True)]]
    [pending] = sink.pending
    [done] = sink.events
    assert isinstance(pending, inspect_ai.event.ToolEvent)
    assert isinstance(done, inspect_ai.event.ToolEvent)
    assert (pending.function, pending.arguments) == (_TOOL, _ARGUMENTS)
    assert pending.metadata == done.metadata == _served_metadata()
    assert done.uuid == pending.uuid and done.id == pending.id
    assert done.pending is None and done.result == "pong: hello" and done.error is None
    assert done.completed is not None and done.completed >= done.timestamp
    assert done.working_time == (done.completed - done.timestamp).total_seconds()
    assert harness.relay.events == [done]


async def test_a_served_bridged_tool_that_raises_completes_with_its_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @inspect_ai.tool.tool(name=_TOOL)
    def failing(ran: list[str]) -> inspect_ai.tool.Tool:
        del ran

        async def execute(text: str) -> str:
            """Fail to answer a ping.

            Args:
                text: The text that is not echoed.
            """
            raise inspect_ai.tool.ToolError(f"cannot ping {text}")

        return execute

    async with _opened(monkeypatch, require_proposal=False, tool=failing) as harness:
        with pytest.raises(inspect_ai.tool.ToolError, match="cannot ping hello"):
            _ = await harness.call()

    [pending] = harness.sink.pending
    [done] = harness.sink_events
    assert isinstance(done, inspect_ai.event.ToolEvent)
    assert done.uuid == pending.uuid and done.pending is None
    assert done.error is not None and done.error.type == "unknown"
    assert done.error.message == "cannot ping hello"
    assert harness.failures == []


async def test_a_served_call_completes_the_pending_proposal_its_model_call_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool call the model proposed and the bridge then served is one tool event: the
    served call takes the proposal's uuid and id, and the next request that carries its
    result completes nothing more."""
    proposed = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": f"mcp__{_SERVER}__{_TOOL}",
                "input": dict(_ARGUMENTS),
            }
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    final = {
        **proposed,
        "content": [{"type": "text", "text": "Done."}],
        "stop_reason": "end_turn",
    }
    answers = iter([proposed, final])

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(answers))

    task: pydantic.JsonValue = {"role": "user", "content": "Ping."}
    async with (
        _opened(monkeypatch, require_proposal=False) as harness,
        httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client,
    ):
        generate = relay_methods(
            harness.relay.current_policy,
            harness.relay.route,
            record=harness.relay.record,
            started=harness.relay.started,
            client=client,
        )["generate_anthropic"]
        key = {"x-api-key": harness.relay.agent_key}
        _ = await generate({"model": "claude-test", "messages": [task]}, key)
        assert await harness.call() == "pong: hello"
        _ = await generate(
            {
                "model": "claude-test",
                "messages": [
                    task,
                    {"role": "assistant", "content": proposed["content"]},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": "pong: hello",
                            }
                        ],
                    },
                ],
            },
            key,
        )
        outcome = await harness.relay.close()

    [proposal] = [
        e for e in harness.sink.pending if isinstance(e, inspect_ai.event.ToolEvent)
    ]
    tools = [e for e in outcome.events if isinstance(e, inspect_ai.event.ToolEvent)]
    assert [event.event for event in outcome.events] == ["model", "tool", "model"]
    [served] = tools
    assert (served.uuid, served.id) == (proposal.uuid, "toolu_1")
    assert served.pending is None and served.result == "pong: hello"
    assert served.function == f"mcp__{_SERVER}__{_TOOL}"
    assert served.metadata is not None
    assert served.metadata[RELAY_METADATA_KEY] == {"phase": "agent", "server": _SERVER}
    assert outcome.events == harness.sink_events


def _blocking(
    entered: asyncio.Event, release: asyncio.Event
) -> Callable[[list[str]], inspect_ai.tool.Tool]:
    """A ping tool that answers only once ``release`` is set, setting ``entered`` when it
    starts."""

    @inspect_ai.tool.tool(name=_TOOL)
    def blocking(ran: list[str]) -> inspect_ai.tool.Tool:
        async def execute(text: str) -> str:
            """Answer a ping once released.

            Args:
                text: The text to echo back.
            """
            entered.set()
            await release.wait()
            ran.append(text)
            return f"pong: {text}"

        return execute

    return blocking


async def test_a_served_tool_cancelled_while_it_runs_is_completed_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A served tool the agent's call cancels completes its pending event then, as
    cancelled, not when the relay closes."""
    entered = asyncio.Event()
    tool = _blocking(entered, asyncio.Event())

    async with _opened(monkeypatch, require_proposal=False, tool=tool) as harness:
        running = asyncio.create_task(harness.call())
        await asyncio.wait_for(entered.wait(), timeout=30)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running
        completed_before_close = list(harness.sink_events)
        outcome = await harness.relay.close()

    [pending] = harness.sink.pending
    [cancelled] = completed_before_close
    assert harness.sink_events == [cancelled]
    assert isinstance(cancelled, inspect_ai.event.ToolEvent)
    assert cancelled.uuid == pending.uuid and cancelled.pending is None
    assert cancelled.error is not None and cancelled.error.type == "cancelled"
    assert cancelled.error.message == "the tool call was cancelled before it returned"
    assert outcome.events == [cancelled]


async def test_a_served_tool_running_when_the_agents_turn_ends_is_completed_then(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool still running when the agent's turn ends is completed as an error then;
    if it returns later, its result completes it again under the same uuid."""
    entered, release = asyncio.Event(), asyncio.Event()
    tool = _blocking(entered, release)

    async with _opened(monkeypatch, require_proposal=False, tool=tool) as harness:
        running = asyncio.create_task(harness.call())
        await asyncio.wait_for(entered.wait(), timeout=30)
        await harness.relay.end_agent_phase()
        at_turn_end = list(harness.sink_events)
        release.set()
        assert await running == "pong: hello"

    [pending] = harness.sink.pending
    [errored] = at_turn_end
    assert isinstance(errored, inspect_ai.event.ToolEvent)
    assert errored.uuid == pending.uuid and errored.error is not None
    assert errored.error.message == "the agent's turn ended before the tool returned"
    [_, returned] = harness.sink_events
    assert isinstance(returned, inspect_ai.event.ToolEvent)
    assert returned.uuid == pending.uuid and returned.error is None
    assert returned.result == "pong: hello"


class _GatedErrorSink(_Sink):
    """A sink whose writes of a completed event with an error wait for ``gate``."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()

    async def record(self, event: inspect_ai.event.Event) -> None:
        if getattr(event, "error", None) is not None:
            await self.gate.wait()
        await super().record(event)


async def test_a_tool_that_returns_while_the_turn_end_writes_its_error_ends_with_its_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tool returns while the turn end is still writing its error: its result is
    written after that error, so the result is the tool call's last revision."""
    entered, release = asyncio.Event(), asyncio.Event()
    sink = _GatedErrorSink()

    async with _opened(
        monkeypatch,
        require_proposal=False,
        tool=_blocking(entered, release),
        sink=sink,
    ) as harness:
        running = asyncio.create_task(harness.call())
        await asyncio.wait_for(entered.wait(), timeout=30)
        ending = asyncio.create_task(harness.relay.end_agent_phase())
        for _ in range(20):
            await asyncio.sleep(0)  # the turn end now waits on the tool's error write
        release.set()
        for _ in range(20):
            await asyncio.sleep(0)
        sink.gate.set()
        await ending
        assert await running == "pong: hello"
        outcome = await harness.relay.close()

    errored, returned = sink.events
    assert isinstance(errored, inspect_ai.event.ToolEvent)
    assert isinstance(returned, inspect_ai.event.ToolEvent)
    assert errored.uuid == returned.uuid
    assert errored.error is not None and returned.error is None
    assert outcome.events == [returned]


class _CheckpointSink(_Sink):
    """A sink that yields to the event loop before it keeps a completed event."""

    async def record(self, event: inspect_ai.event.Event) -> None:
        await anyio.sleep(0)
        await super().record(event)


async def test_a_cancelled_scope_still_records_the_served_tools_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inside a cancelled scope every later checkpoint raises again; the tool's
    cancelled completion is recorded shielded from it."""
    sink = _CheckpointSink()
    holder: dict[str, anyio.CancelScope] = {}

    @inspect_ai.tool.tool(name=_TOOL)
    def cancelling(ran: list[str]) -> inspect_ai.tool.Tool:
        del ran

        async def execute(text: str) -> str:
            """Cancel the caller's scope, then wait.

            Args:
                text: The text that is never echoed.
            """
            holder["scope"].cancel()
            await anyio.sleep(1)
            return text

        return execute

    async with _opened(
        monkeypatch, require_proposal=False, tool=cancelling, sink=sink
    ) as harness:
        with anyio.CancelScope() as scope:
            holder["scope"] = scope
            _ = await harness.call()

    assert scope.cancelled_caught
    [cancelled] = sink.events
    assert isinstance(cancelled, inspect_ai.event.ToolEvent)
    assert cancelled.error is not None and cancelled.error.type == "cancelled"


async def test_a_turn_end_cancelled_while_it_writes_a_tools_error_leaves_it_for_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end of the turn is cancelled while it writes a running tool's error; the
    tool stays running, and close completes it."""
    entered = asyncio.Event()
    sink = _GatedErrorSink()

    async with _opened(
        monkeypatch,
        require_proposal=False,
        tool=_blocking(entered, asyncio.Event()),
        sink=sink,
    ) as harness:
        running = asyncio.create_task(harness.call())
        await asyncio.wait_for(entered.wait(), timeout=30)
        ending = asyncio.create_task(harness.relay.end_agent_phase())
        for _ in range(20):
            await asyncio.sleep(0)
        ending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ending
        sink.gate.set()
        outcome = await harness.relay.close()
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

    [pending] = sink.pending
    errors = [
        event.error.message
        for event in outcome.events
        if isinstance(event, inspect_ai.event.ToolEvent)
        and event.uuid == pending.uuid
        and event.error is not None
    ]
    assert errors == ["the trial ended before the tool returned"]


async def test_a_late_tool_result_waiting_on_a_cancelled_turn_end_is_its_last_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end of the turn is cancelled while it writes a running tool's error and the
    tool's result waits for it: the turn end puts the tool back, the result takes it
    again, and close writes no error after it."""
    entered, release = asyncio.Event(), asyncio.Event()
    sink = _GatedErrorSink()

    async with _opened(
        monkeypatch,
        require_proposal=False,
        tool=_blocking(entered, release),
        sink=sink,
    ) as harness:
        running = asyncio.create_task(harness.call())
        await asyncio.wait_for(entered.wait(), timeout=30)
        ending = asyncio.create_task(harness.relay.end_agent_phase())
        for _ in range(20):
            await asyncio.sleep(0)  # the turn end now waits on the tool's error write
        release.set()
        for _ in range(20):
            await asyncio.sleep(0)  # the tool's result now waits for the lock
        ending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ending
        assert await running == "pong: hello"
        sink.gate.set()
        outcome = await harness.relay.close()

    [returned] = sink.events
    assert isinstance(returned, inspect_ai.event.ToolEvent)
    assert returned.error is None and returned.result == "pong: hello"
    assert outcome.events == [returned]
