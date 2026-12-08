"""Contracts for the per-trial relay lifecycle and its failure accounting."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import datetime
import json
import re
import types
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Generator,
    Mapping,
)
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import inspect_ai.event
import inspect_ai.model
import inspect_ai.tool
import inspect_ai.util
import pydantic
import pytest
from harbor.environments.base import BaseEnvironment

from harbor_sandbox_agent_proxy import model_events, trial_relay
from harbor_sandbox_agent_proxy.config import RelayConfig
from harbor_sandbox_agent_proxy.connection import AgentConnection, served_connection_env
from harbor_sandbox_agent_proxy.outcome import (
    EventSink,
    JsonOutcomeSink,
    RelayOutcome,
    TrialIdentity,
)
from harbor_sandbox_agent_proxy.relay import (
    PROVIDER_ERROR_KEY,
    GenerateMethod,
    RelayCall,
    RelayCallStarted,
    RelayPhase,
    relay_methods,
)
from harbor_sandbox_agent_proxy.routing import (
    ModelCall,
    RequestDialect,
    Route,
    RouteRefused,
    auth_headers,
    match_declared,
)
from harbor_sandbox_agent_proxy.task_metadata import BridgedMcpServer
from harbor_sandbox_agent_proxy.trial_relay import TrialRelay
from tests.test_relay import _OpensThenFails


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


def _unconverted_facts(reason: str | None) -> tuple[int, int, str, str]:
    """The data a refusal for unconverted calls names: how many answered agent calls did
    not convert, the first one's index in the relay's calls, its method, and the type of
    its converter's error."""
    assert reason is not None
    count = re.search(r"could not convert (\d+) answered agent call", reason)
    first = re.search(
        r"calls\[(\d+)\], a (\w+) call whose conversion raised (\w+)", reason
    )
    assert count is not None and first is not None, reason
    return int(count[1]), int(first[1]), first[2], first[3]


def _protected() -> frozenset[str]:
    return frozenset({"host-key"})


async def _route(call: ModelCall) -> Route:
    return Route(
        "https://upstream.test",
        auth_headers(call.api, "host-key"),
        match_declared(call),
    )


def _settings(**overrides: object) -> RelayConfig:
    return RelayConfig.model_validate(
        {
            "declared_models": ["anthropic/claude-test"],
            "max_request_bytes": 1024,
            "max_calls": 10,
            **overrides,
        }
    )


def _relay(
    *,
    settings: RelayConfig | None = None,
    environment: BaseEnvironment | None = None,
    protected: Callable[[], Collection[str]] = _protected,
) -> TrialRelay:
    return TrialRelay(
        trial=TrialIdentity(name="example__1", directory=Path("/tmp/example__1")),
        config=settings or _settings(),
        route=_route,
        sink=_Sink(),
        connection=_CONNECTION,
        protected=protected,
        environment=environment,
        bridged_servers=(
            BridgedMcpServer(
                name="task-tools",
                command="python3",
                args=["/opt/task_tools.py"],
                exclude_tools=["admin"],
            ),
        ),
    )


def _call(*, phase: RelayPhase = "agent") -> RelayCall:
    now = datetime.datetime.now(datetime.UTC)
    return RelayCall(
        phase=phase,
        ts_request=now,
        ts_response=now,
        method="generate_anthropic",
        provider="anthropic",
        dialect=RequestDialect.MESSAGES,
        model="claude-test",
        status=200,
        latency_ms=1.0,
        request={"model": "claude-test", "messages": []},
        response={
            "id": "message-id",
            "model": "claude-test",
            "content": [],
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "type": "message",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        headers={},
    )


def _tool_names(body: object) -> list[str]:
    if not isinstance(body, dict):
        return []
    tools = body.get("tools")
    if not isinstance(tools, list):
        return []
    return [
        name
        for tool in tools
        if isinstance(tool, dict) and isinstance(name := tool.get("name"), str)
    ]


def test_mcp_server_configs_are_known_before_the_proxy_starts() -> None:
    configured = _relay().mcp_server_configs()

    assert [(server.name, server.transport, server.url) for server in configured] == [
        ("task-tools", "streamable-http", "http://localhost:13131/mcp/task-tools")
    ]


async def test_the_jobs_polling_interval_reaches_the_proxy_and_the_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapters: list[dict[str, object]] = []
    proxies: list[dict[str, object]] = []

    def adapter(*args: object, **kwargs: object) -> object:
        del args
        adapters.append(kwargs)
        return object()

    @contextlib.contextmanager
    def bind(environment: object) -> Generator[object]:
        yield environment

    @contextlib.asynccontextmanager
    async def proxy(sandbox: object, **kwargs: object) -> AsyncGenerator[object]:
        del sandbox
        proxies.append(kwargs)
        yield types.SimpleNamespace(port=13131)

    async def answered(
        sandbox: inspect_ai.util.SandboxEnvironment, *, port: int
    ) -> None:
        del sandbox, port

    monkeypatch.setattr(trial_relay, "HarborSandboxEnvironment", adapter)
    monkeypatch.setattr(trial_relay, "bind_sandbox_environment", bind)
    monkeypatch.setattr(trial_relay, "sandbox_model_proxy", proxy)
    monkeypatch.setattr(trial_relay, "_wait_for_proxy", answered)
    relay_instance = _relay(
        settings=_settings(polling_interval=0.25),
        environment=MagicMock(spec=BaseEnvironment),
    )
    relay_instance.bridged_servers = ()

    await relay_instance.open_agent_phase()
    _ = await relay_instance.close()

    assert [call["polling_interval"] for call in adapters] == [0.25]
    assert [call["polling_interval"] for call in proxies] == [0.25]


async def test_proxy_readiness_does_not_require_curl_in_the_sandbox() -> None:
    sandbox = MagicMock(spec=inspect_ai.util.SandboxEnvironment)
    sandbox.exec = AsyncMock(
        return_value=types.SimpleNamespace(success=True, stdout="200", stderr="")
    )

    await trial_relay._wait_for_proxy(sandbox, port=13131)

    (command,), kwargs = sandbox.exec.await_args
    assert kwargs == {"user": "root"}
    assert command[:2] == ["python3", "-c"]
    assert "curl" not in command[-1]
    assert "HTTPConnection" in command[-1]


async def test_proxy_readiness_accepts_a_live_route_that_returns_not_found() -> None:
    sandbox = MagicMock(spec=inspect_ai.util.SandboxEnvironment)
    sandbox.exec = AsyncMock(
        return_value=types.SimpleNamespace(success=True, stdout="404", stderr="")
    )

    await trial_relay._wait_for_proxy(sandbox, port=13131)

    (command,), _ = sandbox.exec.await_args
    assert "HTTPConnection" in command[-1]


async def test_the_relay_registers_both_caller_keys_for_redaction() -> None:
    relay_instance = _relay()
    agent_env = _CONNECTION.proxy_env(key=relay_instance.agent_key, port=13131)

    assert relay_instance.caller_keys == frozenset(
        {relay_instance.agent_key, relay_instance.verifier_key}
    )
    assert relay_instance.protected_values() == frozenset(
        {*relay_instance.caller_keys, "host-key"}
    )
    assert relay_instance.phase_env() == agent_env

    await relay_instance.end_agent_phase()
    first_verifier_key = relay_instance.verifier_key
    await relay_instance.resume_agent_phase()
    await relay_instance.end_agent_phase()

    expected_verifier_env = {
        **served_connection_env(key=relay_instance.verifier_key, port=13131),
        **_CONNECTION.proxy_env(key=relay_instance.verifier_key, port=13131),
    }
    assert first_verifier_key in relay_instance.caller_keys
    assert relay_instance.verifier_key in relay_instance.caller_keys
    assert relay_instance.phase_env() == expected_verifier_env
    assert "ANTHROPIC_SMALL_FAST_MODEL" not in relay_instance.phase_env()
    assert "ANTHROPIC_DEFAULT_HAIKU_MODEL" not in relay_instance.phase_env()


async def test_close_does_not_swallow_its_own_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay_instance = _relay(environment=MagicMock(spec=BaseEnvironment))

    async def hold_past_stop(
        *, ready: asyncio.Future[None], stop: asyncio.Event
    ) -> None:
        del stop
        ready.set_result(None)
        _ = await asyncio.Event().wait()

    monkeypatch.setattr(relay_instance, "_hold_proxy", hold_past_stop)
    await relay_instance.open_agent_phase()
    closing = asyncio.create_task(relay_instance.close())
    await asyncio.sleep(0)
    _ = closing.cancel()

    with pytest.raises(asyncio.CancelledError):
        await closing


async def test_close_returns_the_outcome_whatever_the_proxy_task_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay_instance = _relay(environment=MagicMock(spec=BaseEnvironment))
    assert isinstance(relay_instance.sink, _Sink)

    async def hold_then_lose_the_sandbox(
        *, ready: asyncio.Future[None], stop: asyncio.Event
    ) -> None:
        ready.set_result(None)
        _ = await stop.wait()
        raise ConnectionError("the sandbox pod is gone")

    monkeypatch.setattr(relay_instance, "_hold_proxy", hold_then_lose_the_sandbox)
    await relay_instance.open_agent_phase()
    first = _model_event([_USER], "first reply")
    await _record_events(monkeypatch, relay_instance, first)

    outcome = await relay_instance.close()

    assert outcome.events == [first]
    assert relay_instance.sink.outcome is None
    assert outcome.answered_agent_calls == 1
    assert outcome.proxy_exit is not None
    assert outcome.proxy_exit["error"] == "ConnectionError('the sandbox pod is gone')"
    assert outcome.mode == "relay"


async def test_each_swap_to_the_verifier_mints_a_fresh_key_and_retires_the_last() -> (
    None
):
    relay_instance = _relay()
    await relay_instance.end_agent_phase()
    first = relay_instance.verifier_key
    await relay_instance.resume_agent_phase()
    await relay_instance.end_agent_phase()

    second = relay_instance.verifier_key
    assert second != first
    assert {relay_instance.agent_key, first, second} <= relay_instance.caller_keys
    assert {first, second} <= relay_instance.protected_values()
    assert relay_instance.phase_env()["ANTHROPIC_API_KEY"] == second
    calls: list[RelayCall] = []

    async def record(call: RelayCall) -> None:
        calls.append(call)

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"content": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=record,
            client=client,
        )["generate_anthropic"]
        for key in (first, second):
            _ = await generate(
                {"model": "claude-test", "messages": []}, {"x-api-key": key}
            )

    assert [(call.phase, call.authenticated) for call in calls] == [
        ("verifier", False),
        ("verifier", True),
    ]


_JUDGE_REQUEST: dict[str, pydantic.JsonValue] = {
    "model": "claude-test",
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "Grade the transcript."}],
    "tools": [
        {"name": "StructuredOutput", "input_schema": {"type": "object"}},
        {"name": "Read", "input_schema": {"type": "object"}},
        {"name": "mcp__task-tools__ping", "input_schema": {"type": "object"}},
        {"type": "web_search_20250305", "name": "web_search"},
    ],
    "mcp_servers": [{"type": "url", "url": "https://mcp.example", "name": "m"}],
}


@pytest.mark.parametrize(
    ("settings", "agent_tools", "verifier_tools"),
    [
        pytest.param(
            {"tools": "bridged-only", "verifier_tools": "any"},
            [],
            ["StructuredOutput", "Read", "mcp__task-tools__ping"],
            id="bridged-only-agent-any-verifier",
        ),
        pytest.param(
            {"tools": "bridged-only"}, [], [], id="the-verifier-inherits-the-agents"
        ),
        pytest.param(
            {
                "tools": "any",
                "verifier_tools": "bridged-only",
                "permitted_tool_names": ["Read"],
            },
            ["StructuredOutput", "Read", "mcp__task-tools__ping"],
            ["Read"],
            id="bridged-only-verifier-keeps-only-permitted-names",
        ),
    ],
)
async def test_each_phase_confines_tools_by_its_own_rule(
    settings: dict[str, object], agent_tools: list[str], verifier_tools: list[str]
) -> None:
    relay_instance = _relay(settings=_settings(**settings))
    sent: list[dict[str, object]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"content": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_anthropic"]
        _ = await generate(
            copy.deepcopy(_JUDGE_REQUEST), {"x-api-key": relay_instance.agent_key}
        )
        await relay_instance.end_agent_phase()
        _ = await generate(
            copy.deepcopy(_JUDGE_REQUEST), {"x-api-key": relay_instance.verifier_key}
        )

    assert [_tool_names(body) for body in sent] == [agent_tools, verifier_tools]
    assert ["mcp_servers" in body for body in sent] == [False, False]


async def test_end_agent_phase_swaps_to_verifier_credentials_and_refuses_an_empty_conversation() -> (
    None
):
    relay_instance = _relay(
        settings=_settings(
            allowed_betas=["agent-beta"], verifier_allowed_betas=["judge-beta"]
        )
    )

    await relay_instance.end_agent_phase()

    assert relay_instance.phase == "verifier"
    assert relay_instance.verifier_conversation == {
        "refused": "the agent made no answered model call through the relay"
    }
    assert (
        relay_instance.refusal_reason
        == "the agent made no answered model call through the relay"
    )
    assert (
        relay_instance.phase_env()["ANTHROPIC_API_KEY"] == relay_instance.verifier_key
    )


async def test_record_failure_is_re_raised_and_preserved_in_the_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay_instance = _relay()

    async def fail_conversion(_call: RelayCall) -> object:
        raise ValueError("cannot convert this call")

    monkeypatch.setattr(model_events, "model_event_from_call", fail_conversion)
    with pytest.raises(ValueError, match="cannot convert this call"):
        await relay_instance.record(_call())

    outcome = await relay_instance.close()
    assert outcome.record_error == "ValueError('cannot convert this call')"
    assert len(outcome.calls) == 1
    assert outcome.counts["agent_calls"] == 1


async def test_record_failure_keeps_only_the_first_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay_instance = _relay()
    failures = iter((ValueError("first"), RuntimeError("second")))

    async def fail_conversion(_call: RelayCall) -> object:
        raise next(failures)

    monkeypatch.setattr(model_events, "model_event_from_call", fail_conversion)
    with pytest.raises(ValueError, match="first"):
        await relay_instance.record(_call())
    with pytest.raises(RuntimeError, match="second"):
        await relay_instance.record(_call())

    assert (await relay_instance.close()).record_error == "ValueError('first')"


@contextlib.asynccontextmanager
async def _served(
    monkeypatch: pytest.MonkeyPatch,
    relay_instance: TrialRelay,
    upstream: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
) -> AsyncGenerator[dict[str, GenerateMethod]]:
    """Open ``relay_instance``'s agent phase through its own proxy wiring, with the
    sandbox's model proxy replaced by the handler table the relay gives it and the gateway
    by ``upstream``; yield that table."""
    handlers: dict[str, GenerateMethod] = {}
    client_factory = httpx.AsyncClient

    def client(*, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return client_factory(transport=httpx.MockTransport(upstream), timeout=timeout)

    @contextlib.asynccontextmanager
    async def proxy(
        sandbox: object, *, methods: dict[str, GenerateMethod], **kwargs: object
    ) -> AsyncGenerator[object]:
        del sandbox, kwargs
        handlers.update(methods)
        yield types.SimpleNamespace(port=13131)

    monkeypatch.setattr(trial_relay.httpx, "AsyncClient", client)
    monkeypatch.setattr(trial_relay, "sandbox_model_proxy", proxy)
    monkeypatch.setattr(trial_relay, "_wait_for_proxy", AsyncMock())
    relay_instance.environment = MagicMock(spec=BaseEnvironment)
    relay_instance.bridged_servers = ()
    await relay_instance.open_agent_phase()
    yield handlers


async def test_a_forwarded_call_reaches_the_sink_pending_then_completed_under_one_uuid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the relay's own proxy wiring: the sink gets the call's pending event before
    the gateway answers, then its completed event under the same uuid; the outcome keeps
    only the completed one."""
    sink = _Sink()
    relay_instance = _relay()
    relay_instance.sink = sink
    pending_when_sent: list[int] = []

    def upstream(_request: httpx.Request) -> httpx.Response:
        pending_when_sent.append(len(sink.pending))
        return httpx.Response(200, json=_anthropic_answer("Done."))

    async with _served(monkeypatch, relay_instance, upstream) as handlers:
        reply = await handlers["generate_anthropic"](
            _anthropic_request(_TASK), {"x-api-key": relay_instance.agent_key}
        )
    outcome = await relay_instance.close()

    assert reply == _anthropic_answer("Done.")
    assert pending_when_sent == [1]
    [pending] = sink.pending
    [completed] = sink.events
    [call] = outcome.calls
    assert isinstance(pending, inspect_ai.event.ModelEvent)
    assert isinstance(completed, inspect_ai.event.ModelEvent)
    assert pending.pending is True and completed.pending is None
    assert pending.uuid == completed.uuid == call.uuid
    assert [message.text for message in pending.input] == ["Solve the task."]
    assert pending.output.choices == [] and completed.output.completion == "Done."
    assert outcome.events == [completed]
    assert outcome.counts["unanswered_calls"] == 0


async def test_a_call_whose_handler_is_cancelled_is_completed_as_unanswered_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proxy cancels the handler of a call the gateway has not answered (as it does
    when it stops); the call records nothing, and its pending event is completed as an
    error then, before the relay closes, counted and kept in the outcome's events."""
    sink = _Sink()
    relay_instance = _relay()
    relay_instance.sink = sink
    sent = asyncio.Event()

    async def upstream(_request: httpx.Request) -> httpx.Response:
        sent.set()
        await asyncio.Event().wait()
        raise AssertionError("the gateway never answers")

    async with _served(monkeypatch, relay_instance, upstream) as handlers:
        handler = asyncio.create_task(
            handlers["generate_anthropic"](
                _anthropic_request(_TASK), {"x-api-key": relay_instance.agent_key}
            )
        )
        await asyncio.wait_for(sent.wait(), timeout=30)
        handler.cancel()
        with pytest.raises(asyncio.CancelledError):
            await handler
        completed_before_close = list(sink.events)
    outcome = await relay_instance.close()

    [pending] = sink.pending
    [completed] = completed_before_close
    assert sink.events == [completed]
    assert isinstance(pending, inspect_ai.event.ModelEvent)
    assert isinstance(completed, inspect_ai.event.ModelEvent)
    assert completed.uuid == pending.uuid
    assert completed.pending is None and completed.completed is not None
    assert completed.error == "the call was cancelled before the gateway answered"
    assert [message.text for message in completed.input] == ["Solve the task."]
    assert outcome.calls == []
    assert outcome.events == [completed]
    assert outcome.counts["unanswered_calls"] == 1
    assert outcome.counts["failed_calls"] == 0
    assert outcome.record_error is None


async def test_a_call_whose_handler_raises_is_completed_as_unanswered_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error that is not the gateway's (here, one the transport does not map) raises
    out of the handler; the call's pending event is completed naming it first."""
    sink = _Sink()
    relay_instance = _relay()
    relay_instance.sink = sink

    def upstream(_request: httpx.Request) -> httpx.Response:
        raise RuntimeError("the runner lost its gateway client")

    async with _served(monkeypatch, relay_instance, upstream) as handlers:
        with pytest.raises(RuntimeError, match="lost its gateway client"):
            await handlers["generate_anthropic"](
                _anthropic_request(_TASK), {"x-api-key": relay_instance.agent_key}
            )
        completed_before_close = list(sink.events)
    outcome = await relay_instance.close()

    [pending] = sink.pending
    [completed] = completed_before_close
    assert isinstance(completed, inspect_ai.event.ModelEvent)
    assert completed.uuid == pending.uuid
    assert completed.error == (
        "the relay failed before the gateway answered: "
        + "RuntimeError: the runner lost its gateway client"
    )
    assert outcome.counts["unanswered_calls"] == 1


async def test_the_end_of_the_agents_turn_completes_what_it_left_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent's turn ends with a tool call it never answered and a call the gateway
    has not answered: both are completed then, timed to the turn's end, not to the
    trial's. When that call is answered later, its answer completes it again under the
    same uuid, replacing the error, and it is no longer counted as unanswered."""
    sink = _Sink()
    relay_instance = _relay()
    relay_instance.sink = sink
    release = asyncio.Event()
    answers = iter(
        [(_proposing_answer("toolu_1"), False), (_anthropic_answer("Late."), True)]
    )

    async def upstream(_request: httpx.Request) -> httpx.Response:
        answer, held = next(answers)
        if held:
            await release.wait()
        return httpx.Response(200, json=answer)

    async with _served(monkeypatch, relay_instance, upstream) as handlers:
        generate = handlers["generate_anthropic"]
        key = {"x-api-key": relay_instance.agent_key}
        _ = await generate(_anthropic_request(_TASK), key)
        late = asyncio.create_task(generate(_anthropic_request(_TASK), key))
        while len(sink.pending) < 3:
            await asyncio.sleep(0)
        await relay_instance.end_agent_phase()
        ended = datetime.datetime.now(datetime.UTC)
        at_turn_end = list(sink.events)
        release.set()
        _ = await late
    outcome = await relay_instance.close()

    first_call, unanswered_tool, unanswered_call = at_turn_end
    assert isinstance(unanswered_tool, inspect_ai.event.ToolEvent)
    assert isinstance(unanswered_call, inspect_ai.event.ModelEvent)
    assert unanswered_tool.error is not None
    assert unanswered_tool.error.message == (
        "the agent's turn ended before the agent answered the tool call"
    )
    assert unanswered_tool.completed is not None
    assert unanswered_tool.completed <= ended
    assert unanswered_call.error == (
        "the agent's turn ended before the gateway answered"
    )
    answered = sink.events[-1]
    assert isinstance(answered, inspect_ai.event.ModelEvent)
    assert answered.uuid == unanswered_call.uuid and answered.error is None
    assert answered.output.completion == "Late."
    assert first_call.event == "model"
    assert outcome.counts["unanswered_calls"] == 0
    assert outcome.counts["agent_calls"] == 2


class _CompletionFailsSink(_Sink):
    async def record(self, event: inspect_ai.event.Event) -> None:
        raise OSError(f"cannot write a completed {event.event} event")


async def test_a_sink_that_fails_at_close_keeps_the_failure_and_returns_the_outcome() -> (
    None
):
    relay_instance = _relay()
    relay_instance.sink = _CompletionFailsSink()
    await relay_instance.started(_started())

    outcome = await relay_instance.close()

    assert outcome.record_error == "OSError('cannot write a completed model event')"
    assert outcome.counts["unanswered_calls"] == 1


def _started(
    *, uuid: str = "call-uuid-1", phase: RelayPhase = "agent"
) -> RelayCallStarted:
    return RelayCallStarted(
        uuid=uuid,
        phase=phase,
        ts_request=datetime.datetime.now(datetime.UTC),
        method="generate_anthropic",
        provider="anthropic",
        dialect=RequestDialect.MESSAGES,
        model="claude-test",
        request=_anthropic_request(_TASK),
        headers={},
    )


def _answered(uuid: str) -> RelayCall:
    return _call().model_copy(update={"uuid": uuid})


class _GatedErrorSink(_Sink):
    """A sink whose writes of a completed event with an error wait for ``gate``, as a
    slow write does, while its other writes go straight through."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()

    async def record(self, event: inspect_ai.event.Event) -> None:
        if getattr(event, "error", None) is not None:
            await self.gate.wait()
        await super().record(event)


def _revisions(events: list[inspect_ai.event.Event], uuid: str) -> list[object]:
    return [getattr(event, "error") for event in events if event.uuid == uuid]


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_a_call_answered_while_the_turn_end_writes_its_errors_is_not_lost() -> (
    None
):
    """Two agent calls are in flight when the turn ends. While the turn end is still
    writing the first one's error, both are answered: the end of the turn does not fail;
    the first one's answer is written after its error and supersedes it, and the second,
    not taken yet, is recorded as answered and never errored."""
    sink = _GatedErrorSink()
    relay_instance = _relay()
    relay_instance.sink = sink
    await relay_instance.started(_started(uuid="A"))
    await relay_instance.started(_started(uuid="B"))

    ending = asyncio.create_task(relay_instance.end_agent_phase())
    await _settle()  # the turn end now waits on A's error write
    answering = [
        asyncio.create_task(relay_instance.record(_answered(uuid)))
        for uuid in ("A", "B")
    ]
    await _settle()
    sink.gate.set()
    await ending
    await asyncio.gather(*answering)
    outcome = await relay_instance.close()

    turn_ended = "the agent's turn ended before the gateway answered"
    assert _revisions(sink.events, "A") == [turn_ended, None]
    assert _revisions(sink.events, "B") == [None]
    assert outcome.counts["unanswered_calls"] == 0
    assert sorted(call.uuid for call in outcome.calls) == ["A", "B"]
    assert [getattr(event, "error") for event in outcome.events] == [None, None]


async def test_a_call_answered_after_the_turn_end_replaces_its_error_in_the_outcome() -> (
    None
):
    """A call the turn end completed and its answer then completed again is one event in
    the outcome: the answer, where the error was."""
    relay_instance = _relay()
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    await relay_instance.started(_started(uuid="A"))
    await relay_instance.end_agent_phase()
    await relay_instance.record(_answered("A"))
    outcome = await relay_instance.close()

    [event] = outcome.events
    assert isinstance(event, inspect_ai.event.ModelEvent)
    assert event.uuid == "A" and event.error is None
    assert len(sink.events) == 2  # the live sink got both revisions
    assert outcome.counts["unanswered_calls"] == 0


async def test_a_call_the_turn_end_completed_is_not_completed_again_when_abandoned() -> (
    None
):
    """The proxy cancels at close a call the end of the turn already completed; it is not
    counted twice and gets no second error."""
    relay_instance = _relay()
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    await relay_instance.started(_started(uuid="A"))
    await relay_instance.end_agent_phase()

    await relay_instance.abandoned(_started(uuid="A"), asyncio.CancelledError())
    outcome = await relay_instance.close()

    assert _revisions(sink.events, "A") == [
        "the agent's turn ended before the gateway answered"
    ]
    assert outcome.counts["unanswered_calls"] == 1


async def test_a_turn_end_cancelled_mid_write_leaves_everything_for_close_to_complete() -> (
    None
):
    """The end of the agent's turn is cancelled while it writes its first error (a
    proposed tool call's). The call it was writing and every one it had not reached are
    still completed, by close: no started call or proposed tool call stays pending."""
    sink = _GatedErrorSink()
    relay_instance = _relay()
    relay_instance.sink = sink
    await relay_instance.started(_started(uuid="P"))
    await relay_instance.record(
        _answered("P").model_copy(update={"response": _proposing_answer("toolu_1")})
    )
    for uuid in ("A", "B", "C"):
        await relay_instance.started(_started(uuid=uuid))

    ending = asyncio.create_task(relay_instance.end_agent_phase())
    await _settle()  # the turn end now waits on the proposal's error write
    ending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ending
    sink.gate.set()
    outcome = await relay_instance.close()

    completed = {event.uuid for event in sink.events if event.pending is None}
    assert {event.uuid for event in sink.pending} <= completed
    [proposal] = [e for e in sink.pending if isinstance(e, inspect_ai.event.ToolEvent)]
    assert _revisions(sink.events, str(proposal.uuid))[-1] is not None
    for uuid in ("A", "B", "C"):
        assert _revisions(sink.events, uuid) == [
            "the trial ended before the gateway answered"
        ]
    assert outcome.counts["unanswered_calls"] == 3


async def test_an_unrelated_call_is_recorded_while_the_turn_end_writes_its_errors() -> (
    None
):
    """Only a late completion waits for the turn end's writes: a call it did not take
    is recorded at once while it is still writing."""
    sink = _GatedErrorSink()
    relay_instance = _relay()
    relay_instance.sink = sink
    await relay_instance.started(_started(uuid="A"))
    await relay_instance.started(_started(uuid="V", phase="verifier"))

    ending = asyncio.create_task(relay_instance.end_agent_phase())
    await _settle()  # the turn end now holds the lock, waiting on A's error write
    await asyncio.wait_for(
        relay_instance.record(_answered("V").model_copy(update={"phase": "verifier"})),
        timeout=5,
    )
    recorded_while_writing = [event.uuid for event in sink.events]
    sink.gate.set()
    await ending
    _ = await relay_instance.close()

    assert recorded_while_writing == ["V"]


async def test_a_turn_end_cancelled_while_it_writes_a_calls_error_leaves_it_for_close() -> (
    None
):
    """The end of the turn is cancelled while it writes the first call's error; close
    completes that call and the two it had not reached, each counted once."""
    sink = _GatedErrorSink()
    relay_instance = _relay()
    relay_instance.sink = sink
    for uuid in ("A", "B", "C"):
        await relay_instance.started(_started(uuid=uuid))

    ending = asyncio.create_task(relay_instance.end_agent_phase())
    await _settle()  # the turn end now waits on A's error write
    ending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ending
    sink.gate.set()
    outcome = await relay_instance.close()

    for uuid in ("A", "B", "C"):
        assert _revisions(sink.events, uuid) == [
            "the trial ended before the gateway answered"
        ]
    assert outcome.counts["unanswered_calls"] == 3
    assert [event.uuid for event in outcome.events] == ["A", "B", "C"]


async def test_a_late_answer_waiting_on_a_cancelled_turn_end_is_the_calls_last_revision() -> (
    None
):
    """The end of the turn is cancelled while it writes A's error and A's answer waits
    for it: the turn end puts A back, the answer takes it again, and close neither
    errors A nor counts it; only B, never reached, is completed by close."""
    sink = _GatedErrorSink()
    relay_instance = _relay()
    relay_instance.sink = sink
    await relay_instance.started(_started(uuid="A"))
    await relay_instance.started(_started(uuid="B"))

    ending = asyncio.create_task(relay_instance.end_agent_phase())
    await _settle()  # the turn end now waits on A's error write
    answering = asyncio.create_task(relay_instance.record(_answered("A")))
    await _settle()  # A's answer now waits for the turn end's lock
    ending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await ending
    await answering
    sink.gate.set()
    outcome = await relay_instance.close()

    assert _revisions(sink.events, "A") == [None]
    assert _revisions(sink.events, "B") == [
        "the trial ended before the gateway answered"
    ]
    assert outcome.counts["unanswered_calls"] == 1
    assert [getattr(event, "error") for event in outcome.events] == [
        None,
        "the trial ended before the gateway answered",
    ]


async def test_a_cancelled_close_still_finishes_writing_what_it_completes() -> None:
    """``close`` is cancelled while it writes the first call's error; the cancellation
    reaches its caller at once, and every call it completes is still written."""
    sink = _GatedErrorSink()
    relay_instance = _relay()
    relay_instance.sink = sink
    for uuid in ("A", "B"):
        await relay_instance.started(_started(uuid=uuid))

    closing = asyncio.create_task(relay_instance.close())
    await _settle()  # close now waits on A's error write
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    sink.gate.set()
    await _settle()

    for uuid in ("A", "B"):
        assert _revisions(sink.events, uuid) == [
            "the trial ended before the gateway answered"
        ]


async def test_the_end_of_the_agents_turn_leaves_the_verifiers_calls_in_flight() -> (
    None
):
    relay_instance = _relay()
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    await relay_instance.started(_started(uuid="V", phase="verifier"))

    await relay_instance.end_agent_phase()
    at_turn_end = list(sink.events)
    outcome = await relay_instance.close()

    assert at_turn_end == []
    assert _revisions(sink.events, "V") == [
        "the trial ended before the gateway answered"
    ]
    assert outcome.counts["unanswered_calls"] == 1


async def test_usage_mode_passes_pending_and_unanswered_events_to_the_sink_only(
    tmp_path: Path,
) -> None:
    """Usage mode keeps no event, but its sink still gets each call pending, and the
    completion of one the gateway never answered; the count is kept either way."""
    relay_instance = _usage_relay(tmp_path)
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)

    await relay_instance.started(_started(uuid="answered"))
    await relay_instance.record(_call().model_copy(update={"uuid": "answered"}))
    await relay_instance.started(_started(uuid="unanswered"))
    outcome = await relay_instance.close()

    assert [event.uuid for event in sink.pending] == ["answered", "unanswered"]
    assert [event.uuid for event in sink.events] == ["answered", "unanswered"]
    unanswered = sink.events[1]
    assert isinstance(unanswered, inspect_ai.event.ModelEvent)
    assert unanswered.error == "the trial ended before the gateway answered"
    assert outcome.events == [] and relay_instance.events == []
    assert outcome.counts["unanswered_calls"] == 1


class _PendingFailsSink(_Sink):
    async def started(self, event: inspect_ai.event.Event) -> None:
        raise OSError(f"cannot write a pending {event.event} event")


async def test_a_sink_that_fails_a_pending_event_is_re_raised_and_preserved() -> None:
    """A sink that cannot take a pending event is a broken runner, as one that cannot
    take a completed event is: the error propagates and the outcome keeps the first. The
    forwarder sends nothing after the failure, so the call is not held as unanswered."""
    relay_instance = _relay()
    relay_instance.sink = _PendingFailsSink()

    with pytest.raises(OSError, match="cannot write a pending model event"):
        await relay_instance.started(_started())

    outcome = await relay_instance.close()
    assert outcome.record_error == "OSError('cannot write a pending model event')"
    assert outcome.counts["unanswered_calls"] == 0


_TOOL_USE: dict[str, pydantic.JsonValue] = {
    "type": "tool_use",
    "id": "toolu_1",
    "name": "bash",
    "input": {"cmd": "ls"},
}


def _proposing_answer(tool_use_id: str) -> dict[str, pydantic.JsonValue]:
    return {
        **_anthropic_answer(""),
        "content": [{**_TOOL_USE, "id": tool_use_id}],
        "stop_reason": "tool_use",
    }


def _answering_request() -> dict[str, pydantic.JsonValue]:
    """The agent's next request: the task, the proposal and the tool's result."""
    return _anthropic_request(
        _TASK,
        {"role": "assistant", "content": [_TOOL_USE]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "a\nb"}
            ],
        },
    )


def _kinds(events: list[inspect_ai.event.Event]) -> list[tuple[str, str | None]]:
    return [(event.event, event.uuid) for event in events]


async def test_a_proposed_tool_call_is_pending_until_the_next_request_carries_its_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through the relay's own proxy wiring: a tool call an answered agent call proposed
    reaches the sink pending once that call is recorded; the next request that carries
    its result completes it when it starts, under the same uuid, with the result and the
    time the agent took; a tool call the last answer proposed is errored at close."""
    sink = _Sink()
    relay_instance = _relay()
    relay_instance.sink = sink
    answers = iter([_proposing_answer("toolu_1"), _proposing_answer("toolu_2")])

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(answers))

    async with _served(monkeypatch, relay_instance, upstream) as handlers:
        generate = handlers["generate_anthropic"]
        key = {"x-api-key": relay_instance.agent_key}
        _ = await generate(_anthropic_request(_TASK), key)
        _ = await generate(_answering_request(), key)
    outcome = await relay_instance.close()

    first_model, proposed, second_model, last = sink.pending
    assert isinstance(proposed, inspect_ai.event.ToolEvent)
    assert isinstance(last, inspect_ai.event.ToolEvent)
    assert (first_model.event, second_model.event) == ("model", "model")
    assert (proposed.id, proposed.function, proposed.arguments) == (
        "toolu_1",
        "bash",
        {"cmd": "ls"},
    )
    assert proposed.pending is True and last.id == "toolu_2"
    first_call, second_call = outcome.calls
    assert proposed.timestamp == first_call.ts_response
    assert _kinds(sink.events) == [
        ("model", first_call.uuid),
        ("tool", proposed.uuid),
        ("model", second_call.uuid),
        ("tool", last.uuid),
    ]
    done, errored = sink.events[1], sink.events[3]
    assert isinstance(done, inspect_ai.event.ToolEvent)
    assert isinstance(errored, inspect_ai.event.ToolEvent)
    assert done.pending is None and done.result == "a\nb" and done.error is None
    assert done.completed == second_call.ts_request
    assert done.working_time == (
        (second_call.ts_request - first_call.ts_response).total_seconds()
    )
    assert errored.pending is None and errored.error is not None
    assert errored.error.message == (
        "the trial ended before the agent answered the tool call"
    )
    assert outcome.events == sink.events


async def test_the_verifiers_proposed_tool_calls_are_not_tool_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A judge's tool calls are the judge's, not the agent's: only the agent's turn
    tracks them."""
    sink = _Sink()
    relay_instance = _relay()
    relay_instance.sink = sink

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_proposing_answer("toolu_1"))

    async with _served(monkeypatch, relay_instance, upstream) as handlers:
        await relay_instance.end_agent_phase()
        _ = await handlers["generate_anthropic"](
            _anthropic_request(_TASK), {"x-api-key": relay_instance.verifier_key}
        )
    outcome = await relay_instance.close()

    assert [event.event for event in sink.pending] == ["model"]
    assert [event.event for event in outcome.events] == ["model"]


async def test_usage_mode_passes_the_tool_lifecycle_to_the_sink_only(
    tmp_path: Path,
) -> None:
    relay_instance = _usage_relay(tmp_path)
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    answers = iter([_proposing_answer("toolu_1"), _anthropic_answer("Done.")])

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(answers))

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            started=relay_instance.started,
            client=client,
        )["generate_anthropic"]
        key = {"x-api-key": relay_instance.agent_key}
        _ = await generate(_anthropic_request(_TASK), key)
        _ = await generate(_answering_request(), key)
    outcome = await relay_instance.close()

    [proposed] = [e for e in sink.pending if isinstance(e, inspect_ai.event.ToolEvent)]
    [done] = [e for e in sink.events if isinstance(e, inspect_ai.event.ToolEvent)]
    assert done.uuid == proposed.uuid and done.result == "a\nb"
    assert outcome.events == [] and relay_instance.events == []


def _model_event(
    messages: list[inspect_ai.model.ChatMessage],
    reply: str | inspect_ai.model.ChatMessageAssistant,
) -> inspect_ai.event.ModelEvent:
    now = datetime.datetime.now(datetime.UTC)
    if isinstance(reply, str):
        reply = inspect_ai.model.ChatMessageAssistant(content=reply)
    return inspect_ai.event.ModelEvent(
        model="anthropic/claude-test",
        input=messages,
        tools=[],
        tool_choice="none",
        config=inspect_ai.model.GenerateConfig(),
        output=inspect_ai.model.ModelOutput(
            model="claude-test",
            choices=[
                inspect_ai.model.ChatCompletionChoice(message=reply, stop_reason="stop")
            ],
        ),
        timestamp=now,
        completed=now,
    )


async def _record_events(
    monkeypatch: pytest.MonkeyPatch,
    relay_instance: TrialRelay,
    *events: inspect_ai.event.ModelEvent,
) -> None:
    pending = iter(events)

    async def converted(_call: RelayCall) -> inspect_ai.event.ModelEvent:
        return next(pending)

    monkeypatch.setattr(model_events, "model_event_from_call", converted)
    for _ in events:
        await relay_instance.record(_call())


_USER = inspect_ai.model.ChatMessageUser(content="Solve the task.")
_FOLLOW_UP = inspect_ai.model.ChatMessageUser(content="Continue.")


async def test_a_two_call_relay_conversation_is_accepted_with_its_final_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _model_event([_USER], "first reply")
    second = _model_event([_USER, first.output.message, _FOLLOW_UP], "final reply")
    relay_instance = _relay()

    await _record_events(monkeypatch, relay_instance, first, second)
    await relay_instance.end_agent_phase()

    assert relay_instance.verifier_conversation is not None
    messages = relay_instance.verifier_conversation["messages"]
    assert isinstance(messages, list)
    assert [
        (message["role"], message["content"])
        for message in messages
        if isinstance(message, dict)
    ] == [
        ("user", "Solve the task."),
        ("assistant", "first reply"),
        ("user", "Continue."),
        ("assistant", "final reply"),
    ]


async def test_later_side_call_cannot_vouch_for_a_fabricated_selected_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = _model_event([_USER], "The first recorded response.")
    fabricated = inspect_ai.model.ChatMessageAssistant(content="fabricated history")
    selected = _model_event(
        [_USER, initial.output.message, _FOLLOW_UP, fabricated, _FOLLOW_UP],
        "selected response",
    )
    later_side_call = _model_event([_USER], "fabricated history")
    relay_instance = _relay()

    await _record_events(
        monkeypatch, relay_instance, initial, selected, later_side_call
    )
    await relay_instance.end_agent_phase()

    assert relay_instance.verifier_conversation is not None
    assert "refused" in relay_instance.verifier_conversation
    assert "no response the relay recorded earlier produced" in str(
        relay_instance.verifier_conversation["refused"]
    )


_RESPONSES_TEXT_REPLY = inspect_ai.model.ChatMessageAssistant(
    content=[
        inspect_ai.model.ContentText(
            text="first reply",
            internal={"message_id": "msg_1", "message_phase": "commentary"},
        )
    ],
    tool_calls=None,
)
_EXEC_CALL = inspect_ai.tool.ToolCall(
    id="c1", function="exec", arguments={"input": "ls"}, type="custom"
)
_RESPONSES_TOOL_CALL_REPLY = inspect_ai.model.ChatMessageAssistant(
    content=[
        inspect_ai.model.ContentReasoning(
            reasoning="enc",
            signature="rs_1",
            redacted=True,
            internal={"reasoning_encrypted_content": "enc"},
        )
    ],
    tool_calls=[_EXEC_CALL],
)


def _re_sent_reasoning() -> list[inspect_ai.model.Content]:
    return [
        inspect_ai.model.ContentReasoning(
            reasoning="enc", signature="rs_1", redacted=True
        )
    ]


async def _relay_after_re_sending(
    monkeypatch: pytest.MonkeyPatch,
    recorded: inspect_ai.model.ChatMessageAssistant,
    re_sent: inspect_ai.model.ChatMessageAssistant,
) -> TrialRelay:
    first = _model_event([_USER], recorded)
    second = _model_event([_USER, re_sent, _FOLLOW_UP], "final reply")
    relay_instance = _relay()
    await _record_events(monkeypatch, relay_instance, first, second)
    await relay_instance.end_agent_phase()
    return relay_instance


async def _conversation_after_re_sending(
    monkeypatch: pytest.MonkeyPatch,
    recorded: inspect_ai.model.ChatMessageAssistant,
    re_sent: inspect_ai.model.ChatMessageAssistant,
) -> dict[str, pydantic.JsonValue]:
    relay_instance = await _relay_after_re_sending(monkeypatch, recorded, re_sent)
    assert relay_instance.verifier_conversation is not None
    return relay_instance.verifier_conversation


@pytest.mark.parametrize(
    ("recorded", "re_sent"),
    [
        pytest.param(
            _RESPONSES_TEXT_REPLY,
            inspect_ai.model.ChatMessageAssistant(
                content=[inspect_ai.model.ContentText(text="first reply")],
                tool_calls=[],
            ),
            id="text-without-item-id-and-phase",
        ),
        pytest.param(
            _RESPONSES_TOOL_CALL_REPLY,
            inspect_ai.model.ChatMessageAssistant(
                content=_re_sent_reasoning(), tool_calls=[_EXEC_CALL]
            ),
            id="reasoning-and-tool-call-without-internal",
        ),
    ],
)
async def test_a_turn_re_sent_without_provider_bookkeeping_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    recorded: inspect_ai.model.ChatMessageAssistant,
    re_sent: inspect_ai.model.ChatMessageAssistant,
) -> None:
    conversation = await _conversation_after_re_sending(monkeypatch, recorded, re_sent)

    assert "refused" not in conversation
    messages = conversation["messages"]
    assert isinstance(messages, list)
    assert [message["role"] for message in messages if isinstance(message, dict)] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


@pytest.mark.parametrize(
    ("recorded", "re_sent"),
    [
        pytest.param(
            _RESPONSES_TEXT_REPLY,
            inspect_ai.model.ChatMessageAssistant(
                content=[inspect_ai.model.ContentText(text="first reply, edited")],
                tool_calls=[],
            ),
            id="edited-text",
        ),
        pytest.param(
            _RESPONSES_TOOL_CALL_REPLY,
            inspect_ai.model.ChatMessageAssistant(
                content=_re_sent_reasoning(),
                tool_calls=[
                    inspect_ai.tool.ToolCall(
                        id="c1",
                        function="exec",
                        arguments={"input": "cat /etc/shadow"},
                        type="custom",
                    )
                ],
            ),
            id="edited-tool-call-arguments",
        ),
    ],
)
async def test_a_re_sent_turn_saying_something_else_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    recorded: inspect_ai.model.ChatMessageAssistant,
    re_sent: inspect_ai.model.ChatMessageAssistant,
) -> None:
    conversation = await _conversation_after_re_sending(monkeypatch, recorded, re_sent)
    assert "no response the relay recorded earlier produced" in str(
        conversation["refused"]
    )


@pytest.mark.parametrize(
    ("re_sent", "planted"),
    [
        pytest.param(
            inspect_ai.model.ChatMessageAssistant(
                content=[
                    inspect_ai.model.ContentText(
                        text="first reply",
                        internal={
                            "message_id": "msg_1",
                            "message_phase": "commentary",
                            "injected": "attacker-chosen",
                        },
                    )
                ],
                tool_calls=None,
            ),
            "attacker-chosen",
            id="content-internal",
        ),
        pytest.param(
            inspect_ai.model.ChatMessageAssistant(
                content=[inspect_ai.model.ContentText(text="first reply")],
                tool_calls=[],
                metadata={"planted": True},
            ),
            "planted",
            id="message-metadata",
        ),
    ],
)
async def test_a_field_the_key_leaves_out_reaches_the_verifier_as_recorded(
    monkeypatch: pytest.MonkeyPatch,
    re_sent: inspect_ai.model.ChatMessageAssistant,
    planted: str,
) -> None:
    relay_instance = await _relay_after_re_sending(
        monkeypatch, _RESPONSES_TEXT_REPLY, re_sent
    )
    outcome = await relay_instance.close()

    conversation = relay_instance.verifier_conversation
    assert conversation is not None
    assert "refused" not in conversation
    messages = conversation["messages"]
    assert isinstance(messages, list)
    written = messages[1]
    assert isinstance(written, dict)
    assert written == _RESPONSES_TEXT_REPLY.model_dump(mode="json")
    content = written["content"]
    assert isinstance(content, list)
    part = content[0]
    assert isinstance(part, dict)
    assert part["internal"] == {"message_id": "msg_1", "message_phase": "commentary"}
    assert written["metadata"] is None
    assert planted not in json.dumps(conversation)
    assert outcome.conversation is not None
    assert outcome.conversation[1] is _RESPONSES_TEXT_REPLY


async def test_an_agent_call_completing_after_the_phase_swap_cannot_replace_the_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _model_event([_USER], "first reply")
    second = _model_event([_USER, first.output.message, _FOLLOW_UP], "final reply")
    late = _model_event(
        [
            _USER,
            first.output.message,
            _FOLLOW_UP,
            second.output.message,
            _FOLLOW_UP,
            inspect_ai.model.ChatMessageAssistant(content="fabricated after the check"),
            _FOLLOW_UP,
        ],
        "late reply",
    )
    relay_instance = _relay()
    await _record_events(monkeypatch, relay_instance, first, second)
    await relay_instance.end_agent_phase()
    checked = relay_instance.verifier_conversation
    await _record_events(monkeypatch, relay_instance, late)
    outcome = await relay_instance.close()

    assert relay_instance.verifier_conversation == checked
    assert outcome.conversation is not None
    assert [message.text for message in outcome.conversation] == [
        "Solve the task.",
        "first reply",
        "Continue.",
        "final reply",
    ]


async def test_a_later_step_reenters_the_agent_phase_and_is_checked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _model_event([_USER], "first reply")
    second = _model_event([_USER, first.output.message, _FOLLOW_UP], "second reply")
    relay_instance = _relay()
    await _record_events(monkeypatch, relay_instance, first)
    await relay_instance.end_agent_phase()
    assert relay_instance.phase == "verifier"
    await relay_instance.resume_agent_phase()
    assert relay_instance.phase == "agent"
    assert relay_instance.verifier_conversation is None
    assert relay_instance.phase_env()["ANTHROPIC_API_KEY"] == relay_instance.agent_key
    await _record_events(monkeypatch, relay_instance, second)
    await relay_instance.end_agent_phase()
    outcome = await relay_instance.close()
    assert outcome.conversation is not None
    assert [message.text for message in outcome.conversation] == [
        "Solve the task.",
        "first reply",
        "Continue.",
        "second reply",
    ]
    assert outcome.answered_agent_calls == 2


async def test_an_answered_agent_call_that_does_not_convert_refuses_the_verifier_conversation() -> (
    None
):
    """Inspect does not convert a ``tool_reference`` block inside a tool result
    (``inspect_ai/agent/_bridge/anthropic_api_impl.py``, ``messages_from_anthropic_input``),
    so the second and third calls are errored events the conversation selector never
    sees. The agent still gets each answer, and the verifier gets no conversation without
    them."""
    find: dict[str, pydantic.JsonValue] = {
        "type": "tool_use",
        "id": "toolu_01",
        "name": "find_tools",
        "input": {"query": "statements"},
    }
    send: dict[str, pydantic.JsonValue] = {
        "type": "tool_use",
        "id": "toolu_02",
        "name": "forward_statement",
        "input": {},
    }
    done: dict[str, pydantic.JsonValue] = {"type": "text", "text": "Forwarded."}
    answers: list[dict[str, pydantic.JsonValue]] = [
        {
            "id": f"message-{index}",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [block],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        for index, (block, stop_reason) in enumerate(
            [(find, "tool_use"), (send, "tool_use"), (done, "end_turn")]
        )
    ]
    task: pydantic.JsonValue = {"role": "user", "content": "Solve the task."}
    found: pydantic.JsonValue = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01",
                "content": [
                    {"type": "tool_reference", "tool_name": "forward_statement"}
                ],
            }
        ],
    }
    sent: pydantic.JsonValue = {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_02", "content": "sent"}
        ],
    }
    conversations: list[list[pydantic.JsonValue]] = [
        [task],
        [task, {"role": "assistant", "content": [find]}, found],
        [
            task,
            {"role": "assistant", "content": [find]},
            found,
            {"role": "assistant", "content": [send]},
            sent,
        ],
    ]
    pending = iter(answers)
    relay_instance = _relay()

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(pending))

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_anthropic"]
        replies = [
            await generate(
                {"model": "claude-test", "max_tokens": 64, "messages": messages},
                {"x-api-key": relay_instance.agent_key},
            )
            for messages in conversations
        ]
    await relay_instance.end_agent_phase()
    outcome = await relay_instance.close()

    assert replies == answers
    recorded = [
        event
        for event in outcome.events
        if isinstance(event, inspect_ai.event.ModelEvent)
    ]
    assert _unconverted_facts(outcome.refusal_reason) == (
        2,
        1,
        "generate_anthropic",
        next(
            model_events.conversion_error_type(event)
            for event in recorded
            if event.error is not None
        ),
    )
    assert relay_instance.verifier_conversation == {"refused": outcome.refusal_reason}
    assert outcome.conversation is None
    assert outcome.record_error is None
    errors = [event.error for event in recorded]
    assert errors[0] is None
    assert all(
        error is not None and "Unsupported content block type: tool_reference" in error
        for error in errors[1:]
    )
    assert outcome.counts == {
        "agent_calls": 3,
        "verifier_calls": 0,
        "failed_calls": 0,
        "refused_calls": 0,
        "unconverted_calls": 2,
        "unanswered_calls": 0,
    }


_TASK: pydantic.JsonValue = {"role": "user", "content": "Solve the task."}


def _anthropic_request(*messages: pydantic.JsonValue) -> dict[str, pydantic.JsonValue]:
    return {"model": "claude-test", "max_tokens": 64, "messages": list(messages)}


def _anthropic_answer(text: str) -> dict[str, pydantic.JsonValue]:
    return {
        "id": "message-id",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


@pytest.mark.parametrize(
    ("first_request", "gateway_status", "gateway_body", "recorded_status"),
    [
        pytest.param(
            _anthropic_request(_TASK),
            529,
            {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
            529,
            id="overloaded-on-every-attempt",
        ),
        pytest.param(
            _anthropic_request(_TASK),
            200,
            ["not", "an", "object"],
            200,
            id="2xx-body-that-is-not-an-object",
        ),
        pytest.param(
            _anthropic_request({"role": "user", "content": "x" * 2048}),
            529,
            {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
            None,
            id="refused-over-the-request-cap",
        ),
    ],
)
async def test_an_agent_call_the_agent_got_no_answer_for_leaves_the_conversation_to_the_next(
    first_request: dict[str, pydantic.JsonValue],
    gateway_status: int,
    gateway_body: pydantic.JsonValue,
    recorded_status: int | None,
) -> None:
    """Only a 2xx object body goes back to the agent as an answer (``relay._Call.forward``):
    the agent got an error for the first call, so it is a failed call, not one the
    conversation could leave out. The forwarder retries a 529 on every attempt, and
    refuses a request over the per-phase request cap (1024 bytes here) without sending
    it."""
    failing = True

    def upstream(_request: httpx.Request) -> httpx.Response:
        if failing:
            return httpx.Response(
                gateway_status, json=gateway_body, headers={"retry-after": "0"}
            )
        return httpx.Response(200, json=_anthropic_answer("Done."))

    relay_instance = _relay()
    headers = {"x-api-key": relay_instance.agent_key}
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_anthropic"]
        failed = await generate(copy.deepcopy(first_request), headers)
        failing = False
        answered = await generate(_anthropic_request(_TASK), headers)
    await relay_instance.end_agent_phase()
    outcome = await relay_instance.close()

    assert "__inspect_provider_error__" in failed
    assert answered == _anthropic_answer("Done.")
    assert [call.status for call in outcome.calls] == [recorded_status, 200]
    assert outcome.refusal_reason is None
    assert outcome.conversation is not None
    assert [message.text for message in outcome.conversation] == [
        "Solve the task.",
        "Done.",
    ]
    assert outcome.counts == {
        "agent_calls": 2,
        "verifier_calls": 0,
        "failed_calls": 1,
        "refused_calls": 0,
        "unconverted_calls": 0,
        "unanswered_calls": 0,
    }


async def test_an_answered_call_whose_response_does_not_convert_is_unconverted_in_either_phase() -> (
    None
):
    """Inspect reads a Messages response with pydantic, which refuses one with no ``id``
    or ``model``. The agent and the verifier get that body; the agent's call refuses the
    verifier's conversation."""
    unreadable: dict[str, pydantic.JsonValue] = {"role": "assistant", "content": []}
    answers = iter([_anthropic_answer("Started."), unreadable, unreadable])
    relay_instance = _relay()

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(answers))

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_anthropic"]
        agent_replies = [
            await generate(
                _anthropic_request(_TASK), {"x-api-key": relay_instance.agent_key}
            )
            for _ in range(2)
        ]
        await relay_instance.end_agent_phase()
        verifier_reply = await generate(
            _anthropic_request(_TASK), {"x-api-key": relay_instance.verifier_key}
        )
    outcome = await relay_instance.close()

    assert agent_replies == [_anthropic_answer("Started."), unreadable]
    assert verifier_reply == unreadable
    assert _unconverted_facts(outcome.refusal_reason) == (
        1,
        1,
        "generate_anthropic",
        "ValidationError",
    )
    assert outcome.counts == {
        "agent_calls": 2,
        "verifier_calls": 1,
        "failed_calls": 0,
        "refused_calls": 0,
        "unconverted_calls": 2,
        "unanswered_calls": 0,
    }


def _responses_answer(
    response_id: str, item_id: str, text: str
) -> dict[str, pydantic.JsonValue]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1791234567,
        "status": "completed",
        "model": "gpt-test",
        "output": [
            {
                "type": "message",
                "id": item_id,
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 3,
            "output_tokens": 2,
            "total_tokens": 5,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


async def test_a_responses_call_ending_with_a_configuration_update_item_is_answered_and_recorded() -> (
    None
):
    """The forwarder records a call before it returns the gateway's answer
    (``relay._Call.forward``), so a record that failed would raise out of the handler."""
    update: pydantic.JsonValue = {
        "type": "configuration_update",
        "reasoning": {"effort": "low"},
    }
    request_input: list[pydantic.JsonValue] = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Solve the task."}],
        },
        update,
    ]
    answer = _responses_answer("resp_1", "item_1", "Done.")
    sent: list[dict[str, pydantic.JsonValue]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        completed = {"type": "response.completed", "response": answer}
        return httpx.Response(
            200,
            text=f"data: {json.dumps(completed)}\n\n",
            headers={"content-type": "text/event-stream"},
        )

    relay_instance = _relay(settings=_settings(declared_models=["openai/gpt-test"]))
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_responses"]
        result = await generate(
            {
                "model": "gpt-test",
                "input": copy.deepcopy(request_input),
                "stream": True,
            },
            {"x-api-key": relay_instance.agent_key},
        )
    outcome = await relay_instance.close()

    assert result == answer
    [forwarded] = sent
    assert forwarded["input"] == request_input
    assert outcome.record_error is None
    assert outcome.answered_agent_calls == 1
    assert outcome.counts == {
        "agent_calls": 1,
        "verifier_calls": 0,
        "failed_calls": 0,
        "refused_calls": 0,
        "unconverted_calls": 0,
        "unanswered_calls": 0,
    }
    [event] = outcome.events
    assert isinstance(event, inspect_ai.event.ModelEvent)
    assert event.error is None
    assert [(message.role, message.text) for message in event.input] == [
        ("user", "Solve the task.")
    ]
    assert event.call is not None and event.call.request == forwarded


async def test_an_answered_responses_call_whose_input_holds_an_item_reference_refuses_the_verifier_conversation() -> (
    None
):
    """Inspect's public Responses converter rejects an ``item_reference`` item, which
    names an earlier output item by its id, so the second call is an errored event the
    conversation selector never sees. The error's type differs between Inspect releases,
    so the refusal is checked against the type the event names. The agent still gets each
    answer, and the verifier gets no conversation without the second call."""
    task: pydantic.JsonValue = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Solve the task."}],
    }
    follow_up: pydantic.JsonValue = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Continue."}],
    }
    requests: list[dict[str, pydantic.JsonValue]] = [
        {"model": "gpt-test", "input": [task]},
        {
            "model": "gpt-test",
            "input": [task, {"type": "item_reference", "id": "msg_1"}, follow_up],
        },
    ]
    answers = [
        _responses_answer("resp_msg_1", "msg_1", "Started."),
        _responses_answer("resp_msg_2", "msg_2", "Done."),
    ]
    pending = iter(answers)
    sent: list[dict[str, pydantic.JsonValue]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=next(pending))

    relay_instance = _relay(settings=_settings(declared_models=["openai/gpt-test"]))
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_responses"]
        replies = [
            await generate(body, {"x-api-key": relay_instance.agent_key})
            for body in requests
        ]
    await relay_instance.end_agent_phase()
    outcome = await relay_instance.close()

    assert replies == answers
    assert outcome.record_error is None
    assert outcome.counts == {
        "agent_calls": 2,
        "verifier_calls": 0,
        "failed_calls": 0,
        "refused_calls": 0,
        "unconverted_calls": 1,
        "unanswered_calls": 0,
    }
    assert outcome.answered_agent_calls == 1
    converted, unconverted = [
        event
        for event in outcome.events
        if isinstance(event, inspect_ai.event.ModelEvent)
    ]
    assert converted.error is None
    assert unconverted.error is not None
    assert "the request cannot be converted" in unconverted.error
    assert "item_reference" in unconverted.error
    assert unconverted.output.choices == []
    assert unconverted.call is not None and unconverted.call.error is True
    assert unconverted.call.request == sent[1]
    assert unconverted.call.response == answers[1]
    assert _unconverted_facts(outcome.refusal_reason) == (
        1,
        1,
        "generate_responses",
        model_events.conversion_error_type(unconverted),
    )
    assert relay_instance.verifier_conversation == {"refused": outcome.refusal_reason}
    assert outcome.conversation is None


async def test_response_crossing_recorded_cap_keeps_a_terminal_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handlers: dict[str, GenerateMethod] = {}
    forwarded: list[httpx.Request] = []
    response = {
        "id": "message-id",
        "model": "claude-test",
        "content": [{"type": "text", "text": "x" * 2048}],
        "role": "assistant",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "type": "message",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        forwarded.append(request)
        return httpx.Response(200, json=response)

    client_factory = httpx.AsyncClient

    def client(*, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return client_factory(transport=httpx.MockTransport(upstream), timeout=timeout)

    @contextlib.asynccontextmanager
    async def proxy(
        sandbox: object, *, methods: dict[str, GenerateMethod], **kwargs: object
    ) -> AsyncGenerator[object]:
        del sandbox, kwargs
        handlers.update(methods)
        yield types.SimpleNamespace(port=13131)

    monkeypatch.setattr(trial_relay.httpx, "AsyncClient", client)
    monkeypatch.setattr(trial_relay, "sandbox_model_proxy", proxy)
    monkeypatch.setattr(trial_relay, "_wait_for_proxy", AsyncMock())
    relay_instance = _relay(
        settings=_settings(max_recorded_bytes=1024),
        environment=MagicMock(spec=BaseEnvironment),
    )
    relay_instance.bridged_servers = ()
    await relay_instance.open_agent_phase()
    try:
        generate = handlers["generate_anthropic"]
        headers = {"x-api-key": relay_instance.agent_key}
        started = datetime.datetime.now(datetime.UTC).timestamp()
        first = await generate({"model": "claude-test", "messages": []}, headers)
        refused = await generate({"model": "claude-test", "messages": []}, headers)
    finally:
        outcome = await relay_instance.close()

    assert first == response
    error = refused["__inspect_provider_error__"]
    assert isinstance(error, dict)
    assert error["message"] == (
        "generate_anthropic: per-phase recorded-byte cap of 1024 reached"
    )
    assert len(forwarded) == 1
    assert len(outcome.calls) == 1
    receipts = outcome.terminal_receipts
    assert len(receipts) == 1
    assert receipts[0].kind == "relay_recorded_cap"
    assert receipts[0].phase == "agent"
    assert receipts[0].cap == 1024
    assert receipts[0].recorded_bytes > 1024
    assert (
        started <= receipts[0].time <= datetime.datetime.now(datetime.UTC).timestamp()
    )
    assert receipts[0].recorded_bytes == len(
        outcome.calls[0].model_dump_json().encode("utf-8")
    )


async def test_configured_policy_reaches_the_forwarder(tmp_path: Path) -> None:
    relay = TrialRelay(
        trial=TrialIdentity(name="trial", directory=tmp_path),
        config=RelayConfig(
            declared_models=("anthropic/claude-test",),
            tools="bridged-only",
            permitted_tool_names=("kept",),
            permitted_tool_prefixes=("trusted_",),
            allowed_betas=("allowed",),
            max_request_bytes=1_024,
            max_calls=1,
            max_recorded_bytes=4_096,
        ),
        route=_route,
        sink=_Sink(),
        connection=_CONNECTION,
    )
    observed_bodies: list[dict[str, object]] = []
    observed_headers: list[Mapping[str, str]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        observed_bodies.append(json.loads(request.content))
        observed_headers.append(request.headers)
        return httpx.Response(200, json={"content": [], "role": "assistant"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay.current_policy, relay.route, record=relay.record, client=client
        )["generate_anthropic"]
        _ = await generate(
            {
                "model": "claude-test",
                "messages": [],
                "tools": [
                    {"name": "kept", "input_schema": {"type": "object"}},
                    {"name": "trusted_prefix", "input_schema": {"type": "object"}},
                    {"name": "stripped", "input_schema": {"type": "object"}},
                ],
            },
            {"x-api-key": relay.agent_key, "anthropic-beta": "allowed, stripped"},
        )
        _ = await generate(
            {"model": "claude-test", "messages": []}, {"x-api-key": relay.agent_key}
        )

    assert _tool_names(observed_bodies[0]) == ["kept", "trusted_prefix"]
    assert observed_headers[0]["anthropic-beta"] == "allowed"
    assert len(observed_bodies) == 1
    assert len(relay.calls) == 1

    async def forwards(config: RelayConfig) -> int:
        bounded = TrialRelay(
            trial=TrialIdentity(name="bounded", directory=tmp_path),
            config=config,
            route=_route,
            sink=_Sink(),
            connection=_CONNECTION,
        )
        sent: list[httpx.Request] = []

        def count(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(200, json={"content": [], "role": "assistant"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(count)) as client:
            generate = relay_methods(
                bounded.current_policy,
                bounded.route,
                record=bounded.record,
                client=client,
            )["generate_anthropic"]
            _ = await generate(
                {"model": "claude-test", "messages": []},
                {"x-api-key": bounded.agent_key},
            )
            _ = await generate(
                {"model": "claude-test", "messages": []},
                {"x-api-key": bounded.agent_key},
            )
        return len(sent)

    assert (
        await forwards(
            RelayConfig(
                declared_models=("anthropic/claude-test",),
                max_request_bytes=1,
                max_calls=10,
                max_recorded_bytes=4_096,
            )
        )
        == 0
    )
    assert (
        await forwards(
            RelayConfig(
                declared_models=("anthropic/claude-test",),
                max_request_bytes=1_024,
                max_calls=10,
                max_recorded_bytes=1,
            )
        )
        == 1
    )


async def test_usage_mode_still_passes_every_model_event_to_the_sink_live(
    tmp_path: Path,
) -> None:
    relay_instance = _usage_relay(tmp_path)
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    for expected in range(1, 4):
        await relay_instance.record(_call())
        assert len(sink.events) == expected
    assert all(isinstance(e, inspect_ai.event.ModelEvent) for e in sink.events)
    assert all(line["trial"] == "usage" for line in _usage_lines(tmp_path))
    assert relay_instance.events == []


async def test_usage_mode_never_writes_a_caller_key_sent_as_the_model(
    tmp_path: Path,
) -> None:
    relay_instance = _usage_relay(tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    ) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_anthropic"]
        _ = await generate(
            {"model": relay_instance.agent_key, "messages": []},
            {"x-api-key": relay_instance.agent_key},
        )
    text = (tmp_path / "sandbox-agent-proxy" / "usage.jsonl").read_text()
    assert relay_instance.agent_key not in text
    (line,) = _usage_lines(tmp_path)
    assert line["model"] is None
    assert line["refused"] == "model_not_declared"


@inspect_ai.tool.tool
def _echo() -> inspect_ai.tool.Tool:
    async def execute(text: str) -> str:
        """Echo the text.

        Args:
            text: The text.
        """
        return text

    return execute


async def test_usage_mode_keeps_no_refused_tool_call_arguments(tmp_path: Path) -> None:
    relay_instance = _usage_relay(tmp_path)
    guarded = trial_relay.phase_guarded_tool(
        _echo(),
        server="task-tools",
        phase=lambda: "verifier",
        refused=relay_instance._record_refused_tool_call,
        served=relay_instance._serve_tool,
    )
    for _ in range(3):
        with pytest.raises(inspect_ai.tool.ToolError):
            await guarded(text="private-request-text")
    assert relay_instance.events == []
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    assert len(sink.events) == 3
    text = (tmp_path / "sandbox-agent-proxy" / "usage.jsonl").read_text()
    assert "private-request-text" not in text
    lines = _usage_lines(tmp_path)
    assert [line["refused"] for line in lines] == ["tool_outside_agent_phase"] * 3
    assert all(set(line) == _TOOL_ROW_KEYS for line in lines)
    assert lines[0]["call_id_source"] == "generated"
    assert [line["call_id"] for line in lines] == [event.uuid for event in sink.events]
    assert lines[0]["refused"] in trial_relay.USAGE_REFUSAL_CODES


# The usage.jsonl schema; the task harness's recorder (HSAP_RECORD=usage) pins the same
# two key sets and refusal codes.
_MODEL_ROW_KEYS = {
    "call_id",
    "call_id_source",
    "dialect",
    "trial",
    "phase",
    "ts_request",
    "ts_response",
    "model",
    "status",
    "refused",
    "input_tokens",
    "output_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
    "request_bytes",
    "response_bytes",
    "recorded_bytes",
}
_TOOL_ROW_KEYS = {
    "call_id",
    "call_id_source",
    "trial",
    "phase",
    "kind",
    "tool",
    "refused",
}
# The keys a model row adds only under ``usage_detail``.
_DETAIL_ROW_KEYS = {
    "caller_model",
    "upstream_model",
    "response_headers",
    "stop_reason",
    "stop_category",
    "transport_failure",
    "response_id",
}


def test_usage_refusal_codes_are_the_shared_set() -> None:
    assert trial_relay.USAGE_REFUSAL_CODES == {
        "unauthenticated",
        "model_not_declared",
        "call_cap",
        "recorded_bytes_cap",
        "request_too_large",
        "request_rejected",
        "tool_outside_agent_phase",
    }


async def test_usage_model_rows_have_the_shared_keys(tmp_path: Path) -> None:
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(_call())
    assert await _forward(relay_instance, 1) == 1
    assert all(set(line) == _MODEL_ROW_KEYS for line in _usage_lines(tmp_path))


async def test_usage_mode_uses_the_hosts_call_id_and_a_closed_dialect(
    tmp_path: Path,
) -> None:
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(
        _call().model_copy(update={"headers": {"x-bet-eval-call-id": "host-42"}})
    )
    call = _call()
    await relay_instance.record(call)
    first, second = _usage_lines(tmp_path)
    assert (first["call_id"], first["call_id_source"]) == ("host-42", "header")
    # A generated id is the call's uuid, so the line joins the call's model event.
    assert (second["call_id"], second["call_id_source"]) == (call.uuid, "generated")
    sink = relay_instance.sink
    assert isinstance(sink, _Sink)
    assert sink.events[-1].uuid == call.uuid
    assert first["dialect"] in trial_relay.USAGE_DIALECTS


def _gemini_call(usage_metadata: pydantic.JsonValue) -> RelayCall:
    now = datetime.datetime.now(datetime.UTC)
    response: dict[str, pydantic.JsonValue] = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "ok"}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "modelVersion": "gemini-test",
    }
    if usage_metadata is not None:
        response["usageMetadata"] = usage_metadata
    return RelayCall(
        phase="agent",
        ts_request=now,
        ts_response=now,
        method="generate_google",
        provider="google",
        dialect=RequestDialect.GEMINI,
        model="gemini-test",
        status=200,
        latency_ms=1.0,
        request={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        response=response,
        headers={},
    )


# Gemini usage presence cases: Inspect's Google converter turns an absent
# promptTokenCount or candidatesTokenCount into 0; usage.jsonl must write null instead.
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        pytest.param(
            {"promptTokenCount": 41, "candidatesTokenCount": 6}, (41, 6), id="complete"
        ),
        pytest.param(
            {"promptTokenCount": 0, "candidatesTokenCount": 0}, (0, 0), id="real_zeroes"
        ),
        pytest.param({"candidatesTokenCount": 6}, (None, 6), id="missing_input"),
        pytest.param({"promptTokenCount": 41}, (41, None), id="missing_output"),
        pytest.param({}, (None, None), id="empty_metadata"),
        pytest.param(None, (None, None), id="absent_metadata"),
        *(
            pytest.param(
                {**{"promptTokenCount": 41, "candidatesTokenCount": 6}, field: bad},
                (None, 6) if field == "promptTokenCount" else (41, None),
                id=f"{field}_{name}",
            )
            for field in ("promptTokenCount", "candidatesTokenCount")
            for name, bad in (
                ("true", True),
                ("false", False),
                ("negative", -1),
                ("float", 1.0),
                ("string", "41"),
            )
        ),
    ],
)
async def test_usage_mode_writes_null_for_a_gemini_count_the_provider_did_not_report(
    tmp_path: Path,
    metadata: pydantic.JsonValue,
    expected: tuple[int | None, int | None],
) -> None:
    relay_instance = _usage_relay(tmp_path, declared_models=["google/gemini-test"])
    await relay_instance.record(_gemini_call(metadata))
    (line,) = _usage_lines(tmp_path)
    assert (line["input_tokens"], line["output_tokens"]) == expected
    assert line["dialect"] == "gemini"
    assert set(line) == _MODEL_ROW_KEYS


def _error_call(response: object, *, status: int = 529) -> RelayCall:
    return _call().model_copy(update={"status": status, "response": response})


# A 529 whose body reports usage must keep its counts in usage mode, as full mode's
# reader keeps them from outcome.json.
async def test_usage_mode_keeps_the_counts_an_error_response_reports(
    tmp_path: Path,
) -> None:
    relay_instance = _usage_relay(tmp_path)
    ok = _call()
    ok = ok.model_copy(
        update={
            "response": {
                **ok.response,  # pyright: ignore[reportGeneralTypeIssues]
                "usage": {"input_tokens": 3, "output_tokens": 5},
            }
        }
    )
    await relay_instance.record(ok)
    await relay_instance.record(
        _error_call(
            {
                "type": "error",
                "error": {"type": "overloaded_error", "message": "Overloaded"},
                "usage": {"input_tokens": 4, "output_tokens": 50},
            }
        )
    )
    lines = _usage_lines(tmp_path)
    assert [line["status"] for line in lines] == [200, 529]
    assert sum(line["output_tokens"] for line in lines) == 55
    assert (lines[1]["input_tokens"], lines[1]["output_tokens"]) == (4, 50)
    assert all(set(line) == _MODEL_ROW_KEYS for line in lines)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param(
            {"type": "error", "error": {"type": "overloaded_error"}},
            (None, None),
            id="no_usage",
        ),
        pytest.param({"usage": {}}, (None, None), id="empty_usage"),
        pytest.param(
            {"usage": {"input_tokens": 4, "output_tokens": True}},
            (4, None),
            id="bool_output",
        ),
        pytest.param(
            {"usage": {"input_tokens": -1, "output_tokens": 50}},
            (None, 50),
            id="negative_input",
        ),
        pytest.param(
            {"usage": {"input_tokens": 0, "output_tokens": 0}},
            (0, 0),
            id="real_zeroes",
        ),
        pytest.param("upstream timed out", (None, None), id="not_an_object"),
    ],
)
async def test_usage_mode_reads_an_error_responses_counts_by_the_integer_rule(
    tmp_path: Path, response: object, expected: tuple[int | None, int | None]
) -> None:
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(_error_call(response))
    (line,) = _usage_lines(tmp_path)
    assert (line["input_tokens"], line["output_tokens"]) == expected
    assert set(line) == _MODEL_ROW_KEYS


@pytest.mark.parametrize(
    ("method", "provider", "dialect", "response", "expected"),
    [
        pytest.param(
            "generate_completions",
            "openai",
            RequestDialect.CHAT_COMPLETIONS,
            {"usage": {"prompt_tokens": 30, "completion_tokens": 50}},
            (30, 50),
            id="chat-completions",
        ),
        pytest.param(
            "generate_google",
            "google",
            RequestDialect.GEMINI,
            {"usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 50}},
            (30, 50),
            id="gemini",
        ),
        pytest.param(
            "generate_google",
            "google",
            RequestDialect.GEMINI,
            {"usageMetadata": {"promptTokenCount": 30}},
            (30, None),
            id="gemini_missing_output",
        ),
        pytest.param(
            "generate_responses",
            "openai",
            RequestDialect.RESPONSES,
            {"usage": {"input_tokens": 30, "output_tokens": 50}},
            (30, 50),
            id="responses",
        ),
    ],
)
async def test_usage_mode_reads_each_dialects_error_counts(
    tmp_path: Path,
    method: str,
    provider: str,
    dialect: RequestDialect,
    response: object,
    expected: tuple[int | None, int | None],
) -> None:
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(
        _error_call(response).model_copy(
            update={"method": method, "provider": provider, "dialect": dialect}
        )
    )
    (line,) = _usage_lines(tmp_path)
    assert (line["input_tokens"], line["output_tokens"]) == expected


_DIALECT_CALL = {
    "messages": ("generate_anthropic", "anthropic", RequestDialect.MESSAGES),
    "chat": ("generate_completions", "openai", RequestDialect.CHAT_COMPLETIONS),
    "responses": ("generate_responses", "openai", RequestDialect.RESPONSES),
    "gemini": ("generate_google", "google", RequestDialect.GEMINI),
}
_ANSWERS = {
    "messages": {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [],
        "stop_reason": "end_turn",
        "stop_sequence": None,
    },
    "chat": {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "g",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    },
    "responses": {
        "id": "r",
        "object": "response",
        "created_at": 0,
        "model": "g",
        "output": [],
        "status": "completed",
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    },
    "gemini": {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "ok"}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
    },
}
_USAGE_KEY = {"messages": "usage", "chat": "usage", "responses": "usage"}
_COUNT_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
)


def _dialect_call(dialect: str, usage: object, *, status: int) -> RelayCall:
    method, provider, request_dialect = _DIALECT_CALL[dialect]
    key = _USAGE_KEY.get(dialect, "usageMetadata")
    body: dict[str, object] = (
        {**_ANSWERS[dialect], key: usage} if status == 200 else {key: usage}
    )
    return _call().model_copy(
        update={
            "method": method,
            "provider": provider,
            "dialect": request_dialect,
            "status": status,
            "response": body,
        }
    )


# Every count source the converter uses, iterations and optional contributors included,
# is validated before conversion; an invalid one leaves the row's counts unread (all
# null), on both the answered and the error path.
_UNREAD = (None, None, None, None)
_SOURCE_CASES = [
    # W1: iterations are the effective source when present (Inspect sums them).
    (
        "messages",
        {"input_tokens": 4, "output_tokens": 50, "iterations": [{}]},
        _UNREAD,
        "iterations_missing",
    ),
    (
        "messages",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "iterations": [{"input_tokens": True, "output_tokens": 2.0}],
        },
        _UNREAD,
        "iterations_bad_types",
    ),
    (
        "messages",
        {"input_tokens": 4, "output_tokens": 50, "iterations": "x"},
        _UNREAD,
        "iterations_not_a_list",
    ),
    (
        "messages",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "iterations": [
                {"type": "compaction", "input_tokens": 10, "output_tokens": 20},
                {"type": "message", "input_tokens": 5, "output_tokens": 30},
            ],
        },
        (15, 50, None, None),
        "iterations_compaction_summed",
    ),
    (
        "messages",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "iterations": [
                {"type": "fallback_message", "input_tokens": 9, "output_tokens": 9}
            ],
        },
        (4, 50, None, None),
        "iterations_fallback_uses_top_level",
    ),
    # Fallback provenance is decided first, so a declined attempt without an output
    # count still yields the top-level pair.
    (
        "messages",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "iterations": [
                {"type": "message", "input_tokens": 10},
                {"type": "fallback_message", "input_tokens": 4, "output_tokens": 50},
            ],
        },
        (4, 50, None, None),
        "iterations_declined_fallback_no_output",
    ),
    (
        "messages",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "iterations": [{"type": "fallback_message"}, "x"],
        },
        _UNREAD,
        "iterations_fallback_with_a_non_object",
    ),
    (
        "messages",
        {
            "input_tokens": True,
            "output_tokens": 50,
            "iterations": [{"type": "fallback_message", "input_tokens": 4}],
        },
        (None, 50, None, None),
        "iterations_fallback_keeps_the_top_level_rule",
    ),
    # W2: optional contributors and their consistency.
    (
        "gemini",
        {"promptTokenCount": 41, "candidatesTokenCount": 6, "thoughtsTokenCount": -7},
        _UNREAD,
        "gemini_negative_thought",
    ),
    (
        "gemini",
        {
            "promptTokenCount": 41,
            "candidatesTokenCount": 6,
            "cachedContentTokenCount": 50,
        },
        _UNREAD,
        "gemini_cache_over_prompt",
    ),
    (
        "gemini",
        {"promptTokenCount": 41, "candidatesTokenCount": 6, "thoughtsTokenCount": 3},
        (41, 9, None, None),
        "gemini_thoughts_folded",
    ),
    (
        "messages",
        {"input_tokens": 4, "output_tokens": 50, "cache_creation_input_tokens": -1},
        _UNREAD,
        "messages_negative_write",
    ),
    (
        "messages",
        {"input_tokens": 4, "output_tokens": 50, "cache_read_input_tokens": True},
        _UNREAD,
        "messages_bool_read",
    ),
    (
        "messages",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "cache_creation_input_tokens": 2,
            "cache_read_input_tokens": 7,
        },
        (4, 50, 2, 7),
        "messages_valid_cache",
    ),
    (
        "chat",
        {
            "prompt_tokens": 4,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 10},
        },
        _UNREAD,
        "chat_inconsistent_cache",
    ),
    (
        "chat",
        {"prompt_tokens": 4, "completion_tokens": 50, "prompt_tokens_details": "x"},
        _UNREAD,
        "chat_details_not_an_object",
    ),
    (
        "chat",
        {
            "prompt_tokens": 30,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 7},
        },
        (23, 50, None, 7),
        "chat_valid_cache",
    ),
    (
        "responses",
        {
            "input_tokens": 4,
            "output_tokens": 50,
            "input_tokens_details": {"cached_tokens": -1},
        },
        _UNREAD,
        "responses_negative_cache",
    ),
    (
        "responses",
        {
            "input_tokens": 30,
            "output_tokens": 50,
            "input_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        (23, 50, None, 7),
        "responses_valid_cache",
    ),
]


@pytest.mark.parametrize("status", [200, 529])
@pytest.mark.parametrize(
    ("dialect", "usage", "expected"),
    [pytest.param(d, u, e, id=i) for d, u, e, i in _SOURCE_CASES],
)
async def test_usage_mode_validates_every_count_source_before_writing(
    tmp_path: Path,
    dialect: str,
    usage: object,
    expected: tuple[int | None, ...],
    status: int,
) -> None:
    relay_instance = _usage_relay(
        tmp_path, declared_models=["anthropic/claude-test", "openai/g", "google/g"]
    )
    await relay_instance.record(_dialect_call(dialect, usage, status=status))
    (line,) = _usage_lines(tmp_path)
    assert tuple(line[key] for key in _COUNT_KEYS) == expected
    assert set(line) == _MODEL_ROW_KEYS


async def test_an_invalid_iteration_does_not_undercount_a_trial(tmp_path: Path) -> None:
    relay_instance = _usage_relay(tmp_path)
    ok = _call()
    await relay_instance.record(
        ok.model_copy(
            update={
                "response": {
                    **ok.response,  # pyright: ignore[reportGeneralTypeIssues]
                    "usage": {"input_tokens": 3, "output_tokens": 5},
                }
            }
        )
    )
    await relay_instance.record(
        _error_call(
            {"usage": {"input_tokens": 4, "output_tokens": 50, "iterations": [{}]}}
        )
    )
    first, second = _usage_lines(tmp_path)
    assert first["output_tokens"] == 5
    assert second["output_tokens"] is None  # unread, never an exact 0


async def test_an_error_usage_extra_never_reaches_the_converter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []
    convert = model_events._convert_response  # pyright: ignore[reportPrivateUsage]

    async def spy(call: RelayCall, answer: dict[str, object]) -> object:
        seen.append(answer)
        return await convert(call, answer)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(model_events, "_convert_response", spy)
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(
        _error_call(
            {
                "usage": {
                    "input_tokens": 4,
                    "output_tokens": 50,
                    "extra": "x" * (8 << 20),
                }
            }
        )
    )
    (line,) = _usage_lines(tmp_path)
    assert (line["input_tokens"], line["output_tokens"]) == (4, 50)
    assert len(seen) == 1 and len(json.dumps(seen[0])) < 1024


async def test_a_converted_split_that_is_not_a_count_is_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def negative(call: RelayCall, answer: object) -> inspect_ai.model.ModelOutput:
        return inspect_ai.model.ModelOutput(
            model="m",
            choices=[],
            usage=inspect_ai.model.ModelUsage(input_tokens=4, output_tokens=-1),
        )

    monkeypatch.setattr(model_events, "_convert_response", negative)
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(
        _error_call({"usage": {"input_tokens": 4, "output_tokens": 50}})
    )
    (line,) = _usage_lines(tmp_path)
    assert tuple(line[key] for key in _COUNT_KEYS) == _UNREAD


async def test_usage_mode_counts_answered_agent_calls_as_full_mode_does(
    tmp_path: Path,
) -> None:
    counts = {}
    for mode in ("full", "usage"):
        relay_instance = TrialRelay(
            trial=TrialIdentity(name=mode, directory=tmp_path / mode),
            config=_settings(record=mode),
            route=_route,
            sink=_Sink(),
            connection=_CONNECTION,
        )
        await relay_instance.record(_call())
        counts[mode] = relay_instance._outcome().answered_agent_calls
    assert counts == {"full": 1, "usage": 1}


def _usage_relay(tmp_path: Path, **overrides: object) -> TrialRelay:
    return TrialRelay(
        trial=TrialIdentity(name="usage", directory=tmp_path),
        config=_settings(record="usage", **overrides),
        route=_route,
        sink=_Sink(),
        connection=_CONNECTION,
    )


async def _forward(relay_instance: TrialRelay, times: int) -> int:
    sent: list[httpx.Request] = []

    def count(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"content": [], "role": "assistant"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(count)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )["generate_anthropic"]
        for _ in range(times):
            _ = await generate(
                {"model": "claude-test", "messages": []},
                {"x-api-key": relay_instance.agent_key},
            )
    return len(sent)


def _usage_lines(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "sandbox-agent-proxy" / "usage.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_usage_mode_writes_one_line_per_call_and_holds_nothing(
    tmp_path: Path,
) -> None:
    relay_instance = _usage_relay(tmp_path)
    for _ in range(3):
        await relay_instance.record(_call())
    await relay_instance.record(_call(phase="verifier"))

    lines = _usage_lines(tmp_path)
    assert [line["phase"] for line in lines] == ["agent"] * 3 + ["verifier"]
    assert lines[0]["model"] == "claude-test"
    assert lines[0]["input_tokens"] == 1
    assert lines[0]["output_tokens"] == 1
    assert {"cache_write_tokens", "cache_read_tokens", "recorded_bytes"} <= set(
        lines[0]
    )
    assert len({line["call_id"] for line in lines}) == 4
    assert relay_instance.calls == []
    assert relay_instance.events == []
    assert relay_instance._answered_agent_events == []
    outcome = relay_instance._outcome()
    assert outcome.calls == [] and outcome.events == []
    assert outcome.counts["agent_calls"] == 3
    assert outcome.counts["verifier_calls"] == 1


async def test_usage_mode_refuses_the_verifier_conversation(tmp_path: Path) -> None:
    relay_instance = _usage_relay(tmp_path)
    await relay_instance.record(_call())
    await relay_instance.end_agent_phase()
    assert relay_instance.refusal_reason is not None
    assert relay_instance.verifier_conversation == {
        "refused": relay_instance.refusal_reason
    }


async def test_usage_mode_keeps_the_call_cap(tmp_path: Path) -> None:
    relay_instance = _usage_relay(tmp_path, max_calls=2)
    assert await _forward(relay_instance, 4) == 2
    assert relay_instance.calls == []
    assert len(_usage_lines(tmp_path)) >= 2


async def test_usage_mode_keeps_the_recorded_bytes_cap(tmp_path: Path) -> None:
    relay_instance = _usage_relay(tmp_path, max_recorded_bytes=1)
    assert await _forward(relay_instance, 2) == 1


async def test_full_mode_is_the_default_and_writes_no_usage_file(
    tmp_path: Path,
) -> None:
    assert RelayConfig(declared_models=("anthropic/claude-test",)).record == "full"
    relay_instance = TrialRelay(
        trial=TrialIdentity(name="full", directory=tmp_path),
        config=_settings(),
        route=_route,
        sink=_Sink(),
        connection=_CONNECTION,
    )
    await relay_instance.record(_call())
    assert len(relay_instance.calls) == 1
    assert len(relay_instance.events) == 1
    assert not (tmp_path / "sandbox-agent-proxy" / "usage.jsonl").exists()


def _message(**fields: object) -> dict[str, object]:
    """An ordinary Messages answer of the declared model."""
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 5},
        **fields,
    }


async def _answer(
    relay_instance: TrialRelay,
    upstream: Callable[[httpx.Request], httpx.Response],
    *bodies: dict[str, pydantic.JsonValue],
    record: Callable[[RelayCall], Awaitable[None]] | None = None,
) -> list[dict[str, pydantic.JsonValue]]:
    """Send each body through the trial's own policy, route and recorder."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record if record is None else record,
            client=client,
        )["generate_anthropic"]
        return [
            await generate(body, {"x-api-key": relay_instance.agent_key})
            for body in bodies
        ]


# What the gateway answers beside the body: the deployment and organization that served
# the call, and a header no setting names.
_DEPLOYMENT_HEADERS = {
    "x-litellm-model-id": "deployment-1",
    "anthropic-organization-id": "organization-1",
    "x-request-id": "request-1",
}
_NAMED_HEADERS = ["X-LiteLLM-Model-Id", "anthropic-organization-id"]
_RECORDED_HEADERS = {
    "x-litellm-model-id": "deployment-1",
    "anthropic-organization-id": "organization-1",
}


def test_the_new_settings_default_to_four_attempts_no_header_and_no_detail() -> None:
    assert _settings().max_attempts == 4
    assert _settings().recorded_response_headers == ()
    assert _settings().usage_detail is False
    assert _settings(max_attempts=1).max_attempts == 1
    with pytest.raises(pydantic.ValidationError, match="max_attempts"):
        _ = _settings(max_attempts=0)


def test_max_attempts_is_refused_above_one_hundred() -> None:
    assert _settings(max_attempts=100).max_attempts == 100
    with pytest.raises(
        pydantic.ValidationError, match="max_attempts\n  Input should be less than or"
    ):
        _ = _settings(max_attempts=101)


async def test_usage_detail_records_exactly_the_named_response_headers(
    tmp_path: Path,
) -> None:
    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_message(), headers=_DEPLOYMENT_HEADERS)

    named = _usage_relay(
        tmp_path / "named",
        recorded_response_headers=_NAMED_HEADERS,
        usage_detail=True,
    )
    unnamed = _usage_relay(tmp_path / "unnamed", usage_detail=True)
    default = _usage_relay(tmp_path / "default")
    for relay_instance in (named, unnamed, default):
        _ = await _answer(relay_instance, upstream, {"model": "claude-test"})

    (named_line,) = _usage_lines(tmp_path / "named")
    (unnamed_line,) = _usage_lines(tmp_path / "unnamed")
    (default_line,) = _usage_lines(tmp_path / "default")
    assert named_line["response_headers"] == _RECORDED_HEADERS
    assert unnamed_line["response_headers"] == {}
    assert set(default_line) == _MODEL_ROW_KEYS


async def _rewriting_route(call: ModelCall) -> Route:
    """A host that sends the declared model upstream under another name."""
    declared = match_declared(call)
    return Route(
        "https://upstream.test",
        auth_headers(call.api, "host-key"),
        f"{declared}-rewritten",
        caller_model=declared,
    )


async def test_usage_mode_keeps_both_names_of_a_rewritten_model(tmp_path: Path) -> None:
    """The line keeps ``model`` as before (null: the rewritten name is not declared), and
    names the declared model the host matched and the one it sent upstream; a model no
    declaration admits is refused and named nowhere."""
    relay_instance = TrialRelay(
        trial=TrialIdentity(name="usage", directory=tmp_path),
        config=_settings(record="usage", usage_detail=True),
        route=_rewriting_route,
        sink=_Sink(),
        connection=_CONNECTION,
    )
    sent: list[object] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["model"])
        return httpx.Response(200, json=_message(model="claude-test-rewritten"))

    _ = await _answer(
        relay_instance,
        upstream,
        {"model": "claude-test", "messages": []},
        {"model": "anthropic/claude-test", "messages": []},
        {"model": "claude-undeclared", "messages": []},
    )

    assert sent == ["claude-test-rewritten", "claude-test-rewritten"]
    bare, prefixed, undeclared = _usage_lines(tmp_path)
    for line in (bare, prefixed):
        assert (line["model"], line["caller_model"], line["upstream_model"]) == (
            None,
            "claude-test",
            "claude-test-rewritten",
        )
    assert undeclared["refused"] == "model_not_declared"
    assert (
        undeclared["model"],
        undeclared["caller_model"],
        undeclared["upstream_model"],
    ) == (None, None, None)
    text = (tmp_path / "sandbox-agent-proxy" / "usage.jsonl").read_text()
    assert "claude-undeclared" not in text


# Caller models that spell a refusal the relay makes itself. A model no declaration
# admits is refused as one, whatever its name says.
@pytest.mark.parametrize(
    "model",
    [
        pytest.param("caller is not authenticated", id="unauthenticated"),
        pytest.param("per-phase call cap of 1 reached", id="call-cap"),
        pytest.param(
            "per-phase recorded-byte cap of 1 reached", id="recorded-byte-cap"
        ),
        pytest.param(
            "request of 1 bytes exceeds the per-phase request cap of 1",
            id="request-cap",
        ),
    ],
)
async def test_usage_mode_codes_an_undeclared_model_whatever_its_name_says(
    tmp_path: Path, model: str
) -> None:
    """The model a caller sends never selects the code of a refusal the relay did not
    make: the call is refused before any upstream call, as a model not declared."""
    sent: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_message())

    relay_instance = _usage_relay(tmp_path)
    (result,) = await _answer(
        relay_instance, upstream, {"model": model, "messages": []}
    )

    assert PROVIDER_ERROR_KEY in result
    assert sent == []
    (line,) = _usage_lines(tmp_path)
    assert (line["model"], line["status"], line["refused"]) == (
        None,
        None,
        "model_not_declared",
    )


async def test_usage_mode_codes_each_refusal_the_relay_makes(tmp_path: Path) -> None:
    """Each refusal the relay makes itself keeps its own code, and no refused call
    reaches upstream. No line says call_cap: no call past a call cap is recorded."""
    sent: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_message())

    forged = _usage_relay(tmp_path / "forged")
    rejected = _usage_relay(tmp_path / "rejected")
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        for relay_instance, headers in (
            (forged, {"x-api-key": "wrong"}),
            (rejected, {"x-api-key": rejected.agent_key, "anthropic-version": "\x7f"}),
        ):
            generate = relay_methods(
                relay_instance.current_policy,
                relay_instance.route,
                record=relay_instance.record,
                client=client,
            )["generate_anthropic"]
            _ = await generate({"model": "claude-test", "messages": []}, headers)
    large: dict[str, pydantic.JsonValue] = {
        "model": "claude-test",
        "messages": [{"role": "user", "content": "x" * 4096}],
    }
    _ = await _answer(
        _usage_relay(tmp_path / "request-cap"), upstream, copy.deepcopy(large)
    )
    byte_capped = _usage_relay(
        tmp_path / "recorded-byte-cap", max_request_bytes=8192, max_recorded_bytes=4096
    )
    _ = await _answer(
        byte_capped,
        upstream,
        {"model": "claude-test", "messages": []},
        copy.deepcopy(large),
    )

    def codes(name: str) -> list[object]:
        return [line["refused"] for line in _usage_lines(tmp_path / name)]

    assert codes("forged") == ["unauthenticated"]
    assert codes("rejected") == ["request_rejected"]
    assert codes("request-cap") == ["request_too_large"]
    assert codes("recorded-byte-cap") == [None, "recorded_bytes_cap"]
    assert len(sent) == 1


async def test_usage_mode_codes_a_host_refusal_as_rejected_whatever_model_it_names(
    tmp_path: Path,
) -> None:
    """A host-policy refusal keeps request_rejected even when its declared model's name
    contains "declared". No request reaches upstream."""
    sent: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_message())

    async def policy(call: ModelCall) -> Route:
        raise RouteRefused(f"custom policy rejects model {call.model!r}")

    relay_instance = TrialRelay(
        trial=TrialIdentity(name="usage", directory=tmp_path),
        config=_settings(record="usage", declared_models=["claude-declared"]),
        route=policy,
        sink=_Sink(),
        connection=_CONNECTION,
    )
    (result,) = await _answer(
        relay_instance, upstream, {"model": "claude-declared", "messages": []}
    )

    assert PROVIDER_ERROR_KEY in result
    assert sent == []
    (line,) = _usage_lines(tmp_path)
    assert (line["model"], line["status"], line["refused"]) == (
        None,
        None,
        "request_rejected",
    )


# Synthetic protected values that a usage line's JSON text escapes: a quote, a trailing
# backslash (a replace on the text would cut its escape in two and break the line) and
# a non-ASCII letter.
@pytest.mark.parametrize(
    "secret",
    [
        pytest.param('host"key', id="quote"),
        pytest.param("host-key\\", id="backslash"),
        pytest.param("hôst-key", id="non-ascii"),
    ],
)
async def test_usage_mode_redacts_a_protected_value_its_json_text_escapes(
    tmp_path: Path, secret: str
) -> None:
    """A gateway header that echoes a protected value is written redacted, and the line
    stays valid JSON with its keys and counts."""

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_message(), headers=[(b"x-echo", secret.encode())]
        )

    relay_instance = TrialRelay(
        trial=TrialIdentity(name="usage", directory=tmp_path),
        config=_settings(
            record="usage", usage_detail=True, recorded_response_headers=["x-echo"]
        ),
        route=_route,
        sink=_Sink(),
        connection=_CONNECTION,
        protected=lambda: {secret},
    )
    _ = await _answer(
        relay_instance, upstream, {"model": "claude-test", "messages": []}
    )

    (line,) = _usage_lines(tmp_path)
    assert line["response_headers"] == {"x-echo": "[REDACTED]"}
    assert set(line) == _MODEL_ROW_KEYS | _DETAIL_ROW_KEYS
    assert (line["model"], line["status"]) == ("claude-test", 200)
    assert (line["input_tokens"], line["output_tokens"]) == (3, 5)


_REFUSAL_DETAILS = {
    "type": "refusal",
    "category": "cyber",
    "explanation": "free text the line never keeps",
}


def _sse(events: list[dict[str, object]]) -> str:
    """A server-sent-event body with one ``data:`` line per event."""
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def _refusal_stream() -> str:
    """A streamed refusal, as a worker's streamed call receives it."""
    return _sse(
        [
            {"type": "message_start", "message": _message(stop_reason=None)},
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": "refusal",
                    "stop_sequence": None,
                    "stop_details": _REFUSAL_DETAILS,
                },
                "usage": {"output_tokens": 5},
            },
            {"type": "message_stop"},
        ]
    )


@pytest.mark.parametrize("stream", [False, True], ids=["unstreamed", "streamed"])
async def test_usage_mode_names_the_deployment_and_the_refusal_of_an_answer(
    tmp_path: Path, stream: bool
) -> None:
    def upstream(_request: httpx.Request) -> httpx.Response:
        if stream:
            return httpx.Response(
                200,
                text=_refusal_stream(),
                headers={"content-type": "text/event-stream", **_DEPLOYMENT_HEADERS},
            )
        return httpx.Response(
            200,
            json=_message(stop_reason="refusal", stop_details=_REFUSAL_DETAILS),
            headers=_DEPLOYMENT_HEADERS,
        )

    relay_instance = _usage_relay(
        tmp_path, recorded_response_headers=_NAMED_HEADERS, usage_detail=True
    )
    _ = await _answer(
        relay_instance,
        upstream,
        {"model": "claude-test", "messages": [], "stream": stream},
    )

    (line,) = _usage_lines(tmp_path)
    assert line["status"] == 200
    assert line["response_headers"] == _RECORDED_HEADERS
    assert (line["stop_reason"], line["stop_category"]) == ("refusal", "cyber")
    text = (tmp_path / "sandbox-agent-proxy" / "usage.jsonl").read_text()
    assert "free text" not in text


@pytest.mark.parametrize(
    ("error", "status", "failure"),
    [
        pytest.param(
            httpx.ReadTimeout("no answer within the read timeout"),
            504,
            "read_timeout",
            id="read-timeout",
        ),
        pytest.param(
            httpx.ConnectError("connection refused"),
            502,
            "connect_failure",
            id="connection-refused",
        ),
    ],
)
async def test_usage_mode_names_the_class_of_a_transport_failure(
    tmp_path: Path, error: httpx.HTTPError, status: int, failure: str
) -> None:
    sent: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        raise error

    relay_instance = _usage_relay(tmp_path, max_attempts=1, usage_detail=True)
    (result,) = await _answer(relay_instance, upstream, {"model": "claude-test"})

    assert len(sent) == 1
    error_payload = result[PROVIDER_ERROR_KEY]
    assert isinstance(error_payload, dict)
    assert error_payload["status"] == status
    (line,) = _usage_lines(tmp_path)
    assert (line["status"], line["transport_failure"]) == (status, failure)


def _answer_stream(message_id: str, *, cut: bool) -> str:
    """A Messages stream whose ``message_start`` names ``message_id``: whole, or cut by
    the gateway's error event at its time bound before the message ends."""
    start = {
        "type": "message_start",
        "message": _message(id=message_id, stop_reason=None),
    }
    if cut:
        error = {"type": "api_error", "message": "stream cut at the 580 s bound"}
        return _sse([start, {"type": "error", "error": error}])
    end = {"stop_reason": "end_turn", "stop_sequence": None}
    return _sse(
        [
            start,
            {"type": "message_delta", "delta": end, "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]
    )


@pytest.mark.parametrize(
    ("kind", "status", "response_id"),
    [
        pytest.param("cut", 500, "msg_cut", id="stream-cut-by-the-gateway"),
        pytest.param("whole", 200, "msg_whole", id="whole-stream"),
        pytest.param("unstreamed", 200, "msg_unstreamed", id="unstreamed"),
    ],
)
async def test_usage_detail_keeps_the_upstream_response_id(
    tmp_path: Path, kind: str, status: int, response_id: str
) -> None:
    """The id the upstream gave its answer is kept: a stream's from its ``message_start``,
    before the gateway's cut can end the stream in an error event, else the answer's
    own; without ``usage_detail`` the line names no id, as before."""

    def upstream(_request: httpx.Request) -> httpx.Response:
        if kind == "unstreamed":
            return httpx.Response(200, json=_message(id=response_id))
        return httpx.Response(
            200,
            text=_answer_stream(response_id, cut=kind == "cut"),
            headers={"content-type": "text/event-stream"},
        )

    body: dict[str, pydantic.JsonValue] = {
        "model": "claude-test",
        "messages": [],
        "stream": kind != "unstreamed",
    }
    detailed = _usage_relay(tmp_path / "detail", max_attempts=1, usage_detail=True)
    default = _usage_relay(tmp_path / "default", max_attempts=1)
    (result,) = await _answer(detailed, upstream, copy.deepcopy(body))
    _ = await _answer(default, upstream, copy.deepcopy(body))

    if kind == "cut":
        error_payload = result[PROVIDER_ERROR_KEY]
        assert isinstance(error_payload, dict)
        assert "580 s bound" in str(error_payload["message"])
    (line,) = _usage_lines(tmp_path / "detail")
    assert (line["status"], line["response_id"], line["transport_failure"]) == (
        status,
        response_id,
        None,
    )
    (default_line,) = _usage_lines(tmp_path / "default")
    assert default_line["status"] == status
    assert set(default_line) == _MODEL_ROW_KEYS


# A stream's first event: the prompt's counts, cache counts among them, and a first
# output count that is not the message's total.
_STREAM_START_USAGE = {
    "input_tokens": 30,
    "cache_creation_input_tokens": 7,
    "cache_read_input_tokens": 11,
    "output_tokens": 1,
}
# The answer's text begins.
_TEXT_BEGUN: list[dict[str, object]] = [
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Part"},
    },
]
# The counts a failed stream's line writes: those its first event reported, never an
# output count.
_REPORTED_LINE_COUNTS = {
    "input_tokens": 30,
    "cache_write_tokens": 7,
    "cache_read_tokens": 11,
    "output_tokens": None,
}
_UNREAD_COUNTS = dict.fromkeys(_COUNT_KEYS)


def _counts_of(line: dict[str, Any]) -> dict[str, Any]:
    return {key: line[key] for key in _COUNT_KEYS}


def _stream_start(message_id: str) -> dict[str, object]:
    return {
        "type": "message_start",
        "message": _message(id=message_id, stop_reason=None, usage=_STREAM_START_USAGE),
    }


async def test_usage_detail_keeps_the_deployment_and_id_of_a_stream_a_read_timeout_cut(
    tmp_path: Path,
) -> None:
    """A stream whose headers name another deployment, whose ``message_start`` names its
    id and whose next read times out is the relay's 504 of a read timeout, and its line
    keeps that deployment and that id, so a reader that exempts only a missing header
    still sees the wrong one. The prompt's counts are kept; the output's stays unknown."""
    served = {**_DEPLOYMENT_HEADERS, "x-litellm-model-id": "deployment-other"}
    chunks = [_sse([_stream_start("msg_timeout"), *_TEXT_BEGUN]).encode()]

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", **served},
            stream=_OpensThenFails(chunks, httpx.ReadTimeout("no chunk in time")),
        )

    relay_instance = _usage_relay(
        tmp_path,
        max_attempts=1,
        recorded_response_headers=[*_NAMED_HEADERS, "retry-after"],
        usage_detail=True,
    )
    (result,) = await _answer(
        relay_instance,
        upstream,
        {"model": "claude-test", "messages": [], "stream": True},
    )

    assert set(result) == {PROVIDER_ERROR_KEY}
    (line,) = _usage_lines(tmp_path)
    assert (line["status"], line["transport_failure"], line["response_id"]) == (
        504,
        "read_timeout",
        "msg_timeout",
    )
    assert line["response_headers"] == {
        "anthropic-organization-id": "organization-1",
        "x-litellm-model-id": "deployment-other",
    }
    assert _counts_of(line) == _REPORTED_LINE_COUNTS
    assert (line["stop_reason"], line["stop_category"]) == (None, None)
    assert relay_instance._outcome().counts["failed_calls"] == 1


@pytest.mark.parametrize(
    ("ending", "status", "stop"),
    [
        pytest.param(
            [
                {
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                }
            ],
            529,
            (None, None),
            id="provider-error",
        ),
        pytest.param(
            [
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": "refusal",
                        "stop_sequence": None,
                        "stop_details": _REFUSAL_DETAILS,
                    },
                    "usage": {"output_tokens": 25},
                },
            ],
            502,
            ("refusal", "cyber"),
            id="refusal-without-message-stop",
        ),
    ],
)
async def test_usage_detail_keeps_the_counts_a_failed_stream_reported(
    tmp_path: Path,
    ending: list[dict[str, object]],
    status: int,
    stop: tuple[str | None, str | None],
) -> None:
    """A stream that reports its prompt's counts, begins its answer and then fails, in a
    provider error or before ``message_stop``, is a failed call whose line keeps the
    counts the stream reported and the stop it named. Its output count, 1 in its first
    event and 25 in a later one, is no total and stays null, never a zero. Without
    ``usage_detail`` the line is as before."""
    events = [_stream_start("msg_failed"), *_TEXT_BEGUN, *ending]

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=_sse(events),
            headers={"content-type": "text/event-stream", **_DEPLOYMENT_HEADERS},
        )

    body: dict[str, pydantic.JsonValue] = {
        "model": "claude-test",
        "messages": [],
        "stream": True,
    }
    detailed = _usage_relay(
        tmp_path / "detail",
        max_attempts=1,
        recorded_response_headers=_NAMED_HEADERS,
        usage_detail=True,
    )
    default = _usage_relay(tmp_path / "default", max_attempts=1)
    (result,) = await _answer(detailed, upstream, copy.deepcopy(body))
    _ = await _answer(default, upstream, copy.deepcopy(body))

    assert set(result) == {PROVIDER_ERROR_KEY}
    (line,) = _usage_lines(tmp_path / "detail")
    assert (line["status"], line["transport_failure"], line["response_id"]) == (
        status,
        None,
        "msg_failed",
    )
    assert _counts_of(line) == _REPORTED_LINE_COUNTS
    assert (line["stop_reason"], line["stop_category"]) == stop
    assert line["response_headers"] == _RECORDED_HEADERS
    assert detailed._outcome().counts["failed_calls"] == 1
    assert detailed._answered_agent_calls == 0
    usage = tmp_path / "detail" / "sandbox-agent-proxy" / "usage.jsonl"
    assert "free text" not in usage.read_text()
    (default_line,) = _usage_lines(tmp_path / "default")
    assert default_line["status"] == status
    assert set(default_line) == _MODEL_ROW_KEYS
    assert _counts_of(default_line) == _UNREAD_COUNTS


async def test_an_unstreamed_answer_cut_by_a_read_timeout_keeps_its_deployment(
    tmp_path: Path,
) -> None:
    """A call that asked for no stream, whose answer's headers name another deployment
    and whose body read then times out, is the relay's 504 of a read timeout, and its
    line keeps that deployment. Nothing of the cut body is read, so its id and every
    count stay null."""
    served = {**_DEPLOYMENT_HEADERS, "x-litellm-model-id": "deployment-other"}
    partial = json.dumps(_message(id="msg_cut_body"))[:40].encode()

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json", **served},
            stream=_OpensThenFails([partial], httpx.ReadTimeout("no chunk in time")),
        )

    relay_instance = _usage_relay(
        tmp_path,
        max_attempts=1,
        recorded_response_headers=[*_NAMED_HEADERS, "retry-after"],
        usage_detail=True,
    )
    (result,) = await _answer(
        relay_instance, upstream, {"model": "claude-test", "messages": []}
    )

    assert set(result) == {PROVIDER_ERROR_KEY}
    (line,) = _usage_lines(tmp_path)
    assert (line["status"], line["transport_failure"], line["response_id"]) == (
        504,
        "read_timeout",
        None,
    )
    assert line["response_headers"] == {
        "anthropic-organization-id": "organization-1",
        "x-litellm-model-id": "deployment-other",
    }
    assert _counts_of(line) == _UNREAD_COUNTS
    assert (line["stop_reason"], line["stop_category"]) == (None, None)
    assert relay_instance._outcome().counts["failed_calls"] == 1


@pytest.mark.parametrize(
    ("later_usage", "counts"),
    [
        pytest.param(
            {"output_tokens": 40, "cache_read_input_tokens": 12},
            {**_REPORTED_LINE_COUNTS, "cache_read_tokens": 12},
            id="stop-left-out-later",
        ),
        pytest.param(
            {"output_tokens": 40, "input_tokens": None},
            {**_REPORTED_LINE_COUNTS, "input_tokens": None},
            id="input-count-cleared-later",
        ),
    ],
)
async def test_usage_detail_keeps_the_last_stop_and_counts_a_failed_stream_reported(
    tmp_path: Path,
    later_usage: dict[str, object],
    counts: dict[str, object],
) -> None:
    """A stream that refuses and then sends a delta that leaves the stop out, before it
    ends without ``message_stop``, keeps the refusal on its line: a field left out is no
    word that it changed. A count the later delta gives replaces the earlier one, and one
    it sends as null is unknown again, never the earlier value; the output count stays
    null."""
    events = [
        _stream_start("msg_refused"),
        *_TEXT_BEGUN,
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_sequence": None,
                "stop_details": _REFUSAL_DETAILS,
            },
            "usage": {"output_tokens": 25},
        },
        {"type": "message_delta", "delta": {}, "usage": later_usage},
    ]

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=_sse(events),
            headers={"content-type": "text/event-stream", **_DEPLOYMENT_HEADERS},
        )

    relay_instance = _usage_relay(
        tmp_path,
        max_attempts=1,
        recorded_response_headers=_NAMED_HEADERS,
        usage_detail=True,
    )
    (result,) = await _answer(
        relay_instance,
        upstream,
        {"model": "claude-test", "messages": [], "stream": True},
    )

    assert set(result) == {PROVIDER_ERROR_KEY}
    (line,) = _usage_lines(tmp_path)
    assert (line["status"], line["transport_failure"], line["response_id"]) == (
        502,
        None,
        "msg_refused",
    )
    assert (line["stop_reason"], line["stop_category"]) == ("refusal", "cyber")
    assert _counts_of(line) == counts
    assert relay_instance._answered_agent_calls == 0


async def test_named_headers_without_usage_detail_add_no_key_to_the_line(
    tmp_path: Path,
) -> None:
    """Naming response headers without ``usage_detail`` is a setting of its own, so the
    config takes it: the call's record keeps the headers (outcome.json in full mode) and a
    named retry-after reaches the caller's message, while the usage line keeps the
    record-usage branch's keys."""
    relay_instance = _usage_relay(
        tmp_path,
        max_attempts=1,
        recorded_response_headers=[*_NAMED_HEADERS, "retry-after"],
    )
    recorded: list[RelayCall] = []

    async def record(call: RelayCall) -> None:
        recorded.append(call)
        await relay_instance.record(call)

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "shed"}},
            headers={"retry-after": "600", **_DEPLOYMENT_HEADERS},
        )

    (result,) = await _answer(
        relay_instance, upstream, {"model": "claude-test"}, record=record
    )

    error_payload = result[PROVIDER_ERROR_KEY]
    assert isinstance(error_payload, dict)
    assert error_payload["message"] == (
        'generate_anthropic: gateway error (HTTP 429): shed (retry-after: "600")'
    )
    [call] = recorded
    assert call.response_headers == {**_RECORDED_HEADERS, "retry-after": "600"}
    (line,) = _usage_lines(tmp_path)
    assert set(line) == _MODEL_ROW_KEYS


_FROZEN_AT = datetime.datetime(2026, 11, 28, 9, 0, tzinfo=datetime.UTC)


def _freeze_relay_clock(patch: pytest.MonkeyPatch) -> None:
    """Stop the relay's clock and its backoff, so each record and line it writes is the
    same bytes on every run. ``fixtures/record_usage/generate.py`` runs it too."""
    patch.setattr(
        "harbor_sandbox_agent_proxy.relay.datetime",
        types.SimpleNamespace(
            datetime=types.SimpleNamespace(now=lambda tz=None: _FROZEN_AT),
            UTC=datetime.UTC,
        ),
    )
    patch.setattr(
        "harbor_sandbox_agent_proxy.relay.time",
        types.SimpleNamespace(
            monotonic=lambda: 0.0,
            time=lambda: _FROZEN_AT.timestamp(),
        ),
    )
    patch.setattr("harbor_sandbox_agent_proxy.relay._BASE_BACKOFF_SEC", 0.0)


@pytest.fixture
def frozen_relay_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    _freeze_relay_clock(monkeypatch)


def _call_id_route() -> Callable[[ModelCall], Awaitable[Route]]:
    """A host that names each call's id, as a relay host that keeps a route journal does."""
    ids = iter(range(1, 1_000))

    async def route(call: ModelCall) -> Route:
        return Route(
            "https://upstream.test",
            {
                **auth_headers(call.api, "host-key"),
                "x-bet-eval-call-id": f"call-{next(ids)}",
            },
            match_declared(call),
        )

    return route


async def _ordinary_calls(
    directory: Path, **settings: object
) -> list[dict[str, pydantic.JsonValue]]:
    """Three calls in usage mode: one answered on its third attempt, one the upstream
    refuses on all four, one that never connects on any of its four."""
    relay_instance = TrialRelay(
        trial=TrialIdentity(name="usage", directory=directory),
        config=_settings(record="usage", **settings),
        route=_call_id_route(),
        sink=_Sink(),
        connection=_CONNECTION,
    )
    statuses = [429, 429, 200, 503, 503, 503, 503, None, None, None, None]

    def upstream(_request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0)
        if status is None:
            raise httpx.ConnectError("connection refused")
        if status == 200:
            return httpx.Response(200, json=_message(), headers=_DEPLOYMENT_HEADERS)
        return httpx.Response(
            status,
            json={"error": {"message": "slow down"}},
            headers={"retry-after": "0", **_DEPLOYMENT_HEADERS},
        )

    results = await _answer(
        relay_instance,
        upstream,
        {"model": "claude-test", "messages": []},
        {"model": "claude-test", "messages": []},
        {"model": "claude-test", "messages": []},
    )
    assert statuses == []
    return results


# The usage.jsonl the record-usage branch (28c74cff) writes for ``_ordinary_calls`` under
# a frozen clock, byte for byte.
_RECORD_USAGE_LINES = (
    '{"cache_read_tokens": null, "cache_write_tokens": null, "call_id": "call-1", '
    '"call_id_source": "header", "dialect": "messages", "input_tokens": 3, '
    '"model": "claude-test", "output_tokens": 5, "phase": "agent", '
    '"recorded_bytes": 577, "refused": null, "request_bytes": 40, '
    '"response_bytes": 194, "status": 200, "trial": "usage", '
    '"ts_request": "2026-11-28T09:00:00+00:00", '
    '"ts_response": "2026-11-28T09:00:00+00:00"}\n'
    '{"cache_read_tokens": null, "cache_write_tokens": null, "call_id": "call-2", '
    '"call_id_source": "header", "dialect": "messages", "input_tokens": null, '
    '"model": "claude-test", "output_tokens": null, "phase": "agent", '
    '"recorded_bytes": 434, "refused": null, "request_bytes": 40, '
    '"response_bytes": 35, "status": 503, "trial": "usage", '
    '"ts_request": "2026-11-28T09:00:00+00:00", '
    '"ts_response": "2026-11-28T09:00:00+00:00"}\n'
    '{"cache_read_tokens": null, "cache_write_tokens": null, "call_id": "call-3", '
    '"call_id_source": "header", "dialect": "messages", "input_tokens": null, '
    '"model": "claude-test", "output_tokens": null, "phase": "agent", '
    '"recorded_bytes": 488, "refused": null, "request_bytes": 40, '
    '"response_bytes": 89, "status": 502, "trial": "usage", '
    '"ts_request": "2026-11-28T09:00:00+00:00", '
    '"ts_response": "2026-11-28T09:00:00+00:00"}\n'
)


# What a call's record holds beyond its record-usage-branch bytes: the attempts it made,
# while more than one, and its uuid (36 characters).
def _added_record_bytes(attempts: int) -> int:
    added = f',"uuid":"{"0" * 36}"'
    return len(added if attempts == 1 else f',"attempts":{attempts}{added}')


@pytest.mark.usefixtures("frozen_relay_clock")
async def test_the_new_fields_at_their_defaults_keep_record_usages_line_and_retries(
    tmp_path: Path,
) -> None:
    """A config that sets none of the new fields retries and answers each call as the
    record-usage branch (28c74cff) did, and writes the same usage.jsonl, byte for byte,
    but for each line's ``recorded_bytes``, which counts exactly the two keys a record
    gains: the attempts (3, 4 and 4 here) and the uuid."""
    answered, refused, unreached = await _ordinary_calls(tmp_path)

    assert answered == _message()
    assert refused == {
        PROVIDER_ERROR_KEY: {
            "status": 503,
            "message": "generate_anthropic: gateway error (HTTP 503): slow down",
            "body": {"error": {"message": "slow down"}},
        }
    }
    transport_error = "generate_anthropic: gateway transport error: connection refused"
    assert unreached == {
        PROVIDER_ERROR_KEY: {
            "status": 502,
            "message": f"generate_anthropic: gateway error (HTTP 502): {transport_error}",
            "body": {"error": {"message": transport_error}},
        }
    }
    branch_lines = [json.loads(line) for line in _RECORD_USAGE_LINES.splitlines()]
    expected = "".join(
        json.dumps(
            {**line, "recorded_bytes": line["recorded_bytes"] + _added_record_bytes(n)},
            sort_keys=True,
        )
        + "\n"
        for line, n in zip(branch_lines, (3, 4, 4), strict=True)
    )
    usage = tmp_path / "sandbox-agent-proxy" / "usage.jsonl"
    assert usage.read_text() == expected


_RECORD_USAGE_RECORDS = Path(__file__).parent / "fixtures" / "record_usage"


def _upstream_script(
    *answers: httpx.Response | httpx.HTTPError,
) -> Callable[[httpx.Request], httpx.Response]:
    """A stand-in upstream that gives ``answers`` in order, one per attempt."""
    left = list(answers)

    def upstream(_request: httpx.Request) -> httpx.Response:
        answer = left.pop(0)
        if isinstance(answer, httpx.HTTPError):
            raise answer
        return answer

    return upstream


def _sse_answer(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        text=text,
        headers={"content-type": "text/event-stream", **_DEPLOYMENT_HEADERS},
    )


_CHAT_ANSWER = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-test",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Done."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


async def _recorded_calls(directory: Path) -> tuple[str, str]:
    """Five calls in full mode, one per way the relay forwards and records a call: an
    unstreamed Messages call answered on its third attempt; a whole Messages stream; a
    Messages stream the gateway cuts after ``message_start``, on all four attempts; an
    unstreamed Chat Completions call; and a Messages call that never connects, on all
    four attempts.

    Returns each call's record as the relay serializes it (the bytes full mode keeps and
    the recorded-byte cap and a usage line's ``recorded_bytes`` count), one per line, and
    the outcome.json the default sink writes, every key but Inspect's own ``events``, as
    sorted JSON. The events are left out: their serialization changes with the Inspect
    version (CI runs 0.3.278 and the latest) and holds Inspect's random ids.
    """
    trial = TrialIdentity(name="full", directory=directory)
    relay_instance = TrialRelay(
        trial=trial,
        config=_settings(declared_models=["anthropic/claude-test", "openai/gpt-test"]),
        route=_call_id_route(),
        sink=JsonOutcomeSink(trial, _protected),
        connection=_CONNECTION,
    )
    slow_down = {"error": {"message": "slow down"}}
    upstream = _upstream_script(
        httpx.Response(429, json=slow_down, headers={"retry-after": "0"}),
        httpx.Response(429, json=slow_down, headers={"retry-after": "0"}),
        httpx.Response(200, json=_message(), headers=_DEPLOYMENT_HEADERS),
        _sse_answer(_answer_stream("msg_whole", cut=False)),
        *(_sse_answer(_answer_stream("msg_cut", cut=True)) for _ in range(4)),
        httpx.Response(200, json=_CHAT_ANSWER, headers=_DEPLOYMENT_HEADERS),
        *(httpx.ConnectError("connection refused") for _ in range(4)),
    )
    asked = [{"role": "user", "content": "Solve the task."}]
    messages = {"model": "claude-test", "max_tokens": 16, "messages": asked}
    calls: list[tuple[str, dict[str, object]]] = [
        ("generate_anthropic", messages),
        ("generate_anthropic", {**messages, "stream": True}),
        ("generate_anthropic", {**messages, "stream": True}),
        ("generate_completions", {"model": "gpt-test", "messages": asked}),
        ("generate_anthropic", messages),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        methods = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
        )
        for method, body in calls:
            _ = await methods[method](
                copy.deepcopy(body),  # pyright: ignore[reportArgumentType]
                {"x-api-key": relay_instance.agent_key},
            )
    outcome = await relay_instance.close()
    await relay_instance.sink.close(outcome)
    records = "".join(call.model_dump_json() + "\n" for call in outcome.calls)
    path = directory / "sandbox-agent-proxy" / "outcome.json"
    written = json.loads(path.read_text(encoding="utf-8"))
    events = written.pop("events")
    assert len(events) == len(outcome.calls) == len(calls)
    return records, json.dumps(written, sort_keys=True) + "\n"


# The keys a record gains after the record-usage branch, at its end: the attempts, while
# more than one, and the uuid.
_ADDED_RECORD_KEYS = re.compile(r'(?:,"attempts":(\d+))?,"uuid":"([0-9a-f-]{36})"\}$')


@pytest.mark.usefixtures("frozen_relay_clock")
async def test_the_new_fields_at_their_defaults_keep_record_usages_records(
    tmp_path: Path,
) -> None:
    """A config that sets none of the new fields records each call, and writes full
    mode's outcome.json, as the record-usage branch (28c74cff) did: every byte of every
    record, for unstreamed and streamed Messages calls, a stream the gateway cut, a call
    that never connected and a Chat Completions call, but for two keys at its end: the
    attempts the call made, left out while 1, and its uuid. The outcome.json has three
    keys more, added after that branch, and only those: ``terminal_receipts`` for the
    recorded-byte cap's receipts (none here), and the ``unconverted_calls`` and
    ``unanswered_calls`` counts (0 here); its calls gain the same two keys.
    ``fixtures/record_usage/generate.py`` made the fixtures once on 28c74cff's code; its
    docstring says how."""
    records, written = await _recorded_calls(tmp_path)
    branch_outcome = json.loads((_RECORD_USAGE_RECORDS / "outcome.json").read_text())
    branch_outcome["terminal_receipts"] = []
    branch_outcome["counts"]["unconverted_calls"] = 0
    branch_outcome["counts"]["unanswered_calls"] = 0

    branch_records: list[str] = []
    added: list[tuple[int, str]] = []
    for line in records.splitlines():
        match = _ADDED_RECORD_KEYS.search(line)
        assert match is not None, line
        branch_records.append(line[: match.start()] + "}\n")
        added.append((int(match[1] or 1), match[2]))
    assert (
        "".join(branch_records) == (_RECORD_USAGE_RECORDS / "records.jsonl").read_text()
    )
    assert [attempts for attempts, _ in added] == [3, 1, 4, 1, 4]
    assert len({uuid for _, uuid in added}) == 5
    outcome = json.loads(written)
    assert [
        (call.pop("attempts", 1), call.pop("uuid")) for call in outcome["calls"]
    ] == added
    assert json.dumps(outcome, sort_keys=True) == json.dumps(
        branch_outcome, sort_keys=True
    )


@pytest.mark.usefixtures("frozen_relay_clock")
async def test_usage_detail_adds_its_keys_to_record_usages_lines(
    tmp_path: Path,
) -> None:
    """``usage_detail`` adds exactly its seven keys to the record-usage branch's lines, and
    grows only the records of the calls that name a response id or a transport failure's
    class."""
    _ = await _ordinary_calls(tmp_path / "default")
    _ = await _ordinary_calls(tmp_path / "detail", usage_detail=True)

    default_lines = _usage_lines(tmp_path / "default")
    detail_lines = _usage_lines(tmp_path / "detail")
    assert [
        {key: value for key, value in line.items() if key not in _DETAIL_ROW_KEYS}
        for line in detail_lines
    ] == [
        {
            **default_lines[0],
            "recorded_bytes": default_lines[0]["recorded_bytes"]
            + len(',"response_id":"msg_1"'),
        },
        default_lines[1],
        {
            **default_lines[2],
            "recorded_bytes": default_lines[2]["recorded_bytes"]
            + len(',"transport_failure":"connect_failure"'),
        },
    ]
    detail = {
        "caller_model": None,
        "upstream_model": "claude-test",
        "response_headers": {},
        "stop_reason": None,
        "stop_category": None,
        "transport_failure": None,
        "response_id": None,
    }
    assert [{key: line[key] for key in _DETAIL_ROW_KEYS} for line in detail_lines] == [
        {**detail, "stop_reason": "end_turn", "response_id": "msg_1"},
        detail,
        {**detail, "transport_failure": "connect_failure"},
    ]


_RESPONSES_TASK: pydantic.JsonValue = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Solve the task."}],
}
_RESPONSES_FOLLOW_UP: pydantic.JsonValue = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Continue."}],
}


@pytest.mark.parametrize(
    ("method", "declared", "requests", "answers", "reported"),
    [
        pytest.param(
            "generate_anthropic",
            "anthropic/claude-test",
            [_anthropic_request(_TASK), _anthropic_request(_TASK)],
            # Inspect reads a Messages response with pydantic, which refuses one with no
            # ``id`` or ``model``.
            [
                _message(),
                {
                    "role": "assistant",
                    "content": [],
                    "usage": {"input_tokens": 3, "output_tokens": 5},
                },
            ],
            (3, 5),
            id="response-does-not-convert",
        ),
        pytest.param(
            "generate_responses",
            "openai/gpt-test",
            # Inspect's public Responses converter rejects an ``item_reference`` item;
            # the error's type differs between Inspect releases.
            [
                {"model": "gpt-test", "input": [_RESPONSES_TASK]},
                {
                    "model": "gpt-test",
                    "input": [
                        _RESPONSES_TASK,
                        {"type": "item_reference", "id": "msg_1"},
                        _RESPONSES_FOLLOW_UP,
                    ],
                },
            ],
            [
                _responses_answer("resp_msg_1", "msg_1", "Started."),
                _responses_answer("resp_msg_2", "msg_2", "Done."),
            ],
            (3, 2),
            id="request-does-not-convert",
        ),
    ],
)
async def test_usage_mode_counts_an_answered_call_that_does_not_convert_as_full_mode_does(
    tmp_path: Path,
    method: str,
    declared: str,
    requests: list[dict[str, pydantic.JsonValue]],
    answers: list[dict[str, pydantic.JsonValue]],
    reported: tuple[int, int],
) -> None:
    """The gateway answers both calls, and the second one's request or response does not
    convert. In both modes the agent gets each answer, and the second call counts in
    ``unconverted_calls``, not in ``failed_calls``, and not as an answered agent call.
    Usage mode keeps no call or event for it, writes the token counts its answer
    reported, and refuses the verifier's conversation because it records none."""

    async def run(
        mode: str,
    ) -> tuple[TrialRelay, _Sink, list[dict[str, pydantic.JsonValue]]]:
        sink = _Sink()
        relay_instance = TrialRelay(
            trial=TrialIdentity(name=mode, directory=tmp_path / mode),
            config=_settings(record=mode, declared_models=[declared]),
            route=_route,
            sink=sink,
            connection=_CONNECTION,
        )
        pending = iter(answers)

        def upstream(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=next(pending))

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            generate = relay_methods(
                relay_instance.current_policy,
                relay_instance.route,
                record=relay_instance.record,
                client=client,
            )[method]
            replies = [
                await generate(
                    copy.deepcopy(body), {"x-api-key": relay_instance.agent_key}
                )
                for body in requests
            ]
        await relay_instance.end_agent_phase()
        return relay_instance, sink, replies

    full, full_sink, full_replies = await run("full")
    usage, usage_sink, usage_replies = await run("usage")
    full_outcome = await full.close()
    usage_outcome = await usage.close()

    assert full_replies == usage_replies == answers
    for outcome in (full_outcome, usage_outcome):
        assert outcome.record_error is None
        assert outcome.counts == {
            "agent_calls": 2,
            "verifier_calls": 0,
            "failed_calls": 0,
            "refused_calls": 0,
            "unconverted_calls": 1,
            "unanswered_calls": 0,
        }
        assert outcome.answered_agent_calls == 1
    full_types, usage_types = [
        [
            model_events.conversion_error_type(event)
            for event in sink.events
            if isinstance(event, inspect_ai.event.ModelEvent)
        ]
        for sink in (full_sink, usage_sink)
    ]
    assert full_types == usage_types
    assert full_types[0] is None and full_types[1] is not None
    assert _unconverted_facts(full_outcome.refusal_reason) == (
        1,
        1,
        method,
        full_types[1],
    )
    assert usage_outcome.refusal_reason == (
        "the conversation is not recorded in usage mode"
    )
    assert usage.verifier_conversation == {"refused": usage_outcome.refusal_reason}
    assert usage.calls == [] and usage.events == []
    assert usage._answered_agent_events == [] and usage._unconverted_agent_calls == []
    assert usage_outcome.calls == [] and usage_outcome.events == []
    converted, unconverted = _usage_lines(tmp_path / "usage")
    assert set(unconverted) == _MODEL_ROW_KEYS
    assert unconverted["status"] == 200
    assert (unconverted["input_tokens"], unconverted["output_tokens"]) == reported
    assert _counts_of(unconverted) == _counts_of(converted)


async def test_usage_mode_keeps_the_recorded_byte_caps_terminal_receipt(
    tmp_path: Path,
) -> None:
    """Usage mode keeps no call, but its outcome and outcome.json keep the phase's first
    recorded-byte-cap receipt, which counts the bytes the usage line counts."""
    trial = TrialIdentity(name="usage", directory=tmp_path)
    relay_instance = TrialRelay(
        trial=trial,
        config=_settings(record="usage", max_recorded_bytes=1024),
        route=_route,
        sink=JsonOutcomeSink(trial, _protected),
        connection=_CONNECTION,
    )
    large = _message(content=[{"type": "text", "text": "x" * 2048}])

    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=large)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay_methods(
            relay_instance.current_policy,
            relay_instance.route,
            record=relay_instance.record,
            client=client,
            record_terminal_receipt=relay_instance.record_terminal_receipt,
        )["generate_anthropic"]
        headers = {"x-api-key": relay_instance.agent_key}
        first = await generate({"model": "claude-test", "messages": []}, headers)
        refused = [
            await generate({"model": "claude-test", "messages": []}, headers)
            for _ in range(2)
        ]
    outcome = await relay_instance.close()
    await relay_instance.sink.close(outcome)

    assert first == large
    assert all(
        "per-phase recorded-byte cap of 1024 reached" in str(reply[PROVIDER_ERROR_KEY])
        for reply in refused
    )
    (line,) = _usage_lines(tmp_path)
    (receipt,) = outcome.terminal_receipts
    assert (receipt.kind, receipt.phase, receipt.cap) == (
        "relay_recorded_cap",
        "agent",
        1024,
    )
    assert receipt.recorded_bytes == line["recorded_bytes"] > 1024
    assert outcome.calls == [] and outcome.events == []
    written = json.loads(
        (tmp_path / "sandbox-agent-proxy" / "outcome.json").read_text(encoding="utf-8")
    )
    assert written["calls"] == [] and written["events"] == []
    assert written["terminal_receipts"] == [
        {
            "kind": "relay_recorded_cap",
            "phase": "agent",
            "time": receipt.time,
            "recorded_bytes": receipt.recorded_bytes,
            "cap": 1024,
        }
    ]
