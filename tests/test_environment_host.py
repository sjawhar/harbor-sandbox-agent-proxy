"""Contracts for the RelayEnvironment host-subclass seam."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
from collections.abc import Collection, Sequence
from pathlib import Path, PurePosixPath
from typing import ClassVar, cast

import anyio
import harbor.environments.base as harbor_environment_base
import harbor.models.agent.context as agent_context
import inspect_ai.event
import pytest

from harbor_sandbox_agent_proxy import agent as relay_agent
from harbor_sandbox_agent_proxy.environment import (
    RelayEnvironment,
    RunnerSecretExposureError,
)
from harbor_sandbox_agent_proxy.outcome import EventSink, JsonOutcomeSink, RelayOutcome
from harbor_sandbox_agent_proxy.routing import (
    ModelCall,
    RequestDialect,
    Route,
    RouteCall,
    default_protected_values,
    match_declared,
)
from harbor_sandbox_agent_proxy.sandbox_adapter import HarborSandboxEnvironment
from harbor_sandbox_agent_proxy.task_metadata import BridgedMcpServer
from tests.test_relay_agent import InstalledAgent
from tests.test_relay_environment import _empty_relay_outcome, _environment, _inner


@dataclasses.dataclass
class RecordingSink(EventSink):
    order: list[str]
    pending: list[object] = dataclasses.field(default_factory=list)
    records: list[object] = dataclasses.field(default_factory=list)
    outcomes: list[RelayOutcome] = dataclasses.field(default_factory=list)

    async def started(self, event: object) -> None:
        self.pending.append(event)

    async def record(self, event: object) -> None:
        self.records.append(event)

    async def close(self, outcome: RelayOutcome) -> None:
        self.order.append("sink.close")
        self.outcomes.append(outcome)


class Host(RelayEnvironment):
    route_calls: ClassVar[list[ModelCall]] = []
    secret_values: ClassVar[frozenset[str]] = frozenset()
    event_sink: ClassVar[RecordingSink]
    servers: ClassVar[tuple[BridgedMcpServer, ...]] = ()

    @classmethod
    def reset(cls, *, secret: str = "host-secret") -> None:
        cls.route_calls = []
        cls.secret_values = frozenset({secret})
        cls.event_sink = RecordingSink([])
        cls.servers = (BridgedMcpServer(name="host-tools", command="host-tools"),)

    async def route(self, call: ModelCall) -> Route:
        type(self).route_calls.append(call)
        return Route(
            base_url="https://host.example/anthropic",
            headers={"x-api-key": "host-key"},
            model=match_declared(call),
        )

    def protected_values(self) -> Collection[str]:
        return type(self).secret_values

    async def open_event_sink(self, _trial: object) -> EventSink:
        return type(self).event_sink

    async def bridged_tool_servers(self) -> Sequence[BridgedMcpServer]:
        return type(self).servers


@dataclasses.dataclass
class ClosingRelay:
    order: list[str]
    outcome: RelayOutcome
    close_error: BaseException | None = None
    caller_keys: frozenset[str] = frozenset({"caller-key"})
    verifier_conversation: object | None = None

    def phase_env(self) -> dict[str, str]:
        return {}

    async def close(self) -> RelayOutcome:
        self.order.append("relay.close")
        if self.close_error is not None:
            raise self.close_error
        return self.outcome


class CapturingTrialRelay:
    latest: ClassVar[CapturingTrialRelay | None] = None

    def __init__(self, **kwargs: object) -> None:
        self.route = cast(RouteCall, kwargs["route"])
        self.bridged_servers = cast(
            Sequence[BridgedMcpServer], kwargs["bridged_servers"]
        )
        self.agent_key = cast(str, kwargs["agent_key"])
        self.record_error: Exception | None = None
        CapturingTrialRelay.latest = self

    def mcp_server_configs(self) -> list[object]:
        return []

    def phase_env(self) -> dict[str, str]:
        return {"ANTHROPIC_API_KEY": self.agent_key}

    async def open_agent_phase(self) -> None:
        return None

    async def resume_agent_phase(self) -> None:
        return None

    async def end_agent_phase(self) -> None:
        return None


def _wrapped_installed_agent() -> dict[str, str]:
    return {"import_path": f"{InstalledAgent.__module__}:{InstalledAgent.__name__}"}


async def test_relay_agent_uses_the_environment_host_for_route_and_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    monkeypatch.setattr(relay_agent, "TrialRelay", CapturingTrialRelay)
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    wrapper = relay_agent.RelayAgent(
        logs_dir=tmp_path / "logs",
        agent=_wrapped_installed_agent(),
        relay={"declared_models": ["anthropic/claude-test"]},
    )

    await wrapper.run("work", environment, agent_context.AgentContext())

    captured = CapturingTrialRelay.latest
    assert captured is not None
    call = ModelCall(
        RequestDialect.MESSAGES,
        "claude-test",
        ("anthropic/claude-test",),
    )
    assert (await captured.route(call)).base_url == "https://host.example/anthropic"
    assert Host.route_calls == [call]
    assert captured.bridged_servers == Host.servers


async def test_relay_agent_refuses_an_environment_that_only_imitates_the_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(relay_agent, "TrialRelay", CapturingTrialRelay)
    _ = _environment(
        tmp_path,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    wrapper = relay_agent.RelayAgent(
        logs_dir=tmp_path / "logs",
        agent=_wrapped_installed_agent(),
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    inner = _inner()
    setattr(inner, "attach_relay", lambda _relay: None)

    with pytest.raises(RuntimeError, match="use both wrapper classes"):
        _ = await wrapper._open_relay(
            cast(harbor_environment_base.BaseEnvironment, inner)
        )


async def test_default_host_methods_use_the_plain_harbor_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "default-host-key")
    (tmp_path / "task.toml").write_text(
        """
[metadata.sandbox_agent_proxy]
bridged_mcp_servers = [{ name = "task-tools", command = "task-tools" }]
""".strip(),
        encoding="utf-8",
    )
    environment = _environment(
        tmp_path,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    call = ModelCall(
        RequestDialect.MESSAGES,
        "claude-test",
        ("anthropic/claude-test",),
    )

    assert (await environment.route(call)).headers == {"x-api-key": "default-host-key"}
    assert environment.protected_values() == default_protected_values()
    assert isinstance(
        await environment.open_event_sink(environment.trial), JsonOutcomeSink
    )
    assert await environment.bridged_tool_servers() == (
        BridgedMcpServer(name="task-tools", command="task-tools"),
    )


async def test_host_protected_values_refuse_exec_environment(tmp_path: Path) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )

    with pytest.raises(RunnerSecretExposureError, match="HOST_SECRET"):
        _ = await environment.exec("unsafe", env={"HOST_SECRET": "host-secret"})


async def test_host_sink_closes_after_the_inner_environment_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    inner = _inner()
    original_stop = inner.stop

    async def stop(delete: bool) -> None:
        order.append("stop")
        await original_stop(delete)

    monkeypatch.setattr(inner, "stop", stop)
    relay = ClosingRelay(order, _empty_relay_outcome())
    environment.attach_relay(relay)

    await environment.stop(delete=False)

    assert order == ["stop", "relay.close", "sink.close"]
    assert Host.event_sink.outcomes == [relay.outcome]
    assert environment.caller_keys == {"caller-key"}


async def test_stop_closes_the_relay_and_sink_when_the_inner_stop_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    inner = _inner()

    async def stop(_delete: bool) -> None:
        order.append("stop")
        raise RuntimeError("inner stop failed")

    monkeypatch.setattr(inner, "stop", stop)
    environment.attach_relay(ClosingRelay(order, _empty_relay_outcome()))

    with pytest.raises(RuntimeError, match="inner stop failed"):
        await environment.stop(delete=False)

    assert order == ["stop", "relay.close", "sink.close"]


async def test_stop_stops_the_inner_environment_before_a_relay_close_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    inner = _inner()
    original_stop = inner.stop

    async def stop(delete: bool) -> None:
        order.append("stop")
        await original_stop(delete)

    monkeypatch.setattr(inner, "stop", stop)
    environment.attach_relay(
        ClosingRelay(
            order,
            _empty_relay_outcome(),
            close_error=RuntimeError("relay close failed"),
        )
    )

    with pytest.raises(RuntimeError, match="relay close failed"):
        await environment.stop(delete=False)

    assert order == ["stop", "relay.close"]


async def test_start_does_not_exec_after_starting_the_sandbox(
    tmp_path: Path,
) -> None:
    environment = _environment(
        tmp_path,
        relay={"declared_models": ["anthropic/claude-test"]},
    )

    await environment.start(force_build=False)

    assert [
        call.name for call in _inner().calls if call.name != "_validate_definition"
    ] == [
        "_startup_env",
        "start",
    ]


async def test_configured_conversation_path_is_written_beneath_tests(
    tmp_path: Path,
) -> None:
    environment = _environment(
        tmp_path,
        relay={
            "declared_models": ["anthropic/claude-test"],
            "conversation_path": "/tests/hawk-relay/conversation.json",
        },
    )
    environment.attach_relay(
        ClosingRelay(
            [],
            _empty_relay_outcome(),
            verifier_conversation={"messages": []},
        )
    )

    await environment._write_conversation(PurePosixPath("/tests"))

    assert "/tests/hawk-relay/conversation.json" in _inner().uploaded_contents


async def test_runner_loop_outcome_closes_the_host_sink_at_stop(
    tmp_path: Path,
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    outcome = _empty_relay_outcome()

    environment.record_runner_loop_outcome(outcome)
    await environment.stop(delete=False)

    assert Host.event_sink.outcomes == [outcome]


def _sandbox_events(
    events: list[object],
) -> list[inspect_ai.event.SandboxEvent]:
    return [
        event for event in events if isinstance(event, inspect_ai.event.SandboxEvent)
    ]


def _answering(
    monkeypatch: pytest.MonkeyPatch, result: harbor_environment_base.ExecResult
) -> None:
    """Make the fake inner environment answer every command with ``result``."""
    inner = _inner()
    original = inner.exec

    async def exec(
        command: str, **kwargs: object
    ) -> harbor_environment_base.ExecResult:
        await original(command, **kwargs)  # pyright: ignore[reportArgumentType]
        return result

    monkeypatch.setattr(inner, "exec", exec)


def _host_environment(tmp_path: Path, **relay: object) -> RelayEnvironment:
    Host.reset(secret="s3cr3t")
    return _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"], **relay},
    )


async def test_a_harbor_exec_is_a_pending_then_completed_sandbox_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _host_environment(tmp_path)
    _answering(
        monkeypatch,
        harbor_environment_base.ExecResult(stdout="hi\n", stderr="warn", return_code=3),
    )

    result = await environment.exec(
        "echo hi", cwd="/app", env={"KEPT": "secret-free"}, user="root", timeout_sec=30
    )

    sink = Host.event_sink
    [pending] = _sandbox_events(sink.pending)
    [done] = _sandbox_events(sink.records)
    assert (pending.action, pending.cmd, pending.pending) == ("exec", "echo hi", True)
    assert pending.options == {"cwd": "/app", "user": "root", "timeout_sec": 30}
    assert pending.output is None and pending.completed is None
    assert done.uuid == pending.uuid and done.pending is None
    assert done.result == result.return_code == 3
    assert done.output == "warn\n\nhi\n"
    assert done.completed is not None and done.completed >= done.timestamp
    assert "secret-free" not in done.model_dump_json()


async def test_a_protected_value_never_reaches_a_sandbox_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command and its output are redacted of the host's protected values and of
    every caller key the relay minted."""
    environment = _host_environment(tmp_path)
    environment.caller_keys = frozenset({"caller-key-1"})
    _answering(
        monkeypatch,
        harbor_environment_base.ExecResult(
            stdout="echoed s3cr3t and caller-key-1", return_code=0
        ),
    )

    await environment.exec("curl -H 'x-key: s3cr3t' -H 'y: caller-key-1' http://h")

    [pending] = _sandbox_events(Host.event_sink.pending)
    [done] = _sandbox_events(Host.event_sink.records)
    assert pending.cmd == "curl -H 'x-key: [REDACTED]' -H 'y: [REDACTED]' http://h"
    assert done.output == "echoed [REDACTED] and [REDACTED]"


async def test_a_long_output_keeps_its_start_and_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _host_environment(tmp_path)
    _answering(
        monkeypatch,
        harbor_environment_base.ExecResult(
            stdout="a" * 3000 + "b" * 3000, return_code=0
        ),
    )

    await environment.exec("make")

    [done] = _sandbox_events(Host.event_sink.records)
    assert done.output == "a" * 2000 + "… [2000 characters omitted] …" + "b" * 2000


async def test_a_protected_value_across_the_cut_is_redacted_before_it_is_shortened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A protected value the 2,000-character head or tail would cut through leaves no
    part of itself: stdout's straddles the head's end, stderr's the tail's start."""
    environment = _host_environment(tmp_path)
    _answering(
        monkeypatch,
        harbor_environment_base.ExecResult(
            stdout="a" * 1997 + "s3cr3t" + "x" * 5000,
            stderr="x" * 5000 + "s3cr3t" + "b" * 1997,
            return_code=0,
        ),
    )

    await environment.exec("printenv")

    [done] = _sandbox_events(Host.event_sink.records)
    assert done.output is not None
    for part in ("s3", "3c", "cr", "r3", "3t"):
        assert part not in done.output
    stderr, stdout = done.output.split("\n\n")
    assert stdout.startswith("a" * 1997 + "[RE")
    assert stderr.endswith("ED]" + "b" * 1997)


async def test_a_protected_value_across_the_cut_of_an_error_is_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _host_environment(tmp_path)
    prefix = "RuntimeError: "

    async def exec(
        command: str, **kwargs: object
    ) -> harbor_environment_base.ExecResult:
        del command, kwargs
        raise RuntimeError("a" * (1997 - len(prefix)) + "s3cr3t" + "x" * 5000)

    monkeypatch.setattr(_inner(), "exec", exec)

    with pytest.raises(RuntimeError):
        await environment.exec("fail")

    [done] = _sandbox_events(Host.event_sink.records)
    assert done.output is not None and done.output.startswith(prefix)
    for part in ("s3", "3c", "cr", "r3", "3t"):
        assert part not in done.output


async def test_a_cancelled_command_completes_its_event_before_the_cancellation_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _host_environment(tmp_path)
    entered = asyncio.Event()

    async def exec(
        command: str, **kwargs: object
    ) -> harbor_environment_base.ExecResult:
        del command, kwargs
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError("the command never ends")

    monkeypatch.setattr(_inner(), "exec", exec)
    running = asyncio.create_task(environment.exec("sleep infinity"))
    await asyncio.wait_for(entered.wait(), timeout=30)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    [pending] = _sandbox_events(Host.event_sink.pending)
    [done] = _sandbox_events(Host.event_sink.records)
    assert done.uuid == pending.uuid and done.pending is None
    assert done.result == -1 and done.output == "CancelledError: "


@dataclasses.dataclass
class _CheckpointSink(RecordingSink):
    """A sink that yields to the event loop before it keeps a completed event, as one
    that writes to a file or a socket does."""

    async def record(self, event: object) -> None:
        await anyio.sleep(0)
        await super().record(event)


async def test_a_cancelled_scope_still_records_the_commands_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a cancelled scope every later checkpoint raises again; the completion is
    recorded shielded from it."""
    environment = _host_environment(tmp_path)
    Host.event_sink = _CheckpointSink([])
    with anyio.CancelScope() as scope:

        async def exec(
            command: str, **kwargs: object
        ) -> harbor_environment_base.ExecResult:
            del command, kwargs
            scope.cancel()
            await anyio.sleep(1)
            raise AssertionError("the scope was cancelled")

        monkeypatch.setattr(_inner(), "exec", exec)
        await environment.exec("sleep 1")

    assert scope.cancelled_caught
    [done] = _sandbox_events(Host.event_sink.records)
    assert done.pending is None and done.result == -1


async def test_the_outcome_orders_sandbox_events_among_the_relays_by_start(
    tmp_path: Path,
) -> None:
    environment = _host_environment(tmp_path)
    now = datetime.datetime.now(datetime.UTC)
    early, late = (
        inspect_ai.event.InfoEvent(data=name, timestamp=at)
        for name, at in (
            ("early", now - datetime.timedelta(hours=1)),
            ("late", now + datetime.timedelta(hours=1)),
        )
    )
    relay = ClosingRelay(
        [], dataclasses.replace(_empty_relay_outcome(), events=[late, early])
    )
    environment.attach_relay(relay)
    await environment.exec("true")

    await environment.stop(delete=True)

    [closed] = Host.event_sink.outcomes
    assert [event.event for event in closed.events] == ["info", "sandbox", "info"]
    assert closed.events[0] is early and closed.events[2] is late


async def test_a_command_that_raises_completes_its_event_with_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _host_environment(tmp_path)

    async def exec(
        command: str, **kwargs: object
    ) -> harbor_environment_base.ExecResult:
        del kwargs
        raise TimeoutError(f"{command} timed out holding s3cr3t")

    monkeypatch.setattr(_inner(), "exec", exec)

    with pytest.raises(TimeoutError):
        await environment.exec("sleep 100", timeout_sec=1)

    [pending] = _sandbox_events(Host.event_sink.pending)
    [done] = _sandbox_events(Host.event_sink.records)
    assert done.uuid == pending.uuid and done.pending is None
    assert done.result == -1
    assert done.output == "TimeoutError: sleep 100 timed out holding [REDACTED]"


async def test_file_transfers_are_sandbox_events_without_their_content(
    tmp_path: Path,
) -> None:
    environment = _host_environment(tmp_path)
    source = tmp_path / "upload.txt"
    source.write_text("file content", encoding="utf-8")

    await environment.upload_file(source, "/app/upload.txt")
    await environment.download_file("/app/result.txt", tmp_path / "result.txt")

    pending = _sandbox_events(Host.event_sink.pending)
    done = _sandbox_events(Host.event_sink.records)
    assert [(event.action, event.file) for event in pending] == [
        ("write_file", "/app/upload.txt"),
        ("read_file", "/app/result.txt"),
    ]
    assert [event.uuid for event in done] == [event.uuid for event in pending]
    assert all(event.pending is None and event.completed for event in done)
    assert all(event.output is None and event.input is None for event in done)
    assert [call.name for call in _inner().calls][-2:] == [
        "upload_file",
        "download_file",
    ]


async def test_the_relays_own_staging_commands_are_not_recorded(
    tmp_path: Path,
) -> None:
    """Installing the verifier's tests runs root-only staging commands of the relay's
    own; they are not Harbor's, so none is a sandbox event."""
    environment = _host_environment(tmp_path)
    tests = tmp_path / "tests-source"
    tests.mkdir()
    (tests / "test.sh").write_text("exit 0\n", encoding="utf-8")

    # The fake sandbox prints no stage, so the staging fails after its first command.
    with pytest.raises(RuntimeError, match="printed no stage"):
        await environment.upload_dir(tests, "/tests")

    assert [call.name for call in _inner().calls].count("exec") == 1
    assert _sandbox_events(Host.event_sink.pending) == []
    assert _sandbox_events(Host.event_sink.records) == []


async def test_the_relays_proxy_plumbing_is_not_recorded(tmp_path: Path) -> None:
    """The relay drives the sandbox through its Inspect adapter (the proxy, its service
    polling, the files behind them); none of that is a sandbox event."""
    environment = _host_environment(tmp_path)
    adapter = HarborSandboxEnvironment(environment, default_user="root")

    await adapter.exec(["true"])
    await adapter.write_file("/tmp/x", "data")

    assert {call.name for call in _inner().calls} >= {"exec", "upload_file"}
    assert _sandbox_events(Host.event_sink.pending) == []
    assert _sandbox_events(Host.event_sink.records) == []


async def test_the_outcome_keeps_the_trials_sandbox_events_in_full_mode_only(
    tmp_path: Path,
) -> None:
    """Full recording adds the completed sandbox events to the outcome the sink closes
    with, ordered by start among the relay's own; usage mode keeps none."""
    for mode, kept in (("full", 1), ("usage", 0)):
        environment = _host_environment(tmp_path / mode, record=mode)
        relay = ClosingRelay([], _empty_relay_outcome())
        environment.attach_relay(relay)
        await environment.exec("true")

        await environment.stop(delete=True)

        [closed] = Host.event_sink.outcomes
        assert len(_sandbox_events(list(closed.events))) == kept
        assert len(_sandbox_events(Host.event_sink.records)) == 1
