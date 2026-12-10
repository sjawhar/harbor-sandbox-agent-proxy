"""Contracts for the RelayEnvironment host-subclass seam."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import gc
from collections.abc import Collection, Sequence
from pathlib import Path, PurePosixPath
from typing import ClassVar, cast

import anyio
import harbor.environments.base as harbor_environment_base
import harbor.models.agent.context as agent_context
import inspect_ai.event
import pytest

from harbor_sandbox_agent_proxy import agent as relay_agent
from harbor_sandbox_agent_proxy import environment as relay_environment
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
from tests.test_trial_relay import _USER, _model_event, _record_events, _relay


@dataclasses.dataclass
class RecordingSink(EventSink):
    order: list[str]
    pending: list[object] = dataclasses.field(default_factory=list)
    records: list[object] = dataclasses.field(default_factory=list)
    outcomes: list[RelayOutcome] = dataclasses.field(default_factory=list)
    close_error: BaseException | None = None

    async def started(self, event: object) -> None:
        self.pending.append(event)

    async def record(self, event: object) -> None:
        self.records.append(event)

    async def close(self, outcome: RelayOutcome) -> None:
        self.order.append("sink.close")
        if self.close_error is not None:
            raise self.close_error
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


@dataclasses.dataclass
class HangingRelay:
    """A relay whose first ``hangs`` closes wait for ``released``. A cancellation ends
    such a wait unless the relay is ``deaf``; the close then raises ``error``, if any.
    ``cut`` is set once such a wait is cancelled."""

    order: list[str]
    outcome: RelayOutcome
    hangs: int = 1
    deaf: bool = False
    error: BaseException | None = None
    released: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    cut: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    caller_keys: frozenset[str] = frozenset({"caller-key"})
    verifier_conversation: object | None = None

    def phase_env(self) -> dict[str, str]:
        return {}

    async def close(self) -> RelayOutcome:
        self.order.append("relay.close")
        if self.hangs == 0:
            return self.outcome
        self.hangs -= 1
        try:
            while not self.released.is_set():
                try:
                    _ = await self.released.wait()
                except asyncio.CancelledError:
                    self.cut.set()
                    if not self.deaf:
                        raise
        except asyncio.CancelledError:
            if self.error is not None:
                raise self.error from None
            raise
        if self.error is not None:
            raise self.error
        return self.outcome


class CutReturningRelay(HangingRelay):
    """A ``HangingRelay`` whose close, cut, still returns its outcome: the cut close
    gives the outcome itself, not the relay's second close."""

    async def close(self) -> RelayOutcome:
        try:
            return await super().close()
        except asyncio.CancelledError:
            return self.outcome


@dataclasses.dataclass
class StopCancellingRelay:
    """A relay whose first ``hangs`` closes wait until they are cancelled or
    ``released``; ``cut`` is set once such a wait is cancelled. The next close queues
    the cancellation of ``stopping``, then raises ``error``, so the stop's cancellation
    is already due when that close ends. A relay that ``fails_on_its_cut`` does this in
    its hanging close itself, once that close's wait is cancelled."""

    order: list[str]
    error: BaseException
    hangs: int = 0
    stopping: asyncio.Task[None] | None = None
    fails_on_its_cut: bool = False
    released: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    cut: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    caller_keys: frozenset[str] = frozenset({"caller-key"})
    verifier_conversation: object | None = None

    def phase_env(self) -> dict[str, str]:
        return {}

    async def close(self) -> RelayOutcome:
        self.order.append("relay.close")
        if self.hangs > 0:
            self.hangs -= 1
            try:
                _ = await self.released.wait()
            except asyncio.CancelledError:
                self.cut.set()
                if not self.fails_on_its_cut:
                    raise
        assert self.stopping is not None
        _ = asyncio.get_running_loop().call_soon(self.stopping.cancel)
        raise self.error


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


def _record_the_inner_stop(
    monkeypatch: pytest.MonkeyPatch,
    order: list[str],
    *,
    error: Exception | None = None,
    container_gone: asyncio.Event | None = None,
) -> None:
    """Record the inner environment's stop in ``order``: it raises ``error``, or it
    deletes the container, which sets ``container_gone``."""
    inner = _inner()
    original_stop = inner.stop

    async def stop(delete: bool) -> None:
        order.append("stop")
        if error is not None:
            raise error
        if container_gone is not None:
            container_gone.set()
        await original_stop(delete)

    monkeypatch.setattr(inner, "stop", stop)


def _short_close_limits(monkeypatch: pytest.MonkeyPatch) -> tuple[float, float]:
    """Give a relay's close 0.5 s in all: cut it after 0.3 s, then wait 0.1 s for the
    cut close and 0.1 s for a second close. With ``raising=False`` a test also runs
    against a ``stop`` that has no such limits, and fails there on what it does."""
    limit, cut_wait = 0.5, 0.1
    monkeypatch.setattr(
        relay_environment, "RELAY_CLOSE_TIMEOUT_SEC", limit, raising=False
    )
    monkeypatch.setattr(
        relay_environment, "_CUT_CLOSE_WAIT_SEC", cut_wait, raising=False
    )
    return limit, cut_wait


def _timed_out(limit: float, cut_wait: float) -> str:
    """The ``close_timeout`` that a close cut under ``_short_close_limits`` records."""
    return repr(
        TimeoutError(
            f"the relay's close was cut after {limit - 2 * cut_wait} s of its "
            + f"{limit} s limit"
        )
    )


def _stop_a_hanging_relay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcome: RelayOutcome | None = None,
    hangs: int = 1,
    deaf: bool = False,
    error: BaseException | None = None,
) -> tuple[RelayEnvironment, HangingRelay]:
    """A host environment with a ``HangingRelay`` attached, whose inner stop is recorded.
    Should no close be cut, ``released`` is set after 5 s, so the test fails instead of
    waiting forever."""
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    relay = HangingRelay(
        order,
        _empty_relay_outcome() if outcome is None else outcome,
        hangs=hangs,
        deaf=deaf,
        error=error,
    )
    environment.attach_relay(relay)
    _ = asyncio.get_running_loop().call_later(5, relay.released.set)
    return environment, relay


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


async def test_the_relay_and_host_sink_close_before_the_inner_environment_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    relay = ClosingRelay(order, _empty_relay_outcome())
    environment.attach_relay(relay)

    await environment.stop(delete=False)

    assert order == ["relay.close", "sink.close", "stop"]
    assert Host.event_sink.outcomes == [relay.outcome]
    assert environment.caller_keys == {"caller-key"}


async def test_the_relay_closes_before_the_container_stop_can_end_its_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting the trial's container ends the relay's in-sandbox proxy: a close after
    the inner stop finds it gone and records a proxy exit, one before it does not."""
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    container_gone = asyncio.Event()
    _record_the_inner_stop(monkeypatch, order, container_gone=container_gone)

    async def hold_the_proxy_in_the_container(
        *, ready: asyncio.Future[None], stop: asyncio.Event
    ) -> None:
        ready.set_result(None)
        _ = await stop.wait()
        order.append("relay.close")
        if container_gone.is_set():
            raise ConnectionError("container not found")

    relay = _relay(environment=environment)
    monkeypatch.setattr(relay, "_hold_proxy", hold_the_proxy_in_the_container)
    await relay.open_agent_phase()
    environment.attach_relay(relay)

    await environment.stop(delete=False)

    assert [outcome.proxy_exit for outcome in Host.event_sink.outcomes] == [None]
    assert order == ["relay.close", "sink.close", "stop"]


@pytest.mark.parametrize(
    "cancellable",
    [
        pytest.param(True, id="its-cancellation-ends-it"),
        pytest.param(False, id="its-cancellation-does-not-end-it"),
    ],
)
async def test_a_relay_close_that_hangs_is_cut_at_its_limit_and_the_container_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancellable: bool
) -> None:
    """A close whose proxy never ends while the container runs is cut at
    ``RELAY_CLOSE_TIMEOUT_SEC - 2 * _CUT_CLOSE_WAIT_SEC`` and waited on for at most
    ``_CUT_CLOSE_WAIT_SEC``: the sink gets the recorded calls with a ``proxy_exit``
    naming the time-out, never a complete outcome, and the container still stops."""
    limit, cut_wait = _short_close_limits(monkeypatch)
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    container_gone = asyncio.Event()
    _record_the_inner_stop(monkeypatch, order, container_gone=container_gone)

    async def hold_the_proxy_past_its_close(
        *, ready: asyncio.Future[None], stop: asyncio.Event
    ) -> None:
        ready.set_result(None)
        _ = await stop.wait()
        order.append("relay.close")
        while not container_gone.is_set():
            try:
                _ = await container_gone.wait()
            except asyncio.CancelledError:
                if cancellable:
                    raise
        raise ConnectionError("container not found")

    relay = _relay(environment=environment)
    monkeypatch.setattr(relay, "_hold_proxy", hold_the_proxy_past_its_close)
    await relay.open_agent_phase()
    first = _model_event([_USER], "first reply")
    await _record_events(monkeypatch, relay, first)
    environment.attach_relay(relay)
    loop = asyncio.get_running_loop()
    # Should the close never be cut, the container's end after 5 s ends the hang, so
    # this test fails instead of waiting forever.
    backstop = loop.call_later(5, container_gone.set)

    started = loop.time()
    await environment.stop(delete=False)
    elapsed = loop.time() - started
    backstop.cancel()

    (outcome,) = Host.event_sink.outcomes
    assert outcome.proxy_exit is not None
    assert outcome.proxy_exit["close_timeout"] == _timed_out(limit, cut_wait)
    assert outcome.events == [first]
    assert outcome.calls == relay.calls
    assert outcome.answered_agent_calls == 1
    assert order == ["relay.close", "sink.close", "stop"]
    # A loaded CI runner can delay the event loop's steps; 2 s of slack stays well
    # under the 5 s backstop, so a close that is never cut still fails this test.
    assert elapsed < limit + 2.0


async def test_a_cut_close_that_fails_on_its_cancellation_gives_the_sink_nothing_and_logs_its_error_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A cut close that fails inside the wait after its cancellation gives the sink
    nothing, and its error, which ``stop`` raises, is logged exactly once, by ``stop``:
    the close ended within the wait, so it is not one ``stop`` left running in
    ``_CUT_CLOSES``."""
    _ = _short_close_limits(monkeypatch)
    # A set of this test's own: no close an earlier test cut and left running is in it.
    monkeypatch.setattr(
        relay_environment, "_CUT_CLOSES", set[asyncio.Task[RelayOutcome]]()
    )
    error = RuntimeError("relay close failed on its cut")
    environment, _ = _stop_a_hanging_relay(tmp_path, monkeypatch, error=error)

    with pytest.raises(RuntimeError, match="relay close failed on its cut"):
        await environment.stop(delete=False)
    await asyncio.sleep(0)  # let any callback scheduled as stop returns run

    assert Host.event_sink.order == ["relay.close", "stop"]
    assert Host.event_sink.outcomes == []
    assert not relay_environment._CUT_CLOSES
    logged = [
        (record.getMessage(), record.exc_info[1])
        for record in caplog.records
        if record.exc_info
    ]
    stop_logs = (
        "The relay's or the host sink's close failed; the inner environment stops next"
    )
    assert logged == [(stop_logs, error)]
    assert "A cut relay close ended with an error" not in caplog.messages


@pytest.mark.parametrize(
    "deaf",
    [
        pytest.param(False, id="their-cancellation-ends-them"),
        pytest.param(True, id="their-cancellation-does-not-end-them"),
    ],
)
async def test_a_second_close_past_its_bound_gives_the_sink_nothing_and_the_container_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deaf: bool
) -> None:
    """A relay whose first and second closes both hang still has its whole close end
    within ``RELAY_CLOSE_TIMEOUT_SEC``, also when a cancellation does not end them."""
    limit, cut_wait = _short_close_limits(monkeypatch)
    environment, relay = _stop_a_hanging_relay(
        tmp_path, monkeypatch, hangs=2, deaf=deaf
    )
    loop = asyncio.get_running_loop()

    started = loop.time()
    with pytest.raises(
        TimeoutError, match=f"its second close did not end within {cut_wait} s"
    ):
        await environment.stop(delete=False)
    elapsed = loop.time() - started
    relay.released.set()

    assert Host.event_sink.order == ["relay.close", "relay.close", "stop"]
    assert Host.event_sink.outcomes == []
    # As above, 2 s of scheduling slack stays well under the 5 s backstop.
    assert elapsed < limit + 2.0


async def test_a_cut_close_keeps_the_proxy_exit_record_the_relay_gave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay's own record of an earlier proxy failure survives a cut whole, and the
    time-out is added beside it under keys of its own."""
    limit, cut_wait = _short_close_limits(monkeypatch)
    earlier = {
        "at": "2026-12-10T00:00:00+00:00",
        "phase": "verifier",
        "error": "ConnectionError('the sandbox pod is gone')",
    }
    environment, _ = _stop_a_hanging_relay(
        tmp_path,
        monkeypatch,
        outcome=dataclasses.replace(_empty_relay_outcome(), proxy_exit=earlier),
    )

    await environment.stop(delete=False)

    (outcome,) = Host.event_sink.outcomes
    assert outcome.proxy_exit is not None
    assert {
        key: value
        for key, value in outcome.proxy_exit.items()
        if key != "close_timeout_at"
    } == {**earlier, "close_timeout": _timed_out(limit, cut_wait)}
    assert isinstance(outcome.proxy_exit["close_timeout_at"], str)


async def test_a_cut_close_that_fails_after_the_stop_logs_its_error_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A cut close that its cancellation does not end is held until it ends. Its error
    then is logged as a warning, and asyncio reports no task exception never
    retrieved."""
    _ = _short_close_limits(monkeypatch)
    environment, relay = _stop_a_hanging_relay(
        tmp_path,
        monkeypatch,
        deaf=True,
        error=RuntimeError("relay close failed after the stop"),
    )
    reports: list[str] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(
        lambda _loop, context: reports.append(str(context["message"]))
    )
    try:
        await environment.stop(delete=False)
        relay.released.set()
        for _ in range(5):
            await asyncio.sleep(0)
        _ = gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert Host.event_sink.order == ["relay.close", "relay.close", "sink.close", "stop"]
    assert [
        record.exc_info[1] if record.exc_info else None
        for record in caplog.records
        if record.levelname == "WARNING"
        and record.getMessage() == "A cut relay close ended with an error"
    ] == [relay.error]
    assert reports == []


async def test_a_cancelled_stop_still_stops_the_inner_environment_and_keeps_no_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment, _ = _stop_a_hanging_relay(tmp_path, monkeypatch)
    order = Host.event_sink.order
    stopping = asyncio.create_task(environment.stop(delete=False))
    while "relay.close" not in order:
        await asyncio.sleep(0)

    _ = stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    assert order == ["relay.close", "stop"]
    assert environment.outcome is None
    assert Host.event_sink.outcomes == []


async def test_a_stop_cancelled_in_its_wait_for_a_cut_close_holds_the_close_and_logs_its_error_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A cancellation that interrupts ``stop`` as it waits for a cut close that still
    runs propagates, after the inner stop. The close is held in ``_CUT_CLOSES`` until
    it ends; its error is then logged once, as a cut close's, and ``stop`` logs
    nothing."""
    limit, cut_wait = _short_close_limits(monkeypatch)
    # The cut stays where ``_short_close_limits`` puts it: ``stop`` cuts the close
    # ``2 * _CUT_CLOSE_WAIT_SEC`` before ``RELAY_CLOSE_TIMEOUT_SEC``, and the limit
    # below is that cut plus two of the new waits. The wait after the cut lasts 5 s,
    # not 0.1 s: the cancellation below must land within that wait, which a slow step
    # of a loaded runner could otherwise end first.
    long_cut_wait = 5.0
    monkeypatch.setattr(relay_environment, "_CUT_CLOSE_WAIT_SEC", long_cut_wait)
    monkeypatch.setattr(
        relay_environment,
        "RELAY_CLOSE_TIMEOUT_SEC",
        limit - 2 * cut_wait + 2 * long_cut_wait,
    )
    # A set of this test's own: no close an earlier test cut and left running is in it.
    monkeypatch.setattr(
        relay_environment, "_CUT_CLOSES", set[asyncio.Task[RelayOutcome]]()
    )
    error = RuntimeError("relay close failed after the stop was cancelled")
    environment, relay = _stop_a_hanging_relay(
        tmp_path, monkeypatch, deaf=True, error=error
    )
    stopping = asyncio.create_task(environment.stop(delete=False))
    # The close ignores its cut, so ``stop`` now waits for it.
    await asyncio.wait_for(relay.cut.wait(), timeout=5)

    _ = stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping

    assert Host.event_sink.order == ["relay.close", "stop"]
    assert Host.event_sink.outcomes == []
    assert [close.done() for close in relay_environment._CUT_CLOSES] == [False]
    assert [record for record in caplog.records if record.exc_info] == []
    stop_logs = (
        "The relay's or the host sink's close failed; the inner environment stops next"
    )
    assert stop_logs not in caplog.messages
    # The close still runs, so the interrupted wait held it rather than logging it.
    interrupted_logs = "A relay close ended with an error as stop was interrupted"
    assert interrupted_logs not in caplog.messages
    (held,) = relay_environment._CUT_CLOSES

    relay.released.set()
    _ = await asyncio.wait({held}, timeout=5)

    assert not relay_environment._CUT_CLOSES
    logged = [
        (record.getMessage(), record.exc_info[1])
        for record in caplog.records
        if record.exc_info
    ]
    assert logged == [("A cut relay close ended with an error", error)]
    assert stop_logs not in caplog.messages


@pytest.mark.parametrize(
    "hangs",
    [
        pytest.param(0, id="its-first-close"),
        pytest.param(1, id="its-second-close"),
    ],
)
async def test_a_close_that_fails_as_the_stop_is_cancelled_logs_its_error_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    hangs: int,
) -> None:
    """When the stop's cancellation is already due as a close fails, the cancellation
    propagates and the close's error is logged once, not lost."""
    _ = _short_close_limits(monkeypatch)
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    error = RuntimeError("relay close failed as the stop was cancelled")
    relay = StopCancellingRelay(order, error, hangs=hangs)
    environment.attach_relay(relay)
    stopping = asyncio.create_task(environment.stop(delete=False))
    relay.stopping = stopping
    # Should the hanging close never be cut, its release after 5 s ends the hang, so
    # this test fails instead of waiting forever.
    backstop = asyncio.get_running_loop().call_later(5, relay.released.set)

    with pytest.raises(asyncio.CancelledError):
        await stopping
    backstop.cancel()

    logged = [record.exc_info[1] for record in caplog.records if record.exc_info]
    assert logged == [error]
    assert order == [*["relay.close"] * (hangs + 1), "stop"]
    assert Host.event_sink.outcomes == []


async def test_a_cut_close_that_fails_as_the_stop_is_cancelled_is_not_held_and_logs_its_error_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When a cut close fails inside the wait after its cancellation and the stop's
    cancellation is already due, that cancellation propagates, after the inner stop.
    The close ended, so it is not held in ``_CUT_CLOSES``; its error is logged once, as
    one that ended as ``stop`` was interrupted."""
    _ = _short_close_limits(monkeypatch)
    # A set of this test's own: no close an earlier test cut and left running is in it.
    monkeypatch.setattr(
        relay_environment, "_CUT_CLOSES", set[asyncio.Task[RelayOutcome]]()
    )
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    error = RuntimeError("cut relay close failed as the stop was cancelled")
    relay = StopCancellingRelay(order, error, hangs=1, fails_on_its_cut=True)
    environment.attach_relay(relay)
    stopping = asyncio.create_task(environment.stop(delete=False))
    relay.stopping = stopping
    # Should the hanging close never be cut, its release after 5 s ends the hang, so
    # this test fails instead of waiting forever.
    backstop = asyncio.get_running_loop().call_later(5, relay.released.set)

    with pytest.raises(asyncio.CancelledError):
        await stopping
    backstop.cancel()

    assert relay.cut.is_set()
    assert order == ["relay.close", "stop"]
    assert Host.event_sink.outcomes == []
    assert not relay_environment._CUT_CLOSES
    logged = [
        (record.getMessage(), record.exc_info[1])
        for record in caplog.records
        if record.exc_info
    ]
    assert logged == [
        ("A relay close ended with an error as stop was interrupted", error)
    ]


async def test_a_failed_relay_close_gives_the_sink_nothing_and_still_stops_the_inner_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    environment.attach_relay(
        ClosingRelay(
            order,
            _empty_relay_outcome(),
            close_error=RuntimeError("relay close failed"),
        )
    )

    with pytest.raises(RuntimeError, match="relay close failed"):
        await environment.stop(delete=False)

    assert order == ["relay.close", "stop"]
    assert Host.event_sink.outcomes == []


async def test_a_failed_sink_close_still_stops_the_inner_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    Host.event_sink.close_error = RuntimeError("sink close failed")
    _record_the_inner_stop(monkeypatch, order)
    environment.attach_relay(ClosingRelay(order, _empty_relay_outcome()))

    with pytest.raises(RuntimeError, match="sink close failed"):
        await environment.stop(delete=False)

    assert order == ["relay.close", "sink.close", "stop"]


async def test_an_inner_stop_failure_propagates_after_the_sink_has_the_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order, error=RuntimeError("inner stop failed"))
    relay = ClosingRelay(order, _empty_relay_outcome())
    environment.attach_relay(relay)

    with pytest.raises(RuntimeError, match="inner stop failed"):
        await environment.stop(delete=False)

    assert order == ["relay.close", "sink.close", "stop"]
    assert Host.event_sink.outcomes == [relay.outcome]


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param("relay", id="the-relays-close"),
        pytest.param("sink", id="the-sinks"),
    ],
)
async def test_a_close_error_is_logged_before_an_inner_stop_error_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing: str,
) -> None:
    """When a close raises and the inner stop raises too, the inner stop's error
    propagates, with the close's as its context, and the close's error is logged once
    before the inner stop runs, so it is never lost."""
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    close_error = RuntimeError(f"the {failing} close failed")
    logged_before_the_inner_stop: list[BaseException | None] = []

    async def stop(_delete: bool) -> None:
        order.append("stop")
        logged_before_the_inner_stop.extend(
            record.exc_info[1] for record in caplog.records if record.exc_info
        )
        raise RuntimeError("inner stop failed")

    monkeypatch.setattr(_inner(), "stop", stop)
    if failing == "sink":
        Host.event_sink.close_error = close_error
        environment.attach_relay(ClosingRelay(order, _empty_relay_outcome()))
    else:
        environment.attach_relay(
            ClosingRelay(order, _empty_relay_outcome(), close_error=close_error)
        )

    with pytest.raises(RuntimeError, match="inner stop failed") as raised:
        await environment.stop(delete=False)

    assert raised.value.__context__ is close_error
    assert logged_before_the_inner_stop == [close_error]
    logged = [record.exc_info[1] for record in caplog.records if record.exc_info]
    assert logged == [close_error]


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


async def test_a_failed_relay_close_gives_the_sink_no_retained_runner_loop_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relay attached at ``stop`` clears a retained runner-loop outcome before its
    close, so a failed relay close gives the sink nothing at all."""
    Host.reset()
    environment = _environment(
        tmp_path,
        environment_class=Host,
        relay={"declared_models": ["anthropic/claude-test"]},
    )
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    environment.record_runner_loop_outcome(
        dataclasses.replace(_empty_relay_outcome(), mode="runner-loop")
    )
    environment.attach_relay(
        ClosingRelay(
            order,
            _empty_relay_outcome(),
            close_error=RuntimeError("relay close failed"),
        )
    )

    with pytest.raises(RuntimeError, match="relay close failed"):
        await environment.stop(delete=False)

    assert Host.event_sink.outcomes == []
    assert environment.outcome is None
    assert order == ["relay.close", "stop"]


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


@pytest.mark.parametrize(
    ("relay_class", "closes"),
    [
        pytest.param(HangingRelay, 2, id="from-the-second-close"),
        pytest.param(CutReturningRelay, 1, id="from-the-cut-close"),
    ],
)
async def test_a_cut_close_outcome_keeps_the_trials_sandbox_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relay_class: type[HangingRelay],
    closes: int,
) -> None:
    """After a cut, the sink gets the outcome of the cut close, when that close
    swallows its cancellation and returns it within the cut wait, with no second
    close; or else the outcome of the relay's second close. It is the relay's outcome
    with the time-out in its ``proxy_exit``, so never a complete one, and it still has
    the trial's sandbox events among the relay's own, by start, as every outcome has
    in full recording."""
    limit, cut_wait = _short_close_limits(monkeypatch)
    environment = _host_environment(tmp_path)
    order = Host.event_sink.order
    _record_the_inner_stop(monkeypatch, order)
    now = datetime.datetime.now(datetime.UTC)
    early, late = (
        inspect_ai.event.InfoEvent(data=name, timestamp=at)
        for name, at in (
            ("early", now - datetime.timedelta(hours=1)),
            ("late", now + datetime.timedelta(hours=1)),
        )
    )
    relay = relay_class(
        order, dataclasses.replace(_empty_relay_outcome(), events=[late, early])
    )
    environment.attach_relay(relay)
    await environment.exec("true")
    # Should the close never be cut, its release after 5 s ends the hang, so this test
    # fails instead of waiting forever.
    backstop = asyncio.get_running_loop().call_later(5, relay.released.set)

    await environment.stop(delete=False)
    backstop.cancel()

    [closed] = Host.event_sink.outcomes
    assert closed.proxy_exit is not None
    assert closed.proxy_exit["close_timeout"] == _timed_out(limit, cut_wait)
    [done] = _sandbox_events(Host.event_sink.records)
    assert closed.events == [early, done, late]
    assert (
        dataclasses.replace(closed, proxy_exit=None, events=relay.outcome.events)
        == relay.outcome
    )
    assert order == [*["relay.close"] * closes, "sink.close", "stop"]
