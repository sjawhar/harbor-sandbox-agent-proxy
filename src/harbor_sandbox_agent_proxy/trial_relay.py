"""Per-trial lifecycle for the sandbox model relay.

One relay owns the proxy task, phase-specific caller keys, selected agent conversation,
and an injected event sink for one Harbor trial. The proxy remains open across all agent
and verifier phases; its request handlers read ``current_policy`` for every call.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime
import json
import logging
import re
import time
from collections.abc import Callable, Collection, Generator, Sequence
from typing import Awaitable, Final
from uuid import uuid4

import anyio
import harbor.environments.base as harbor_environment_base
import harbor.models.task.config as harbor_task_config
import httpx
import inspect_ai.event
import inspect_ai.model
import inspect_ai.tool
import inspect_ai.util
import pydantic
from inspect_ai.agent import BridgedToolsSpec

from . import model_events
from .config import RelayConfig
from .connection import AgentConnection, served_connection_env
from .conversation import BridgeConversationSelector
from .outcome import EventSink, RelayOutcome, TrialIdentity, redact
from .proxy import sandbox_model_proxy
from .relay import (
    GATEWAY_TIMEOUT,
    RecordedByteCapReceipt,
    RelayCall,
    RelayCallStarted,
    RelayPhase,
    RelayPolicy,
    bridged_tool_prefixes,
    mint_caller_key,
    relay_methods,
)
from .routing import RequestDialect, RouteCall
from .sandbox_adapter import HarborSandboxEnvironment
from .sandbox_binding import bind_sandbox_environment
from .task_metadata import BridgedMcpServer

_PROXY_READY_TIMEOUT_SEC = 30.0
_PROXY_READY_INTERVAL_SEC = 0.1
logger = logging.getLogger(__name__)


def _nothing() -> Collection[str]:
    return ()


@dataclasses.dataclass
class TrialRelay:
    """Run and record one installed Harbor agent's in-sandbox model proxy."""

    trial: TrialIdentity
    config: RelayConfig
    route: RouteCall
    sink: EventSink
    connection: AgentConnection
    bridged_servers: Sequence[BridgedMcpServer] = ()
    protected: Callable[[], Collection[str]] = _nothing
    environment: harbor_environment_base.BaseEnvironment | None = None
    agent_key: str = dataclasses.field(default_factory=mint_caller_key)
    port: int | None = None
    phase: RelayPhase = "agent"
    verifier_key: str = dataclasses.field(default_factory=mint_caller_key)
    calls: list[RelayCall] = dataclasses.field(default_factory=list)
    events: list[inspect_ai.event.Event] = dataclasses.field(default_factory=list)
    verifier_conversation: dict[str, pydantic.JsonValue] | None = None
    refusal_reason: str | None = None
    record_error: Exception | None = None
    _answered_agent_calls: int = 0
    _counts: dict[str, int] = dataclasses.field(
        default_factory=lambda: {
            "agent_calls": 0,
            "verifier_calls": 0,
            "failed_calls": 0,
            "refused_calls": 0,
            "unconverted_calls": 0,
            "unanswered_calls": 0,
        }
    )
    # Each call the forwarder started whose record has not arrived yet, by its uuid.
    _pending: dict[str, RelayCallStarted] = dataclasses.field(default_factory=dict)
    # Each agent call the end of its turn completed as unanswered whose record may
    # still arrive.
    _ended_unanswered: set[str] = dataclasses.field(default_factory=set)
    # Held while the relay writes the errors of what a turn or the trial ended with; a
    # late completion of one of them waits for it, so it is written last.
    _completing: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)
    # The task ``close`` writes the trial-end errors in, held so a cancelled ``close``
    # leaves it running to the end.
    _final_writes: asyncio.Future[None] | None = None
    # Each event kept in ``events``, by uuid: its index there.
    _event_index: dict[str, int] = dataclasses.field(default_factory=dict)
    # The agent's proposed tool calls no request has answered yet.
    _tools: model_events.ToolCallTracker = dataclasses.field(
        default_factory=model_events.ToolCallTracker
    )
    # Each served bridged tool call still running, by its event's uuid.
    _running_tools: dict[str, inspect_ai.event.ToolEvent] = dataclasses.field(
        default_factory=dict
    )
    _dropped_betas: set[str] = dataclasses.field(default_factory=set)
    _terminal_receipts: dict[RelayPhase, RecordedByteCapReceipt] = dataclasses.field(
        default_factory=dict
    )
    _selector: BridgeConversationSelector = dataclasses.field(
        default_factory=BridgeConversationSelector
    )
    _answered_agent_events: list[inspect_ai.event.ModelEvent] = dataclasses.field(
        default_factory=list
    )
    # Each answered agent call whose event did not convert: its index in `calls`, its
    # method and the type of the converter's error.
    _unconverted_agent_calls: list[tuple[int, str, str]] = dataclasses.field(
        default_factory=list
    )
    _checked_conversation: list[inspect_ai.model.ChatMessage] | None = None
    _proxy_task: asyncio.Task[None] | None = None
    _proxy_stop: asyncio.Event | None = None
    _proxy_exit: dict[str, object] | None = None
    _bridged_tools: tuple[BridgedToolsSpec, ...] = ()
    _caller_keys: set[str] = dataclasses.field(default_factory=set)

    def __post_init__(self) -> None:
        if self.port is None:
            self.port = self.config.port
        self._caller_keys.update((self.agent_key, self.verifier_key))

    @property
    def caller_keys(self) -> frozenset[str]:
        """Every caller key this relay minted across all of its phases."""
        return frozenset(self._caller_keys)

    @property
    def declared_models(self) -> frozenset[str]:
        """Models admitted by this trial's immutable relay configuration."""
        return frozenset(self.config.declared_models)

    def protected_values(self) -> frozenset[str]:
        """Expose redaction values in memory only; records never receive key values."""
        return frozenset({*self.caller_keys, *self.protected()})

    def mcp_server_configs(self) -> list[harbor_task_config.MCPServerConfig]:
        """The loopback MCP endpoints an installed agent receives when it starts."""
        assert self.port is not None
        return [
            harbor_task_config.MCPServerConfig(
                name=server.name,
                transport="streamable-http",
                url=f"http://localhost:{self.port}/mcp/{server.name}",
            )
            for server in self.bridged_servers
        ]

    def phase_env(self) -> dict[str, str]:
        """The current phase's declared model-connection variables."""
        assert self.port is not None
        caller_key = self.agent_key if self.phase == "agent" else self.verifier_key
        connection = self.connection.proxy_env(key=caller_key, port=self.port)
        if self.phase == "agent":
            return connection
        return {
            **served_connection_env(key=caller_key, port=self.port),
            **connection,
        }

    async def open_agent_phase(self) -> None:
        """Start the proxy and hold its task-bound resources until ``close``."""
        if self._proxy_task is not None:
            raise RuntimeError("the trial relay is already open")
        if self.environment is None:
            return
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        stop = asyncio.Event()
        task = asyncio.create_task(self._hold_proxy(ready=ready, stop=stop))
        try:
            await ready
        except BaseException:
            stop.set()
            await task
            raise
        self._proxy_stop = stop
        self._proxy_task = task

    async def end_agent_phase(self) -> None:
        """Swap credentials, complete what the agent's turn left pending, and select the
        conversation the verifier may inspect."""
        self.phase = "verifier"
        self.verifier_key = mint_caller_key()
        self._caller_keys.add(self.verifier_key)
        await self._complete_pending(_TURN_ENDED)
        selected = self._selector.selected
        if self.config.record == "usage":
            self.refusal_reason = "the conversation is not recorded in usage mode"
            self.verifier_conversation = {"refused": self.refusal_reason}
            return
        if self._unconverted_agent_calls:
            index, method, error_type = self._unconverted_agent_calls[0]
            self.refusal_reason = (
                f"the relay could not convert {len(self._unconverted_agent_calls)} "
                + "answered agent call(s), so the conversation it selects could leave "
                + f"them out; the first is calls[{index}], a {method} call whose "
                + f"conversion raised {error_type}"
            )
            self.verifier_conversation = {"refused": self.refusal_reason}
            return
        if self._answered_agent_calls == 0 or selected is None:
            self.refusal_reason = (
                "the agent made no answered model call through the relay"
            )
            self.verifier_conversation = {"refused": self.refusal_reason}
            return
        selected_index = next(
            (
                index
                for index, event in enumerate(self._answered_agent_events)
                if event.output is selected.output
            ),
            None,
        )
        if selected_index is None:
            self.refusal_reason = "the relay selected a conversation with no corresponding recorded response"
            self.verifier_conversation = {"refused": self.refusal_reason}
            return
        checked = _conversation_as_recorded(
            selected.messages, self._answered_agent_events[:selected_index]
        )
        if isinstance(checked, str):
            self.refusal_reason = checked
            self.verifier_conversation = {"refused": checked}
            return
        self._checked_conversation = checked
        self.verifier_conversation = {
            "messages": [message.model_dump(mode="json") for message in checked]
        }

    async def resume_agent_phase(self) -> None:
        """Re-enter the agent phase for a later step of a multi-step trial."""
        self.phase = "agent"
        self.verifier_conversation = None
        self._checked_conversation = None
        self.refusal_reason = None

    async def close(self) -> RelayOutcome:
        """Stop the proxy and return every fact the host-side environment needs.

        Whatever is still pending then (a call the forwarder started whose record never
        came, a proposed tool call, a served tool) is completed as an errored event the
        sink records; such a call is counted in ``unanswered_calls``. Those writes run
        as a task of their own, shielded: when ``close`` is cancelled, the cancellation
        propagates at once and the writes still finish."""
        task, self._proxy_task = self._proxy_task, None
        stop, self._proxy_stop = self._proxy_stop, None
        if stop is not None:
            stop.set()
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                self._proxy_exit = {"at": _now_json(), "phase": self.phase}
            except Exception as error:
                logger.warning(
                    "The trial relay proxy exited with an error", exc_info=True
                )
                self._proxy_exit = {
                    "at": _now_json(),
                    "phase": self.phase,
                    "error": repr(error),
                }
        self._final_writes = asyncio.ensure_future(self._complete_pending(_TRIAL_ENDED))
        await asyncio.shield(self._final_writes)
        return self._outcome()

    async def _complete_pending(self, ended: _Ending) -> None:
        """Complete, as errored events naming ``ended``, the proposed tool calls no
        request answered, the served tools still running, and the started calls with no
        record (each counted in ``unanswered_calls``): at the end of the agent's turn
        only the agent's calls, at the end of the trial every one.

        It writes while it holds ``_completing``: a call or tool it took that finishes
        after all waits for that lock, so its completion is written after, and
        supersedes, the error. Each is taken from its registry just before its own
        write, so one answered meanwhile is skipped, and one whose write is cancelled is
        put back, with every one not yet taken left in place, for ``close`` to
        complete."""
        async with self._completing:
            at = datetime.datetime.now(datetime.UTC)
            for call_id in self._tools.unanswered():
                proposal = self._tools.take(call_id)
                if proposal is None:
                    continue
                try:
                    with self._keeping_failure():
                        await self._record_event(
                            model_events.unanswered_tool_event(
                                proposal, at=at, reason=ended.tool_call
                            )
                        )
                except BaseException:
                    self._tools.restore(proposal)
                    raise
            for key in list(self._running_tools):
                running = self._running_tools.pop(key, None)
                if running is None:
                    continue
                try:
                    with self._keeping_failure():
                        await self._record_event(
                            _unfinished(running, at=at, reason=ended.tool)
                        )
                except BaseException:
                    self._running_tools[key] = running
                    raise
            for started in list(self._pending.values()):
                if ended is _TURN_ENDED and started.phase != "agent":
                    continue
                if self._pending.pop(started.uuid, None) is None:
                    continue
                if ended is _TURN_ENDED:
                    self._ended_unanswered.add(started.uuid)
                try:
                    await self._complete_unanswered(started, at=at, error=ended.call)
                except BaseException:
                    self._pending[started.uuid] = started
                    self._ended_unanswered.discard(started.uuid)
                    self._counts["unanswered_calls"] -= 1
                    raise

    async def _complete_unanswered(
        self, started: RelayCallStarted, *, at: datetime.datetime, error: str
    ) -> None:
        self._counts["unanswered_calls"] += 1
        with self._keeping_failure():
            await self._record_event(
                await model_events.unanswered_model_event(started, at=at, error=error)
            )

    async def abandoned(self, started: RelayCallStarted, error: BaseException) -> None:
        """Complete, at once, the pending event of a call the forwarder started that
        ended without a record: its handler raised an error that is not the gateway's,
        or was cancelled. It counts in ``unanswered_calls``; a sink failure is kept in
        ``record_error``, so the call's own error is the one that propagates."""
        if self._pending.pop(started.uuid, None) is None:
            return  # the end of the agent's turn already completed it
        reason = (
            "the relay failed before the gateway answered: "
            + f"{type(error).__name__}: {str(error)[:500]}"
            if isinstance(error, Exception)
            else "the call was cancelled before the gateway answered"
        )
        await self._complete_unanswered(
            started, at=datetime.datetime.now(datetime.UTC), error=reason
        )

    @contextlib.contextmanager
    def _keeping_failure(self) -> Generator[None]:
        """Log a sink failure to record an event the relay completes on its own (at the
        end of a turn or the trial, or of an abandoned call) and keep the first one in
        ``record_error``, as ``record`` does, without raising it: the outcome must still
        be returned, and an abandoned call's own error must propagate."""
        try:
            yield
        except Exception as error:
            logger.warning(
                "The trial relay could not record an event it completed", exc_info=True
            )
            if self.record_error is None:
                self.record_error = error

    async def _start_event(self, event: inspect_ai.event.Event) -> None:
        """Pass a pending event to the sink, preserving its first failure."""
        try:
            await self.sink.started(event)
        except Exception as error:
            if self.record_error is None:
                self.record_error = error
            raise

    async def _record_event(self, event: inspect_ai.event.Event) -> None:
        """Keep a completed event in full mode (``_keep``) and pass it to the sink,
        preserving the sink's first failure."""
        self._keep(event)
        try:
            await self.sink.record(event)
        except Exception as error:
            if self.record_error is None:
                self.record_error = error
            raise

    def _keep(self, event: inspect_ai.event.Event) -> None:
        """Keep a completed event in full mode: a revision of one already kept (the
        same uuid) replaces it where it is, so the outcome holds each event once."""
        if self.config.record != "full":
            return
        key = str(event.uuid)
        index = self._event_index.get(key)
        if index is None:
            self._event_index[key] = len(self.events)
            self.events.append(event)
        else:
            self.events[index] = event

    def _outcome(self) -> RelayOutcome:
        return RelayOutcome(
            mode="relay",
            calls=list(self.calls),
            events=list(self.events),
            conversation=(
                None
                if self._checked_conversation is None
                else list(self._checked_conversation)
            ),
            answered_agent_calls=self._answered_agent_calls,
            counts=dict(self._counts),
            dropped_betas=frozenset(self._dropped_betas),
            refusal_reason=self.refusal_reason,
            proxy_exit=self._proxy_exit,
            runner_atif=None,
            runner_atif_sha256=None,
            record_error=repr(self.record_error)
            if self.record_error is not None
            else None,
            terminal_receipts=tuple(self._terminal_receipts.values()),
        )

    def current_policy(self) -> tuple[RelayPhase, RelayPolicy]:
        """The phase and complete policy the next forwarder call applies."""
        allowed_betas = self.config.allowed_betas
        tools = self.config.tools
        if self.phase == "verifier":
            if self.config.verifier_allowed_betas is not None:
                allowed_betas = self.config.verifier_allowed_betas
            if self.config.verifier_tools is not None:
                tools = self.config.verifier_tools
        bridged = {
            spec.name: frozenset(
                inspect_ai.tool.ToolDef(tool).name for tool in spec.tools
            )
            for spec in self._bridged_tools
        }
        return self.phase, RelayPolicy(
            caller_key=self.agent_key if self.phase == "agent" else self.verifier_key,
            allowed_models=self.declared_models,
            tools=tools,
            permitted_tool_names=frozenset(self.config.permitted_tool_names),
            permitted_tool_prefixes=self.config.permitted_tool_prefixes,
            bridged=bridged if self.phase == "agent" else {},
            allowed_betas=(None if allowed_betas is None else frozenset(allowed_betas)),
            max_request_bytes=self.config.max_request_bytes,
            max_calls=self.config.max_calls,
            max_recorded_bytes=self.config.max_recorded_bytes,
            max_attempts=self.config.max_attempts,
            recorded_response_headers=frozenset(self.config.recorded_response_headers),
            usage_detail=self.config.usage_detail,
        )

    async def _hold_proxy(
        self, *, ready: asyncio.Future[None], stop: asyncio.Event
    ) -> None:
        assert self.environment is not None
        assert self.port is not None
        try:
            async with contextlib.AsyncExitStack() as stack:
                sandbox = stack.enter_context(
                    bind_sandbox_environment(
                        HarborSandboxEnvironment(
                            self.environment,
                            default_user="root",
                            polling_interval=self.config.polling_interval,
                        )
                    )
                )
                self._bridged_tools = tuple(await self._create_bridged_tools(stack))
                async with httpx.AsyncClient(timeout=GATEWAY_TIMEOUT) as client:
                    proxy = await stack.enter_async_context(
                        sandbox_model_proxy(
                            sandbox,
                            methods=relay_methods(
                                self.current_policy,
                                self.route,
                                record=self.record,
                                client=client,
                                record_terminal_receipt=self.record_terminal_receipt,
                                started=self.started,
                                abandoned=self.abandoned,
                            ),
                            port=self.port,
                            bridged_tools=self._bridged_tools,
                            polling_interval=self.config.polling_interval,
                        )
                    )
                    self.port = proxy.port
                    await _wait_for_proxy(sandbox, port=proxy.port)
                    if not ready.done():
                        ready.set_result(None)
                    await stop.wait()
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
                return
            self._proxy_exit = {"at": _now_json(), "phase": self.phase}
            raise

    async def _create_bridged_tools(
        self, stack: contextlib.AsyncExitStack
    ) -> list[BridgedToolsSpec]:
        specs: list[BridgedToolsSpec] = []
        for server in self.bridged_servers:
            mcp_server = inspect_ai.tool.mcp_server_sandbox(
                name=server.name, command=server.command, args=list(server.args)
            )
            source = inspect_ai.tool.mcp_tools(mcp_server)
            await stack.enter_async_context(inspect_ai.tool.mcp_connection(source))
            tools = await source.tools()
            specs.append(
                BridgedToolsSpec(
                    name=server.name,
                    tools=[
                        phase_guarded_tool(
                            tool,
                            server=server.name,
                            phase=lambda: self.phase,
                            refused=self._record_refused_tool_call,
                            served=self._serve_tool,
                        )
                        for tool in tools
                        if inspect_ai.tool.ToolDef(tool).name
                        not in server.exclude_tools
                    ],
                    require_proposal=server.require_proposal,
                )
            )
        return specs

    async def _serve_tool(
        self,
        server: str,
        function: str,
        arguments: dict[str, pydantic.JsonValue],
        run: Callable[[], Awaitable[inspect_ai.tool.ToolResult]],
    ) -> inspect_ai.tool.ToolResult:
        """Run a bridged tool the agent called in its turn, recording it as a pending
        ``ToolEvent`` while it runs and completed when it returns or raises.

        When an answered agent call proposed this call (a tool call under a name this
        server's tool is known by, with the same arguments), the served call completes
        that proposal's pending event instead of starting one, so one tool call is one
        event. Recorded in either mode; full mode also keeps it in ``events``."""
        began = datetime.datetime.now(datetime.UTC)
        facts = {model_events.RELAY_METADATA_KEY: {"phase": "agent", "server": server}}
        proposal = self._tools.claim(_served_names(server, function), arguments)
        if proposal is None:
            running = inspect_ai.event.ToolEvent(
                id=str(uuid4()),
                function=function,
                arguments=arguments,
                pending=True,
                timestamp=began,
                metadata=facts,
            )
            await self._start_event(running)
        else:
            running = proposal.model_copy(
                update={
                    "timestamp": began,
                    "metadata": {**(proposal.metadata or {}), **facts},
                }
            )
        self._running_tools[str(running.uuid)] = running
        try:
            result = await run()
        except BaseException as error:
            failure = (
                inspect_ai.tool.ToolCallError("unknown", str(error))
                if isinstance(error, Exception)
                else inspect_ai.tool.ToolCallError(
                    "cancelled", "the tool call was cancelled before it returned"
                )
            )
            with anyio.CancelScope(shield=True):
                await self._finish_tool(running, error=failure)
            raise
        await self._finish_tool(running, result=result)
        return result

    async def _finish_tool(
        self,
        running: inspect_ai.event.ToolEvent,
        *,
        result: inspect_ai.tool.ToolResult = "",
        error: inspect_ai.tool.ToolCallError | None = None,
    ) -> None:
        """Complete a served tool's event. One the end of the agent's turn already
        took is completed again once that end has written its error (``_completing``),
        so this outcome supersedes the error; when that end was cancelled and put the
        tool back, it is taken again, so ``close`` does not error it after."""
        key = str(running.uuid)
        late = self._running_tools.pop(key, None) is None
        async with self._completing if late else contextlib.nullcontext():
            self._running_tools.pop(key, None)
            finished = datetime.datetime.now(datetime.UTC)
            await self._record_event(
                running.model_copy(
                    update={
                        "pending": None,
                        "result": result,
                        "error": error,
                        "completed": finished,
                        "working_time": (finished - running.timestamp).total_seconds(),
                    }
                )
            )

    async def _record_refused_tool_call(
        self, event: inspect_ai.event.ToolEvent
    ) -> None:
        if self.config.record == "usage":
            await self.sink.record(event)
            allowed = {
                inspect_ai.tool.ToolDef(tool).name
                for spec in self._bridged_tools
                for tool in spec.tools
            }
            self._append_usage_line(
                {
                    "call_id": event.uuid,
                    "call_id_source": "generated",
                    "trial": self.trial.name,
                    "phase": self.phase,
                    "kind": "tool_refused",
                    "tool": event.function if event.function in allowed else None,
                    "refused": "tool_outside_agent_phase",
                }
            )
            return
        self._keep(event)
        await self.sink.record(event)

    def _append_usage_line(self, line: dict[str, object]) -> None:
        # Every string value is redacted before the line is serialized, so a protected
        # value the JSON text escapes is redacted too and the line stays valid JSON.
        text = json.dumps(redact(line, self.protected_values()), sort_keys=True)
        destination = self.trial.directory / "sandbox-agent-proxy" / "usage.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    def _declared_or_none(self, model: str | None, provider: str) -> str | None:
        """``model`` when a declaration names it, bare or under ``provider``; else None."""
        if model is not None and any(
            declared in (model, f"{provider}/{model}")
            for declared in self.config.declared_models
        ):
            return model
        return None

    def _usage_detail(self, call: RelayCall) -> dict[str, object]:
        """The seven keys a usage line carries under ``usage_detail``."""
        return {
            "caller_model": self._declared_or_none(call.caller_model, call.provider),
            "upstream_model": call.model,
            "response_headers": call.response_headers,
            **_stop(call),
            "transport_failure": call.transport_failure,
            "response_id": _token(call.response_id, limit=128),
        }

    def _count_call(self, call: RelayCall) -> None:
        """Count ``call`` in its phase, and keep each ``anthropic-beta`` value its
        confinement dropped."""
        self._counts[f"{call.phase}_calls"] += 1
        self._dropped_betas.update(
            stripped.removeprefix("anthropic-beta:")
            for stripped in call.stripped
            if stripped.startswith("anthropic-beta:")
        )

    def _count_failure(self, event: inspect_ai.event.ModelEvent) -> str | None:
        """Count ``event``'s call in ``unconverted_calls`` when the caller got an answer
        whose request or response did not convert, else in ``failed_calls`` when the
        event errored; return that conversion error's type name, else None."""
        error_type = model_events.conversion_error_type(event)
        if error_type is not None:
            self._counts["unconverted_calls"] += 1
        elif event.error is not None:
            self._counts["failed_calls"] += 1
        return error_type

    async def _record_usage(self, call: RelayCall) -> None:
        """Count one call, pass its model event and the tool calls it proposes to the sink
        live, and append its token usage to usage.jsonl; keep no call or event in memory.

        A call counts as ``record`` counts it in full mode: one the gateway answered but
        whose request or response does not convert counts in ``unconverted_calls``, not
        in ``failed_calls``, and not as an answered agent call, and its line writes the
        counts its answer reported.

        Under ``usage_detail`` a model call's line also carries seven keys (a refused
        tool call's line does not): ``caller_model``, the declared model the host's route
        names (``Route.caller_model``), written only when a declaration names it, as
        ``model`` is; ``upstream_model``, the name the host's route selected to send
        upstream, whatever it is, so a host that rewrites the model keeps both names;
        ``response_headers``, only the headers the config names; ``stop_reason`` and
        ``stop_category``, a Messages answer's ``stop_reason`` and
        ``stop_details.category``; ``transport_failure``; and ``response_id``, the
        upstream's id for its answer, kept when a stream it started ends in an error
        event, fails to assemble or meets a transport error. A failed stream's counts
        and stop are the ones it reported before it failed, its output count null.
        With ``usage_detail`` false the line has only its base keys. A response header
        the config names is kept in the call's record either way, so it grows the line's
        ``recorded_bytes``.
        """
        self._count_call(call)
        try:
            event = await model_events.model_event_from_call(call)
            usage = None
            if event is None:
                self._counts["refused_calls"] += 1
            else:
                error_type = self._count_failure(event)
                proposing = (
                    self.phase == "agent"
                    and call.phase == "agent"
                    and model_events.answered_body(call) is not None
                    and error_type is None
                )
                if proposing:
                    self._answered_agent_calls += 1
                usage = event.output.usage
                if usage is None and event.error is not None:
                    usage = await _error_usage(call)
                await self.sink.record(event)
                if proposing:
                    for tool in self._tools.propose(event):
                        await self.sink.started(tool)
            line: dict[str, object] = {
                **_call_id(call),
                "dialect": _dialect(call),
                "trial": self.trial.name,
                "phase": call.phase,
                "ts_request": call.ts_request.isoformat(),
                "ts_response": call.ts_response.isoformat(),
                "model": self._declared_or_none(call.model, call.provider),
                "status": call.status,
                "refused": _refusal_code(call.refused),
                **_reported_counts(call, usage),
                "request_bytes": len(json.dumps(call.request).encode("utf-8")),
                "response_bytes": len(json.dumps(call.response).encode("utf-8")),
                "recorded_bytes": len(call.model_dump_json().encode("utf-8")),
            }
            if self.config.usage_detail:
                line.update(self._usage_detail(call))
            self._append_usage_line(line)
        except Exception as error:
            if self.record_error is None:
                self.record_error = error
            raise

    def record_terminal_receipt(self, receipt: RecordedByteCapReceipt) -> None:
        """Keep at most the first recorded-byte-cap receipt for each phase."""
        self._terminal_receipts.setdefault(receipt.phase, receipt)

    async def started(self, started: RelayCallStarted) -> None:
        """Pass the pending model event of a call the forwarder is about to send to the
        sink, in either record mode, and hold the call until its record completes it.

        In the agent's turn, an agent call's request first completes each proposed tool
        call it carries the result of: the agent answered them by sending it.

        The first sink failure is preserved and re-raised, as ``record`` does; a call
        whose pending event the sink refused is not held, since it is never sent."""
        try:
            event = await model_events.pending_model_event(started)
        except Exception as error:
            if self.record_error is None:
                self.record_error = error
            raise
        if event is not None:
            if self.phase == "agent" and started.phase == "agent":
                for tool in self._tools.resolve(event.input, at=started.ts_request):
                    await self._record_event(tool)
            await self._start_event(event)
        self._pending[started.uuid] = started

    async def record(self, call: RelayCall) -> None:
        """Append one call and its Inspect events, preserving the first sink failure.

        A call the end of the agent's turn completed as unanswered that is answered
        after all is no longer counted as unanswered: once that end has written its
        error (``_completing``), its event completes it again, superseding the error."""
        if self._pending.pop(call.uuid, None) is None and (
            call.uuid in self._ended_unanswered
        ):
            async with self._completing:
                # The end of the turn, cancelled, may have put the call back uncounted.
                self._pending.pop(call.uuid, None)
                if call.uuid in self._ended_unanswered:
                    self._ended_unanswered.discard(call.uuid)
                    self._counts["unanswered_calls"] -= 1
                await self._record_call(call)
            return
        await self._record_call(call)

    async def _record_call(self, call: RelayCall) -> None:
        if self.config.record == "usage":
            await self._record_usage(call)
            return
        # Its index is taken at the append: calls of concurrent requests may be appended
        # while this one's events are converted.
        index = len(self.calls)
        self.calls.append(call)
        self._count_call(call)
        try:
            event = await model_events.model_event_from_call(call)
            if event is None:
                self._counts["refused_calls"] += 1
                return
            # The caller got the gateway's answer by the rule the event conversion reads
            # too (`model_events.answered_body`); the conversion names the error type of
            # such a call whose request or response did not convert.
            answered = model_events.answered_body(call) is not None
            error_type = self._count_failure(event)
            proposing = False
            if self.phase == "agent" and call.phase == "agent" and answered:
                if error_type is not None:
                    # The selector never sees this call, so `end_agent_phase` refuses
                    # the verifier's conversation for it.
                    self._unconverted_agent_calls.append(
                        (index, call.method, error_type)
                    )
                else:
                    self._selector.observe(event.input, event.output)
                    self._answered_agent_events.append(event)
                    self._answered_agent_calls += 1
                    proposing = True
            self._keep(event)
            await self.sink.record(event)
            if proposing:
                for tool in self._tools.propose(event):
                    await self.sink.started(tool)
        except Exception as error:
            if self.record_error is None:
                self.record_error = error
            raise


# Runs a bridged tool the agent called in its turn and records it: given the server's
# name, the tool's name, the arguments and the call that runs the tool, it returns the
# tool's result or raises its error.
type ServeTool = Callable[
    [
        str,
        str,
        dict[str, pydantic.JsonValue],
        Callable[[], Awaitable[inspect_ai.tool.ToolResult]],
    ],
    Awaitable[inspect_ai.tool.ToolResult],
]


def phase_guarded_tool(
    tool: inspect_ai.tool.Tool,
    *,
    server: str,
    phase: Callable[[], RelayPhase],
    refused: Callable[[inspect_ai.event.ToolEvent], Awaitable[None]],
    served: ServeTool,
) -> inspect_ai.tool.Tool:
    """Serve a bridged task tool only during the agent's turn, through ``served``, which
    runs and records it; outside the turn, pass the refusal's ``ToolEvent`` to
    ``refused`` and raise a ``ToolError``."""
    inner = inspect_ai.tool.ToolDef(tool)

    async def guard(**arguments: pydantic.JsonValue) -> inspect_ai.tool.ToolResult:
        current = phase()
        if current == "agent":
            return await served(
                server, inner.name, arguments, lambda: tool(**arguments)
            )
        message = (
            f"{server}/{inner.name} is not served outside the agent's turn "
            f"(relay phase: {current})"
        )
        now = datetime.datetime.now(datetime.UTC)
        await refused(
            inspect_ai.event.ToolEvent(
                id=str(uuid4()),
                function=inner.name,
                arguments=arguments,
                result="",
                error=inspect_ai.tool.ToolCallError("permission", message),
                pending=False,
                timestamp=now,
                completed=now,
                metadata={
                    model_events.RELAY_METADATA_KEY: {
                        "phase": current,
                        "server": server,
                        "refused": "outside the agent's turn",
                    }
                },
            )
        )
        raise inspect_ai.tool.ToolError(message)

    return inspect_ai.tool.ToolDef(
        guard,
        name=inner.name,
        description=inner.description,
        parameters=inner.parameters,
        parallel=inner.parallel,
        viewer=inner.viewer,
        model_input=inner.model_input,
        max_output=inner.max_output,
        options=inner.options,
    ).as_tool()


def _served_names(server: str, tool: str) -> frozenset[str]:
    """Each name an agent proposes ``server``'s ``tool`` by: bare, as Codex's namespace
    holds it, or under either prefix of ``bridged_tool_prefixes``."""
    return frozenset(
        {tool, *(prefix + tool for prefix in bridged_tool_prefixes(server))}
    )


@dataclasses.dataclass(frozen=True)
class _Ending:
    """Why the relay completes what is still pending, as each kind's error says it."""

    call: str
    tool_call: str
    tool: str


_TURN_ENDED: Final = _Ending(
    call="the agent's turn ended before the gateway answered",
    tool_call="the agent's turn ended before the agent answered the tool call",
    tool="the agent's turn ended before the tool returned",
)
_TRIAL_ENDED: Final = _Ending(
    call=model_events.UNANSWERED_ERROR,
    tool_call=model_events.UNANSWERED_TOOL_CALL,
    tool="the trial ended before the tool returned",
)


def _unfinished(
    running: inspect_ai.event.ToolEvent, *, at: datetime.datetime, reason: str
) -> inspect_ai.event.ToolEvent:
    """The errored completion, naming ``reason``, of a served tool still running."""
    return running.model_copy(
        update={
            "pending": None,
            "error": inspect_ai.tool.ToolCallError("unknown", reason),
            "completed": at,
            "working_time": (at - running.timestamp).total_seconds(),
        }
    )


# usage.jsonl carries no free text from a request or a refusal (a refusal message can
# echo the request's model field, which a caller may set to its key): only these codes.
USAGE_REFUSAL_CODES = frozenset(
    {
        "unauthenticated",
        "model_not_declared",
        "call_cap",
        "recorded_bytes_cap",
        "request_too_large",
        "request_rejected",
        "tool_outside_agent_phase",
    }
)


USAGE_DIALECTS = frozenset(dialect.value for dialect in RequestDialect)
_CALL_ID_HEADER = "x-bet-eval-call-id"


def _call_id(call: RelayCall) -> dict[str, str]:
    """The host's own call id when the call carried one (a bounded token), else the
    call's uuid, which its model events carry too."""
    for key, value in call.headers.items():
        if key.lower() == _CALL_ID_HEADER and _token(value, limit=128) is not None:
            return {"call_id": value, "call_id_source": "header"}
    return {"call_id": call.uuid, "call_id_source": "generated"}


def _dialect(call: RelayCall) -> str | None:
    value = str(getattr(call.dialect, "value", call.dialect))
    return value if value in USAGE_DIALECTS else None


def _stop(call: RelayCall) -> dict[str, str | None]:
    """A Messages answer's ``stop_reason`` and ``stop_details.category`` (a stream's from
    its assembled message, or from what it reported before it failed), each only as a
    short token; null where the answer names none and for every other dialect."""
    reason: object = None
    category: object = None
    if call.dialect == RequestDialect.MESSAGES and isinstance(call.response, dict):
        reason = call.response.get("stop_reason")
        details = call.response.get("stop_details")
        if isinstance(details, dict):
            category = details.get("category")
    return {"stop_reason": _token(reason), "stop_category": _token(category)}


def _token(value: object, *, limit: int = 64) -> str | None:
    """``value`` when it is a provider's short code or id, never free text; else None."""
    if (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and all(c.isalnum() or c in "-_.:" for c in value)
    ):
        return value
    return None


_Path = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _UsageSource:
    """Every raw field a dialect's Inspect converter reads into the written counts.

    ``required`` maps each written count to its provider field; ``optional`` are the
    other count fields that feed the split (cache, thoughts); ``within`` says which of
    them a total must cover; ``iterations`` is Anthropic's per-iteration usage list,
    which Inspect sums instead of the top-level pair when it is present.
    """

    key: str
    required: dict[str, str]
    optional: tuple[_Path, ...] = ()
    within: tuple[tuple[str, tuple[_Path, ...]], ...] = ()
    iterations: bool = False


_CHAT_CACHE: tuple[_Path, ...] = (
    ("prompt_tokens_details", "cached_tokens"),
    ("prompt_tokens_details", "cache_write_tokens"),
)
_RESPONSES_CACHE: tuple[_Path, ...] = (
    ("input_tokens_details", "cached_tokens"),
    ("input_tokens_details", "cache_write_tokens"),
)
_ITERATION_COUNTS = ("input_tokens", "output_tokens")
_ITERATION_OPTIONAL = ("cache_creation_input_tokens", "cache_read_input_tokens")
_MAX_ITERATIONS = 1024

# A count the provider did not report as a non-negative integer (absent, a bool, a
# negative, a float or a string) is never written as a measured count: Inspect's
# converters default an absent count to 0 and do not check types, signs or totals.
_USAGE_SOURCES: dict[RequestDialect, _UsageSource] = {
    RequestDialect.MESSAGES: _UsageSource(
        "usage",
        {"input_tokens": "input_tokens", "output_tokens": "output_tokens"},
        optional=(("cache_creation_input_tokens",), ("cache_read_input_tokens",)),
        iterations=True,
    ),
    RequestDialect.CHAT_COMPLETIONS: _UsageSource(
        "usage",
        {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens"},
        optional=_CHAT_CACHE,
        within=(("prompt_tokens", _CHAT_CACHE),),
    ),
    RequestDialect.RESPONSES: _UsageSource(
        "usage",
        {"input_tokens": "input_tokens", "output_tokens": "output_tokens"},
        optional=_RESPONSES_CACHE,
        within=(("input_tokens", _RESPONSES_CACHE),),
    ),
    RequestDialect.GEMINI: _UsageSource(
        "usageMetadata",
        {"input_tokens": "promptTokenCount", "output_tokens": "candidatesTokenCount"},
        optional=(("cachedContentTokenCount",), ("thoughtsTokenCount",)),
        within=(("promptTokenCount", (("cachedContentTokenCount",),)),),
    ),
}

# The smallest body each converter accepts around a usage object, so an error
# response's usage is normalised by the same Inspect converter as an answered call's.
_USAGE_ONLY_BODIES: dict[str, dict[str, pydantic.JsonValue]] = {
    "generate_anthropic": {
        "id": "usage",
        "type": "message",
        "role": "assistant",
        "model": "usage",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
    },
    "generate_completions": {
        "id": "usage",
        "object": "chat.completion",
        "created": 0,
        "model": "usage",
        "choices": [],
    },
    "generate_responses": {
        "id": "usage",
        "object": "response",
        "created_at": 0,
        "model": "usage",
        "output": [],
        "status": "incomplete",
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    },
    "generate_google": {"candidates": []},
}

# Fields the SDK's usage schema requires but no written count is read from.
_USAGE_SCHEMA_DEFAULTS: dict[str, dict[str, pydantic.JsonValue]] = {
    "generate_completions": {"total_tokens": 0},
    "generate_responses": {
        "total_tokens": 0,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}
_COUNT_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_write_tokens",
    "cache_read_tokens",
)
_MISSING = object()


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _at(raw: dict[str, pydantic.JsonValue], path: _Path) -> object:
    """The value at ``path``; ``_MISSING`` when absent, and ``raw`` itself (never a
    count) when a container on the way is present but not an object."""
    value: object = raw
    for part in path:
        if value is None:
            return _MISSING
        if not isinstance(value, dict):
            return raw
        value = value.get(part, _MISSING)  # pyright: ignore[reportUnknownMemberType]
        if value is _MISSING:
            return _MISSING
    return value


def _usage_source(
    call: RelayCall,
) -> tuple[_UsageSource, dict[str, pydantic.JsonValue]] | None:
    """The dialect's usage source and the response's raw usage object, if it has one."""
    try:
        source = _USAGE_SOURCES[RequestDialect(call.dialect)]
    except (KeyError, ValueError):
        return None
    raw = call.response.get(source.key) if isinstance(call.response, dict) else None
    return (source, raw) if isinstance(raw, dict) else None


def _iterations(raw: dict[str, pydantic.JsonValue]) -> list[pydantic.JsonValue] | None:
    """Anthropic's iteration list as Inspect reads it, checked; None when invalid.

    Inspect decides provenance first: when any entry is a ``fallback_message``, the
    written counts come from the top-level pair and the entries feed none of them (a
    declined attempt may have no output count), so only the list's shape is checked and
    nothing is kept. Otherwise the entries are compaction iterations, which Inspect sums
    instead of the top-level pair, so every entry's counts must be valid.
    """
    iterations = raw.get("iterations")
    if iterations is None:
        return []
    if not isinstance(iterations, list) or len(iterations) > _MAX_ITERATIONS:
        return None
    kinds: list[str | None] = []
    for item in iterations:
        if not isinstance(item, dict):
            return None
        kind = item.get("type")
        if kind is not None and not (isinstance(kind, str) and len(kind) <= 64):
            return None
        kinds.append(kind)
    if "fallback_message" in kinds:
        return []
    kept: list[pydantic.JsonValue] = []
    for item, kind in zip(iterations, kinds, strict=True):
        assert isinstance(item, dict)
        if not all(_is_count(item.get(f)) for f in _ITERATION_COUNTS):
            return None
        optional = {f: item[f] for f in _ITERATION_OPTIONAL if item.get(f) is not None}
        if not all(_is_count(v) for v in optional.values()):
            return None
        kept.append(
            {
                **({} if kind is None else {"type": kind}),
                **{f: item[f] for f in _ITERATION_COUNTS},
                **optional,
            }
        )
    return kept


def _checked_usage(
    source: _UsageSource, raw: dict[str, pydantic.JsonValue]
) -> tuple[dict[str, pydantic.JsonValue], set[str]] | None:
    """The raw usage reduced to the fields the converter reads, each checked, and the
    written counts whose required field is invalid; None when a contributor or a total
    is invalid, so the row's counts stay unread."""
    unread = {k for k, f in source.required.items() if not _is_count(raw.get(f))}
    usage: dict[str, pydantic.JsonValue] = {
        f: value if isinstance(value := raw.get(f), int) and _is_count(value) else 0
        for f in source.required.values()
    }
    for path in source.optional:
        value = _at(raw, path)
        if value is _MISSING or value is None:
            continue
        if not _is_count(value):
            return None
        node = usage
        for part in path[:-1]:
            child = node.setdefault(part, {})
            assert isinstance(child, dict)
            node = child
        node[path[-1]] = value  # pyright: ignore[reportArgumentType]
    for total, parts in source.within:
        values = [_at(raw, p) for p in parts]
        covered = sum(v for v in values if isinstance(v, int))
        if _is_count(raw.get(total)) and covered > usage[total]:  # pyright: ignore[reportOperatorIssue]
            return None
    if source.iterations:
        iterations = _iterations(raw)
        if iterations is None:
            return None
        if iterations:
            usage["iterations"] = iterations
    return usage, unread


async def _error_usage(call: RelayCall) -> inspect_ai.model.ModelUsage | None:
    """The usage the response of a call whose event errored reports, normalised as an
    answered call's: an unanswered call's error body, or the answer of a call whose
    request or response does not convert.

    Full recording keeps that body, and its reader counts the usage the body reports;
    usage mode must not drop those tokens. Only the checked fields reach the converter:
    no other provider data, however large, is passed to it.
    """
    found = _usage_source(call)
    body = _USAGE_ONLY_BODIES.get(call.method)
    if found is None or body is None:
        return None
    source, raw = found
    checked = _checked_usage(source, raw)
    if checked is None:
        return None
    usage = checked[0]
    for name, default in _USAGE_SCHEMA_DEFAULTS.get(call.method, {}).items():
        given = usage.get(name)
        if isinstance(default, dict):
            usage[name] = {**default, **(given if isinstance(given, dict) else {})}
        else:
            usage.setdefault(name, default)
    return await model_events.response_usage(call, {**body, source.key: usage})


def _reported_counts(
    call: RelayCall, usage: inspect_ai.model.ModelUsage | None
) -> dict[str, int | None]:
    """The four written counts: the converted split, with every count the provider did
    not validly report, and every split built on an invalid source, written as null."""
    unread: dict[str, int | None] = dict.fromkeys(_COUNT_KEYS)
    if usage is None:
        return unread
    counts: dict[str, int | None] = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_write_tokens": usage.input_tokens_cache_write,
        "cache_read_tokens": usage.input_tokens_cache_read,
    }
    found = _usage_source(call)
    if found is None:
        if call.dialect == RequestDialect.GEMINI:
            counts["input_tokens"] = counts["output_tokens"] = None
    else:
        checked = _checked_usage(*found)
        if checked is None:
            return unread
        for key in checked[1]:
            counts[key] = None
    if not all(value is None or _is_count(value) for value in counts.values()):
        return unread
    return counts


# Quoted caller and declaration strings in model-refusal messages.
_QUOTED = r"""(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""

# Closed message forms from ``relay._Call`` and the model-declaration checks in
# routing and relay. Each is matched whole after the "<method>: " prefix.
# An unrecognized host-policy reason maps to request_rejected.
_OWN_REFUSALS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"caller is not authenticated"), "unauthenticated"),
    (re.compile(r"per-phase call cap of \d+ reached"), "call_cap"),
    (re.compile(r"per-phase recorded-byte cap of \d+ reached"), "recorded_bytes_cap"),
    (
        re.compile(r"request of \d+ bytes exceeds the per-phase request cap of \d+"),
        "request_too_large",
    ),
    (
        re.compile(
            rf"model (?:None|{_QUOTED}) is not one the launch declared for this phase "
            rf"\(\[(?:{_QUOTED}(?:, {_QUOTED})*)?\]\)"
        ),
        "model_not_declared",
    ),
    (
        re.compile(
            rf"model {_QUOTED} is not one the launch declared for the [a-z]+ endpoint"
        ),
        "model_not_declared",
    ),
)


def _refusal_code(refused: str | None) -> str | None:
    if refused is None:
        return None
    reason = refused.partition(": ")[2]
    for pattern, code in _OWN_REFUSALS:
        if pattern.fullmatch(reason):
            return code
    return "request_rejected"


def _assistant_key(message: inspect_ai.model.ChatMessageAssistant) -> str:
    turn = message.model_dump(
        mode="json",
        exclude={
            "id": True,
            "source": True,
            "model": True,
            "metadata": True,
            "internal": True,
            "content": {"__all__": {"internal"}},
        },
        exclude_none=True,
    )
    if not message.tool_calls:
        turn.pop("tool_calls", None)
    return json.dumps(turn, sort_keys=True)


def _conversation_as_recorded(
    messages: Sequence[inspect_ai.model.ChatMessage],
    preceding_events: Sequence[inspect_ai.event.ModelEvent],
) -> list[inspect_ai.model.ChatMessage] | str:
    """Replace each re-sent assistant turn with its recorded prior reply."""
    recorded: dict[str, inspect_ai.model.ChatMessageAssistant] = {}
    for event in preceding_events:
        if event.output.choices:
            recorded.setdefault(
                _assistant_key(event.output.message), event.output.message
            )
    conversation: list[inspect_ai.model.ChatMessage] = []
    for position, message in enumerate(messages[:-1]):
        if not isinstance(message, inspect_ai.model.ChatMessageAssistant):
            conversation.append(message)
            continue
        reply = recorded.get(_assistant_key(message))
        if reply is None:
            return (
                "the selected conversation carries an assistant turn at position "
                + f"{position} that no response the relay recorded earlier produced: "
                + "the transcript was not produced by the graded model"
            )
        conversation.append(reply)
    conversation.extend(messages[-1:])
    return conversation


async def _wait_for_proxy(
    sandbox: inspect_ai.util.SandboxEnvironment, *, port: int
) -> None:
    deadline = time.monotonic() + _PROXY_READY_TIMEOUT_SEC
    failure = "the proxy did not answer"
    probe = (
        "from http.client import HTTPConnection; "
        + f"connection = HTTPConnection('localhost', {port}, timeout=1); "
        + "connection.request('GET', '/'); print(connection.getresponse().status)"
    )
    while time.monotonic() < deadline:
        result = await sandbox.exec(["python3", "-c", probe], user="root")
        if result.success and result.stdout.strip() not in {"", "000"}:
            return
        failure = result.stderr.strip() or result.stdout.strip() or failure
        await anyio.sleep(_PROXY_READY_INTERVAL_SEC)
    raise RuntimeError(
        "the relay proxy did not answer inside the sandbox within "
        + f"{_PROXY_READY_TIMEOUT_SEC:.0f}s: {failure}"
    )


def _now_json() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()
