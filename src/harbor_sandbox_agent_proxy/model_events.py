"""The ``ModelEvent`` a Harbor trial's log records for each call the relay forwarded.

``model_event_from_call`` converts one ``relay.RelayCall`` with Inspect's own public
converters (``inspect_ai.model``'s ``messages_from_*`` and ``model_output_from_*``) and
keeps the provider bodies verbatim as the event's ``ModelCall``. Each event also carries
the relay's own facts about the call in ``ModelEvent.metadata["sandbox_agent_proxy"]``
(``relay_facts``): its phase, HTTP status, latency, the ``anthropic-beta`` and
``anthropic-version`` headers it was forwarded with (never an auth header: the relay
records none) and what confinement stripped. A call the gateway refused or never
answered, or whose bodies the converters cannot read, is an errored event (empty
``choices``, ``error`` set, ``call.error`` true) rather than a gap, so a failed judge call
is visible with its status and betas. When the caller got the gateway's answer
(``answered_body``) but its request or response does not convert, the same metadata also
names the type of the converter's error (``conversion_error_type``). Only a refused caller
(a wrong key) yields no event. The event has the call's ``uuid`` and names the retries
the call made (``RelayCall.attempts`` less one).

A call the relay forwards is first a pending event (``pending_model_event``): the same
``uuid`` and request side, no output yet. Its completed event replaces it; one the
gateway never answered before the trial ended is completed as an error
(``unanswered_model_event``).

``ToolCallTracker`` holds each tool call an answered agent call proposed as a pending
``ToolEvent``, the event Inspect records a tool call with, until a later request carries
its result. ``response_usage`` reads a response's usage with the same converter an event
uses.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeGuard, TypeIs
from uuid import uuid4

import inspect_ai.event
import inspect_ai.model
import inspect_ai.tool
import pydantic

from ._inspect_compat import BridgePolicyError

if TYPE_CHECKING:
    import datetime
    from collections.abc import Collection, Mapping, Sequence

    from anthropic.types import MessageParam
    from google.genai.types import ContentDict
    from openai.types.chat import ChatCompletionMessageParam
    from openai.types.responses import ResponseInputItemParam

    from .relay import RelayCall, RelayCallStarted

# The headers a call's relay facts name: what the gateway's acceptance of an Anthropic
# request depends on.
_FORWARDED_FACT_HEADERS = ("anthropic-beta", "anthropic-version")

RELAY_METADATA_KEY: Final = "sandbox_agent_proxy"

# The relay metadata key that names the type of the error a body of an answered call
# raised in conversion.
_CONVERSION_ERROR_TYPE_KEY: Final = "conversion_error_type"

# The error of a call's event when the trial ended before the gateway answered it.
UNANSWERED_ERROR: Final = "the trial ended before the gateway answered"

# The error of a proposed tool call's event when no request answered it before the
# trial ended.
UNANSWERED_TOOL_CALL: Final = "the trial ended before the agent answered the tool call"


class ModelCallConversionError(ValueError):
    """A relayed body is not the provider shape its method names."""


# What a converter raises on a body it cannot read: pydantic's ValidationError is a
# ValueError.
_CONVERSION_ERRORS = (ValueError, TypeError, KeyError)
_REQUEST_CONVERSION_ERRORS = (*_CONVERSION_ERRORS, RuntimeError, BridgePolicyError)

# How much of a conversion error's text an errored event keeps: its start names what did
# not convert. Inspect's message for a content part or block it does not convert holds
# all of it (inspect_ai/model/_openai_responses.py,
# `content_from_response_input_content_param`;
# inspect_ai/agent/_bridge/anthropic_api_impl.py, `messages_from_anthropic_input`), and an
# errored event holds its error twice (`ModelEvent.error` and `ModelOutput.error`).
_CONVERSION_ERROR_CHARS = 500


@dataclasses.dataclass(frozen=True)
class _Request:
    """One relayed request as a model event's input side."""

    messages: list[inspect_ai.model.ChatMessage]
    tools: list[inspect_ai.tool.ToolInfo]
    tool_choice: inspect_ai.tool.ToolChoice
    config: inspect_ai.model.GenerateConfig


_NO_REQUEST = _Request(
    messages=[], tools=[], tool_choice="none", config=inspect_ai.model.GenerateConfig()
)


class _RelayedRequest(Protocol):
    """What a model event's request side is read from: a recorded or a started call."""

    @property
    def method(self) -> str: ...

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str | None: ...

    @property
    def request(self) -> pydantic.JsonValue: ...


def relay_facts(call: RelayCall) -> dict[str, pydantic.JsonValue]:
    """What the relay knows about ``call`` beyond its bodies.

    ``call.headers`` already holds no auth header (the relay strips them before it records
    a call), so ``forwarded_headers`` cannot carry a token.
    """
    forwarded: dict[str, pydantic.JsonValue] = {
        name: value
        for name, value in call.headers.items()
        if name in _FORWARDED_FACT_HEADERS
    }
    stripped: list[pydantic.JsonValue] = [*call.stripped]
    return {
        "phase": call.phase,
        "status": call.status,
        "latency_ms": call.latency_ms,
        "forwarded_headers": forwarded,
        "stripped": stripped,
    }


async def model_event_from_call(call: RelayCall) -> inspect_ai.event.ModelEvent | None:
    """The ``ModelEvent`` for ``call``, or ``None`` for a refused caller.

    An answered call (a 2xx object body) is converted with Inspect's converters. A call
    that failed (no status, a non-2xx status), or whose request or response the converters
    cannot read, is the same event with empty ``choices``, ``error`` naming why,
    ``call.error`` true and no working time; its input is the converted request when that
    much converts, else empty.
    """
    if not call.authenticated:
        return None
    latency = call.latency_ms / 1000.0
    failure = _call_error(call)
    conversion_error: Exception | None = None
    # Inspect's request converters raise RuntimeError for an item they do not convert
    # (inspect_ai/agent/_bridge/responses_impl.py, `messages_from_responses_input`;
    # inspect_ai/agent/_bridge/anthropic_api_impl.py, `messages_from_anthropic_input`).
    # Inspect 0.3.295's Responses converter raises BridgePolicyError for an
    # `item_reference` item (responses_impl.py, `_resolve_item_reference`): its public
    # converter has no bridge output to resolve the reference against. PrerequisiteError
    # (a missing or too-old SDK) subclasses Exception, not RuntimeError or
    # BridgePolicyError (inspect_ai/_util/error.py), so it still propagates.
    try:
        request = await _convert_request(call)
    except _REQUEST_CONVERSION_ERRORS as error:
        request = _NO_REQUEST
        if failure is None:
            failure = _conversion_failure(call, "request", error)
            conversion_error = error
    output: inspect_ai.model.ModelOutput | None = None
    answer = answered_body(call)
    if failure is None and answer is not None:
        try:
            output = await _convert_response(call, answer)
        except _CONVERSION_ERRORS as error:
            failure = _conversion_failure(call, "response", error)
            conversion_error = error
    if output is None:
        output = inspect_ai.model.ModelOutput(
            model=call.model or "", choices=[], error=failure
        )
    model_call = inspect_ai.model.ModelCall.create(
        _body_object(call.request), _body_object(call.response), time=latency
    )
    if failure is not None:
        model_call.error = True
    facts = relay_facts(call)
    if conversion_error is not None:
        facts[_CONVERSION_ERROR_TYPE_KEY] = type(conversion_error).__name__
    return inspect_ai.event.ModelEvent(
        uuid=call.uuid,
        model=_event_model(call),
        input=request.messages,
        tools=request.tools,
        tool_choice=request.tool_choice,
        config=request.config,
        output=output,
        retries=call.attempts - 1,
        error=failure,
        call=model_call,
        metadata={RELAY_METADATA_KEY: facts},
        timestamp=call.ts_request,
        completed=call.ts_response,
        working_time=latency if failure is None else None,
    )


async def pending_model_event(
    started: RelayCallStarted,
) -> inspect_ai.event.ModelEvent | None:
    """The pending ``ModelEvent`` of a call the relay is about to forward, or ``None``
    when its request does not convert; that call's completed event, the errored event
    ``model_event_from_call`` makes of it, then stands alone.

    It holds the call's ``uuid``, time and request side (input, tools, tool choice and
    config), empty ``choices`` and no ``call``; its relay metadata names only the phase.
    The call's completed event has the same ``uuid`` and replaces it. An error a
    converter raises for a body it cannot read means no event; any other, an SDK's
    ``PrerequisiteError`` among them, propagates, as it does from
    ``model_event_from_call``.
    """
    try:
        request = await _convert_request(started)
    except _REQUEST_CONVERSION_ERRORS:
        return None
    return inspect_ai.event.ModelEvent(
        uuid=started.uuid,
        model=_event_model(started),
        input=request.messages,
        tools=request.tools,
        tool_choice=request.tool_choice,
        config=request.config,
        output=inspect_ai.model.ModelOutput(model=started.model or "", choices=[]),
        metadata={RELAY_METADATA_KEY: {"phase": started.phase}},
        timestamp=started.ts_request,
        pending=True,
    )


async def unanswered_model_event(
    started: RelayCallStarted,
    *,
    at: datetime.datetime,
    error: str = UNANSWERED_ERROR,
) -> inspect_ai.event.ModelEvent:
    """The completed ``ModelEvent`` of a started call the gateway had not answered by
    ``at``: the pending event's request side (empty when its request does not convert),
    empty ``choices``, ``error`` (why it has no answer; by default, that the trial
    ended), and a ``call`` that holds the forwarded body, no response and ``error``
    true."""
    try:
        request = await _convert_request(started)
    except _REQUEST_CONVERSION_ERRORS:
        request = _NO_REQUEST
    model_call = inspect_ai.model.ModelCall.create(_body_object(started.request), None)
    model_call.error = True
    return inspect_ai.event.ModelEvent(
        uuid=started.uuid,
        model=_event_model(started),
        input=request.messages,
        tools=request.tools,
        tool_choice=request.tool_choice,
        config=request.config,
        output=inspect_ai.model.ModelOutput(
            model=started.model or "", choices=[], error=error
        ),
        error=error,
        call=model_call,
        metadata={RELAY_METADATA_KEY: {"phase": started.phase}},
        timestamp=started.ts_request,
        completed=at,
    )


def answered_body(call: RelayCall) -> dict[str, pydantic.JsonValue] | None:
    """The gateway's answer the caller got: the call's 2xx object body, else None.

    The forwarder's own rule (``relay._Call.forward``): it returns a 2xx object body to
    the caller as the response, and answers a 2xx body that is not an object with a 502
    provider error, any other status with a provider error, and a call it refused before
    the gateway (no status) with a provider error too.
    """
    if (
        call.status is not None
        and 200 <= call.status < 300
        and isinstance(call.response, dict)
    ):
        return call.response
    return None


def conversion_error_type(event: inspect_ai.event.ModelEvent) -> str | None:
    """The type name of the error a body of ``event``'s answered call raised in
    conversion, as ``model_event_from_call`` records it, else None."""
    facts = (event.metadata or {}).get(RELAY_METADATA_KEY)
    if not isinstance(facts, dict):
        return None
    found = facts.get(_CONVERSION_ERROR_TYPE_KEY)
    return found if isinstance(found, str) else None


async def response_usage(
    call: RelayCall, answer: dict[str, pydantic.JsonValue]
) -> inspect_ai.model.ModelUsage | None:
    """The usage Inspect's converter reads from ``answer`` as ``call``'s response, or
    None when ``answer`` does not convert. Only the errors a converter raises for a body
    it cannot read (``_CONVERSION_ERRORS``) mean no usage; any other, an SDK's
    ``PrerequisiteError`` among them, propagates."""
    try:
        output = await _convert_response(call, answer)
    except _CONVERSION_ERRORS:
        return None
    return output.usage


class ToolCallTracker:
    """The tool calls answered agent calls proposed, each a pending ``ToolEvent`` until a
    later request carries its result.

    The agent runs the calls a model call proposes before its next request, which
    carries each one's result as a tool message naming the call's id. ``propose`` makes
    a pending event for each tool call an answered call's output proposes, sitting where
    that call ended. ``resolve`` completes, under the same uuid, each one a request
    answers, with the tool message's result and error and the time the agent took.
    ``claim`` hands over the pending event of the proposal a served bridged tool runs, so
    the served call completes it. ``close`` errors each call still pending.
    """

    def __init__(self) -> None:
        self._pending: dict[str, inspect_ai.event.ToolEvent] = {}

    def propose(
        self, event: inspect_ai.event.ModelEvent
    ) -> list[inspect_ai.event.ToolEvent]:
        """A pending ``ToolEvent`` for each tool call ``event``'s output proposes."""
        if not event.output.choices:
            return []
        when = event.completed or event.timestamp
        working_start = event.working_start + (event.working_time or 0.0)
        proposed: list[inspect_ai.event.ToolEvent] = []
        for tool_call in event.output.message.tool_calls or []:
            if tool_call.id in self._pending:
                continue
            pending = inspect_ai.event.ToolEvent(
                uuid=str(uuid4()),
                id=tool_call.id,
                function=tool_call.function,
                arguments=tool_call.arguments,
                view=tool_call.view,
                pending=True,
                timestamp=when,
                working_start=working_start,
                span_id=event.span_id,
                metadata={"source": RELAY_METADATA_KEY},
            )
            self._pending[tool_call.id] = pending
            proposed.append(pending)
        return proposed

    def resolve(
        self,
        next_input: Sequence[inspect_ai.model.ChatMessage],
        *,
        at: datetime.datetime,
    ) -> list[inspect_ai.event.ToolEvent]:
        """The completed event of each pending call ``next_input``, a request sent at
        ``at``, answers, in the order the calls were proposed."""
        answers = {
            message.tool_call_id: message
            for message in next_input
            if isinstance(message, inspect_ai.model.ChatMessageTool)
            and message.tool_call_id
        }
        answered = [call_id for call_id in self._pending if call_id in answers]
        completed: list[inspect_ai.event.ToolEvent] = []
        for call_id in answered:
            pending = self._pending.pop(call_id)
            message = answers[call_id]
            completed.append(
                pending.model_copy(
                    update={
                        "pending": None,
                        "result": _tool_result(message),
                        "error": message.error,
                        "completed": at,
                        "working_time": (at - pending.timestamp).total_seconds(),
                        "message_id": message.id,
                    }
                )
            )
        return completed

    def claim(
        self, names: Collection[str], arguments: Mapping[str, pydantic.JsonValue]
    ) -> inspect_ai.event.ToolEvent | None:
        """The earliest pending event of a call named one of ``names`` with exactly
        ``arguments``, which is no longer pending here; None when there is none."""
        for call_id, pending in self._pending.items():
            if pending.function in names and pending.arguments == arguments:
                del self._pending[call_id]
                return pending
        return None

    def unanswered(self) -> list[str]:
        """The id of each call still pending, in the order they were proposed."""
        return list(self._pending)

    def take(self, call_id: str) -> inspect_ai.event.ToolEvent | None:
        """The pending event of ``call_id``, which is no longer pending here; None when
        it is not pending (a request answered it, or a served call claimed it)."""
        return self._pending.pop(call_id, None)

    def restore(self, pending: inspect_ai.event.ToolEvent) -> None:
        """Hold ``pending`` again, as ``take`` found it."""
        self._pending[pending.id] = pending

    def close(
        self, *, at: datetime.datetime, reason: str = UNANSWERED_TOOL_CALL
    ) -> list[inspect_ai.event.ToolEvent]:
        """The errored completion, naming ``reason``, of each call still pending when
        the agent stopped answering at ``at``; none is pending after."""
        taken = [self.take(call_id) for call_id in self.unanswered()]
        return [
            unanswered_tool_event(event, at=at, reason=reason)
            for event in taken
            if event is not None
        ]


def unanswered_tool_event(
    pending: inspect_ai.event.ToolEvent, *, at: datetime.datetime, reason: str
) -> inspect_ai.event.ToolEvent:
    """The errored completion, naming ``reason``, of a tool call no request or served
    call completed by ``at``."""
    return pending.model_copy(
        update={
            "pending": None,
            "error": inspect_ai.tool.ToolCallError("unknown", reason),
            "completed": at,
            "working_time": (at - pending.timestamp).total_seconds(),
        }
    )


def _tool_result(
    message: inspect_ai.model.ChatMessageTool,
) -> inspect_ai.tool.ToolResult:
    """Keep visual tool output that a text-only result would erase."""
    if isinstance(message.content, str) or not any(
        isinstance(part, inspect_ai.model.ContentImage) for part in message.content
    ):
        return message.text
    parts: list[
        inspect_ai.model.ContentText
        | inspect_ai.model.ContentImage
        | inspect_ai.model.ContentAudio
        | inspect_ai.model.ContentVideo
        | inspect_ai.model.ContentDocument
    ] = []
    for part in message.content:
        if isinstance(
            part, inspect_ai.model.ContentText | inspect_ai.model.ContentImage
        ):
            parts.append(part)
    return parts


def _event_model(call: _RelayedRequest) -> str:
    """The model the request named, qualified by its provider as Inspect names models."""
    return call.provider if call.model is None else f"{call.provider}/{call.model}"


def _body_object(body: pydantic.JsonValue) -> dict[str, pydantic.JsonValue]:
    """A body as ``ModelCall`` holds it: an object as is, anything else wrapped."""
    return body if isinstance(body, dict) else {"body": body}


def _call_error(call: RelayCall) -> str | None:
    """Why the call failed, as the relay recorded it, or None when it was answered."""
    if answered_body(call) is not None:
        return None
    body = json.dumps(call.response, separators=(",", ":"))
    if call.status is None:
        return f"{call.method}: the request never reached the gateway: {body}"
    return f"{call.method}: the gateway returned HTTP {call.status}: {body}"


def _conversion_failure(
    call: RelayCall, body: Literal["request", "response"], error: Exception
) -> str:
    text = str(error)[:_CONVERSION_ERROR_CHARS]
    return (
        f"{call.method}: the {body} cannot be converted: {type(error).__name__}: {text}"
    )


async def _convert_response(
    call: RelayCall, answer: dict[str, pydantic.JsonValue]
) -> inspect_ai.model.ModelOutput:
    match call.method:
        case "generate_anthropic":
            return await inspect_ai.model.model_output_from_anthropic(answer)
        case "generate_completions":
            return await inspect_ai.model.model_output_from_openai(answer)
        case "generate_responses":
            return await inspect_ai.model.model_output_from_openai_responses(answer)
        case "generate_google":
            return await inspect_ai.model.model_output_from_google(
                answer, model=call.model
            )
        case method:
            raise ModelCallConversionError(f"relay method {method!r} has no converter")


async def _convert_request(call: _RelayedRequest) -> _Request:
    body = call.request
    if not isinstance(body, dict):
        raise ModelCallConversionError(f"relay request is not an object: {body!r}")
    match call.method:
        case "generate_anthropic":
            return await _anthropic_request(body)
        case "generate_completions":
            return await _completions_request(body, call.model)
        case "generate_responses":
            return await _responses_request(body, call.model)
        case "generate_google":
            return await _google_request(body, call.model)
        case method:
            raise ModelCallConversionError(f"relay method {method!r} has no converter")


async def _anthropic_request(body: Mapping[str, pydantic.JsonValue]) -> _Request:
    raw_messages = body.get("messages")
    if not _is_anthropic_messages(raw_messages):
        raise ModelCallConversionError("Anthropic request holds no message list")
    # One system message per Anthropic system block, as Inspect's agent bridge hoists
    # them: the API reads a block opening with an `x-anthropic-*-header:` line as
    # metadata, so joining blocks would misstate what the model was given.
    system = [
        inspect_ai.model.ChatMessageSystem(content=text)
        for text in _anthropic_system(body.get("system"))
    ]
    messages = await inspect_ai.model.messages_from_anthropic(raw_messages)
    tools: list[inspect_ai.tool.ToolInfo] = []
    for tool in _objects(body.get("tools")):
        name = _required_str(tool, "name")
        if "input_schema" in tool:
            tools.append(
                _tool(name, _str(tool.get("description")), tool.get("input_schema"))
            )
        else:
            tools.append(_tool(name, f"server tool ({_str(tool.get('type'))})", None))
    return _Request(
        messages=[*system, *messages],
        tools=tools,
        tool_choice=_anthropic_tool_choice(body.get("tool_choice"), tools),
        config=inspect_ai.model.GenerateConfig(
            max_tokens=_int(body.get("max_tokens")),
            temperature=_float(body.get("temperature")),
            top_p=_float(body.get("top_p")),
            top_k=_int(body.get("top_k")),
            stop_seqs=_strs(body.get("stop_sequences")),
        ),
    )


async def _completions_request(
    body: Mapping[str, pydantic.JsonValue], model: str | None
) -> _Request:
    raw_messages = body.get("messages")
    if not _is_completion_messages(raw_messages):
        raise ModelCallConversionError("Chat Completions request holds no message list")
    tools = [
        _tool(
            _required_str(function, "name"),
            _str(function.get("description")),
            function.get("parameters"),
        )
        for function in (
            _object(tool.get("function"), "tool function")
            for tool in _objects(body.get("tools"))
        )
    ]
    stop = body.get("stop")
    return _Request(
        messages=await inspect_ai.model.messages_from_openai(raw_messages, model=model),
        tools=tools,
        tool_choice=_openai_tool_choice(body.get("tool_choice"), tools),
        config=inspect_ai.model.GenerateConfig(
            max_tokens=_int(body.get("max_completion_tokens"))
            or _int(body.get("max_tokens")),
            temperature=_float(body.get("temperature")),
            top_p=_float(body.get("top_p")),
            stop_seqs=[stop] if isinstance(stop, str) else _strs(stop),
        ),
    )


async def _responses_request(
    body: Mapping[str, pydantic.JsonValue], model: str | None
) -> _Request:
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        items: list[ResponseInputItemParam] = [{"role": "user", "content": raw_input}]
    elif _is_response_items(raw_input):
        # A `configuration_update` item is a client's settings, not a message: Codex
        # records one that carries the session's reasoning effort (openai/codex
        # rust-v0.173.0, codex-rs/core/src/session/reasoning_effort.rs,
        # `record_reasoning_effort_override`). It is left out of the conversion, as
        # Inspect's converter itself leaves out an `additional_tools` item
        # (inspect_ai/agent/_bridge/responses_impl.py, `messages_from_responses_input`).
        items = [
            item for item in raw_input if item.get("type") != "configuration_update"
        ]
    else:
        raise ModelCallConversionError("Responses request holds no input")
    instructions = body.get("instructions")
    system = (
        [inspect_ai.model.ChatMessageSystem(content=instructions)]
        if isinstance(instructions, str) and instructions
        else []
    )
    tools: list[inspect_ai.tool.ToolInfo] = []
    for tool in _objects(body.get("tools")):
        kind = _str(tool.get("type"))
        if kind == "function":
            tools.append(
                _tool(
                    _required_str(tool, "name"),
                    _str(tool.get("description")),
                    tool.get("parameters"),
                )
            )
        else:
            tools.append(_tool(_str(tool.get("name")) or kind, f"{kind} tool", None))
    return _Request(
        messages=[
            *system,
            *await inspect_ai.model.messages_from_openai_responses(items, model=model),
        ],
        tools=tools,
        tool_choice=_openai_tool_choice(body.get("tool_choice"), tools),
        config=inspect_ai.model.GenerateConfig(
            max_tokens=_int(body.get("max_output_tokens")),
            temperature=_float(body.get("temperature")),
            top_p=_float(body.get("top_p")),
        ),
    )


async def _google_request(
    body: Mapping[str, pydantic.JsonValue], model: str | None
) -> _Request:
    contents = body.get("contents")
    if not _is_google_contents(contents):
        raise ModelCallConversionError("Gemini request holds no contents")
    system = _google_system(body.get("systemInstruction"))
    tools = [
        _tool(
            _required_str(declaration, "name"),
            _str(declaration.get("description")),
            declaration.get("parameters"),
        )
        for tool in _objects(body.get("tools"))
        for declaration in _objects(tool.get("functionDeclarations"))
    ]
    generation = (
        _object(body["generationConfig"], "generationConfig")
        if "generationConfig" in body
        else {}
    )
    return _Request(
        messages=await inspect_ai.model.messages_from_google(
            contents, system_instruction=system, model=model
        ),
        tools=tools,
        tool_choice=_google_tool_choice(body.get("toolConfig"), tools),
        config=inspect_ai.model.GenerateConfig(
            max_tokens=_int(generation.get("maxOutputTokens")),
            temperature=_float(generation.get("temperature")),
            top_p=_float(generation.get("topP")),
            top_k=_int(generation.get("topK")),
            stop_seqs=_strs(generation.get("stopSequences")),
        ),
    )


def _anthropic_system(value: pydantic.JsonValue) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    texts: list[str] = []
    for block in _objects(value):
        text = block.get("text")
        if block.get("type") == "text" and isinstance(text, str) and text:
            texts.append(text)
    return texts


def _google_system(value: pydantic.JsonValue) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    parts = _objects(_object(value, "systemInstruction").get("parts"))
    return "\n".join(_str(part.get("text")) for part in parts) or None


def _anthropic_tool_choice(
    value: pydantic.JsonValue, tools: Sequence[inspect_ai.tool.ToolInfo]
) -> inspect_ai.tool.ToolChoice:
    if value is None:
        return _default_tool_choice(tools)
    choice = _object(value, "tool_choice")
    match choice.get("type"):
        case "auto":
            return "auto"
        case "any":
            return "any"
        case "none":
            return "none"
        case "tool":
            return inspect_ai.tool.ToolFunction(name=_required_str(choice, "name"))
        case other:
            raise ModelCallConversionError(
                f"unknown Anthropic tool_choice type {other!r}"
            )


def _openai_tool_choice(
    value: pydantic.JsonValue, tools: Sequence[inspect_ai.tool.ToolInfo]
) -> inspect_ai.tool.ToolChoice:
    match value:
        case None:
            return _default_tool_choice(tools)
        case "auto" | "none":
            return value
        case "required":
            return "any"
        case {"type": "function", "function": {"name": str() as name}}:
            return inspect_ai.tool.ToolFunction(name=name)
        case {"type": "function", "name": str() as name}:
            return inspect_ai.tool.ToolFunction(name=name)
        case _:
            raise ModelCallConversionError(f"unknown OpenAI tool_choice {value!r}")


def _google_tool_choice(
    value: pydantic.JsonValue, tools: Sequence[inspect_ai.tool.ToolInfo]
) -> inspect_ai.tool.ToolChoice:
    if value is None:
        return _default_tool_choice(tools)
    config = _object(value, "toolConfig").get("functionCallingConfig")
    mode = _object(config, "functionCallingConfig").get("mode") if config else None
    match mode:
        case None | "AUTO" | "VALIDATED":
            return _default_tool_choice(tools)
        case "ANY":
            return "any"
        case "NONE":
            return "none"
        case other:
            raise ModelCallConversionError(
                f"unknown Gemini function calling mode {other!r}"
            )


def _default_tool_choice(
    tools: Sequence[inspect_ai.tool.ToolInfo],
) -> Literal["auto", "none"]:
    return "auto" if tools else "none"


def _tool(
    name: str, description: str, schema: pydantic.JsonValue
) -> inspect_ai.tool.ToolInfo:
    parameters = (
        inspect_ai.tool.ToolParams()
        if schema is None
        else inspect_ai.tool.ToolParams.model_validate(schema)
    )
    return inspect_ai.tool.ToolInfo(
        name=name, description=description, parameters=parameters
    )


def _objects(value: pydantic.JsonValue) -> list[dict[str, pydantic.JsonValue]]:
    """A JSON array of objects (absent is empty); anything else is refused."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ModelCallConversionError(f"expected a JSON array, got {value!r}")
    return [_object(item, "array item") for item in value]


def _object(value: pydantic.JsonValue, what: str) -> dict[str, pydantic.JsonValue]:
    if not isinstance(value, dict):
        raise ModelCallConversionError(f"{what} is not a JSON object: {value!r}")
    return value


def _required_str(value: Mapping[str, pydantic.JsonValue], key: str) -> str:
    found = value.get(key)
    if not isinstance(found, str) or not found:
        raise ModelCallConversionError(
            f"{key!r} is not a non-empty string in {value!r}"
        )
    return found


def _str(value: pydantic.JsonValue) -> str:
    return value if isinstance(value, str) else ""


def _int(value: pydantic.JsonValue) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float(value: pydantic.JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _strs(value: pydantic.JsonValue) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, str)] or None


# `TypeGuard`, not `TypeIs`: a JSON value is narrowed to the SDK's request type outright,
# with no intersection of the JSON union's other members. The converters validate each
# item themselves and raise on one they cannot read.
def _is_anthropic_messages(value: object) -> TypeGuard[list[MessageParam]]:
    return _is_list_of_objects(value)


def _is_completion_messages(
    value: object,
) -> TypeGuard[list[ChatCompletionMessageParam]]:
    return _is_list_of_objects(value)


def _is_response_items(value: object) -> TypeGuard[list[ResponseInputItemParam]]:
    return _is_list_of_objects(value)


def _is_google_contents(value: object) -> TypeGuard[list[ContentDict]]:
    return _is_list_of_objects(value)


def _is_object_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _is_list_of_objects(value: object) -> bool:
    """The shape the provider SDKs' request TypedDicts share at the top level."""
    return _is_object_list(value) and all(isinstance(item, dict) for item in value)
