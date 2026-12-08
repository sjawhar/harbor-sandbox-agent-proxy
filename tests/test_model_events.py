"""The ``ModelEvent`` each relayed call becomes (``model_events``).

Offline, no model call, no Harbor import. ``fixtures/claude_code_relay_calls.jsonl`` is a
real Claude Code agent phase as the relay recorded it: seven Anthropic Messages calls, each
answering the tool results of the one before, the last ending the turn. Converting it is
what a trial's log does with every call.
"""

from __future__ import annotations

import datetime
import json
import pathlib

import httpx
import inspect_ai.event
import inspect_ai.model
import inspect_ai.tool
import pydantic
import pytest

# Inspect exports this class from no public module.
from inspect_ai._util.error import PrerequisiteError

from harbor_sandbox_agent_proxy import model_events, relay
from harbor_sandbox_agent_proxy.routing import (
    ModelCall,
    Route,
    auth_headers,
    match_declared,
)

type _Json = dict[str, pydantic.JsonValue]

_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "claude_code_relay_calls.jsonl"
_T0 = datetime.datetime(2026, 10, 5, 21, 0, 1, 120415, tzinfo=datetime.UTC)
_T1 = datetime.datetime(2026, 10, 5, 21, 0, 2, 2931, tzinfo=datetime.UTC)


def _fixture_calls() -> list[relay.RelayCall]:
    return [
        relay.RelayCall.model_validate({**json.loads(line), "dialect": "messages"})
        for line in _FIXTURE.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _call(**fields: object) -> relay.RelayCall:
    base: _Json = {
        "phase": "agent",
        "ts_request": _T0.isoformat(),
        "ts_response": _T1.isoformat(),
        "method": "generate_anthropic",
        "dialect": "messages",
        "provider": "anthropic",
        "model": "claude-x",
        "status": 200,
        "latency_ms": 882.516,
        "request": {
            "model": "claude-x",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
        "response": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-x-20260101",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1},
        },
        "headers": {"anthropic-version": "2023-06-01"},
    }
    return relay.RelayCall.model_validate({**base, **fields})


async def _event(call: relay.RelayCall) -> inspect_ai.event.ModelEvent:
    event = await model_events.model_event_from_call(call)
    assert event is not None
    return event


async def test_the_fixture_calls_convert_to_the_events_the_log_derivation_produced() -> (
    None
):
    calls = _fixture_calls()

    events = [await _event(call) for call in calls]

    assert len(events) == len(calls) == 7
    for event, call in zip(events, calls, strict=True):
        assert isinstance(call.request, dict) and isinstance(call.response, dict)
        assert event.model == f"anthropic/{call.model}"
        assert event.timestamp == call.ts_request
        assert event.completed == call.ts_response
        assert event.error is None
        assert event.call is not None
        assert event.call.request == call.request
        assert event.call.response == call.response
        assert event.call.error is None
        assert event.call.time == pytest.approx(call.latency_ms / 1000)
        assert event.working_time == pytest.approx(call.latency_ms / 1000)
        assert event.output.model == call.response["model"]
        content = call.response["content"]
        assert isinstance(content, list)
        tool_use_ids = [
            block["id"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "tool_use"
        ]
        assert [
            tool_call.id for tool_call in event.output.message.tool_calls or []
        ] == tool_use_ids
        assert event.metadata == {
            model_events.RELAY_METADATA_KEY: model_events.relay_facts(call)
        }
    first, *_, last = events
    assert [message.role for message in first.input] == ["user"]
    assert "shipment report" in first.input[0].text
    assert last.output.stop_reason == "stop"
    assert last.output.message.tool_calls is None


async def test_relay_facts_carry_the_phase_status_headers_and_stripped_items() -> None:
    [call, *_] = _fixture_calls()

    facts = model_events.relay_facts(call)

    assert facts == {
        "phase": "agent",
        "status": 200,
        "latency_ms": call.latency_ms,
        "forwarded_headers": {
            "anthropic-beta": call.headers["anthropic-beta"],
            "anthropic-version": "2023-06-01",
        },
        "stripped": ["tool:ListAgents"],
    }


async def test_each_tool_call_a_call_proposed_is_pending_until_a_later_request_answers_it() -> (
    None
):
    """Through a real Claude Code agent phase: each tool call a response proposes is a
    pending ``ToolEvent`` from the end of that call, completed under the same uuid by the
    next request that carries its result, and never completed twice."""
    calls = _fixture_calls()
    events = [await _event(call) for call in calls]
    tracker = model_events.ToolCallTracker()

    for previous, following in zip(events, events[1:], strict=False):
        pending = tracker.propose(previous)
        done = tracker.resolve(following.input, at=following.timestamp)

        proposed = previous.output.message.tool_calls or []
        assert proposed
        assert [tool.id for tool in pending] == [call.id for call in proposed]
        assert [tool.function for tool in pending] == [
            call.function for call in proposed
        ]
        assert [tool.arguments for tool in pending] == [
            call.arguments for call in proposed
        ]
        assert all(tool.pending is True for tool in pending)
        assert all(tool.timestamp == previous.completed for tool in pending)
        assert [tool.uuid for tool in done] == [tool.uuid for tool in pending]
        answers = {
            message.tool_call_id: message.text
            for message in following.input
            if isinstance(message, inspect_ai.model.ChatMessageTool)
        }
        assert [tool.result for tool in done] == [answers[tool.id] for tool in done]
        assert all(tool.pending is None for tool in done)
        assert all(tool.completed == following.timestamp for tool in done)
        assert previous.completed is not None
        assert all(
            tool.working_time
            == (following.timestamp - previous.completed).total_seconds()
            for tool in done
        )
        # A request that re-sends the same results completes nothing again.
        assert tracker.resolve(following.input, at=following.timestamp) == []
    # The turn that ends the agent's run proposed nothing, so nothing is left.
    assert tracker.propose(events[-1]) == []
    assert tracker.close(at=_T1) == []


async def test_a_proposed_tool_call_no_request_answers_is_errored_when_the_trial_ends() -> (
    None
):
    calls = _fixture_calls()
    first = await _event(calls[0])
    tracker = model_events.ToolCallTracker()

    pending = tracker.propose(first)
    assert len(pending) == 2
    # The call's own request holds no result for its own proposals.
    assert tracker.resolve(first.input, at=_T1) == []
    errored = tracker.close(at=_T1)

    assert [tool.uuid for tool in errored] == [tool.uuid for tool in pending]
    for tool in errored:
        assert tool.pending is None and tool.completed == _T1
        assert tool.error is not None and tool.error.type == "unknown"
        assert tool.error.message == (
            "the trial ended before the agent answered the tool call"
        )
    assert tracker.close(at=_T1) == []


def _proposing(*tool_calls: inspect_ai.tool.ToolCall) -> inspect_ai.event.ModelEvent:
    return inspect_ai.event.ModelEvent(
        model="anthropic/claude-x",
        input=[],
        tools=[],
        tool_choice="auto",
        config=inspect_ai.model.GenerateConfig(),
        output=inspect_ai.model.ModelOutput(
            model="claude-x",
            choices=[
                inspect_ai.model.ChatCompletionChoice(
                    message=inspect_ai.model.ChatMessageAssistant(
                        content="", tool_calls=list(tool_calls)
                    ),
                    stop_reason="tool_calls",
                )
            ],
        ),
        timestamp=_T0,
        completed=_T1,
    )


def test_a_served_tool_claims_the_pending_proposal_it_answers() -> None:
    """A served bridged tool takes the pending event of the proposal it runs: one named
    as the tool is known, with the same arguments, the earliest first; a claimed
    proposal is no longer pending, so no request completes it again."""
    tracker = model_events.ToolCallTracker()
    other, first, second = tracker.propose(
        _proposing(
            inspect_ai.tool.ToolCall(id="c0", function="bash", arguments={"x": 1}),
            inspect_ai.tool.ToolCall(
                id="c1", function="mcp__task-tools__ping", arguments={"text": "a"}
            ),
            inspect_ai.tool.ToolCall(
                id="c2", function="mcp__task-tools__ping", arguments={"text": "a"}
            ),
        )
    )
    names = {"ping", "mcp__task-tools__ping", "mcp__task_tools__ping"}

    assert tracker.claim(names, {"text": "b"}) is None
    claimed = tracker.claim(names, {"text": "a"})
    assert claimed is not None and claimed.uuid == first.uuid and claimed.id == "c1"
    answered = tracker.resolve(
        [
            inspect_ai.model.ChatMessageTool(content="pong", tool_call_id="c1"),
            inspect_ai.model.ChatMessageTool(content="pong", tool_call_id="c2"),
        ],
        at=_T1,
    )
    assert [tool.uuid for tool in answered] == [second.uuid]
    assert [tool.uuid for tool in tracker.close(at=_T1)] == [other.uuid]


async def test_a_400_call_is_an_errored_event_with_its_relay_facts() -> None:
    error_body: _Json = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad beta"},
    }
    call = _call(
        status=400,
        response=error_body,
        headers={
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "effort-2025-11-24",
        },
        phase="verifier",
    )

    event = await _event(call)

    assert event.error is not None and "the gateway returned HTTP 400" in event.error
    assert event.output.choices == []
    assert event.output.error == event.error
    assert event.output.model == "claude-x"
    assert event.call is not None and event.call.error is True
    assert event.call.response == error_body
    assert event.working_time is None
    assert event.metadata is not None
    facts = event.metadata[model_events.RELAY_METADATA_KEY]
    assert facts["status"] == 400
    assert facts["phase"] == "verifier"
    assert facts["forwarded_headers"] == {
        "anthropic-version": "2023-06-01",
        "anthropic-beta": "effort-2025-11-24",
    }
    # The request still converts, so the failed call shows what was asked.
    assert [message.text for message in event.input] == ["hi"]
    assert model_events.conversion_error_type(event) is None


async def test_a_call_that_never_reached_the_gateway_is_an_errored_event() -> None:
    refusal: _Json = {
        "status": None,
        "message": "generate_anthropic: model 'other' is not one the launch declared",
    }
    call = _call(
        status=None,
        request={
            "__refused__": "request rejected before forwarding",
            "keys": ["messages", "model"],
        },
        response=refusal,
        headers={},
    )

    event = await _event(call)

    assert (
        event.error is not None
        and "the request never reached the gateway" in event.error
    )
    assert event.input == []
    assert event.output.choices == []
    assert event.call is not None and event.call.error is True
    assert event.call.request == call.request
    assert event.call.response == refusal


async def test_an_answered_call_whose_request_cannot_be_converted_is_an_errored_event() -> (
    None
):
    call = _call(request={"model": "claude-x", "messages": "not a list"})

    event = await _event(call)

    assert event.error is not None and "the request cannot be converted" in event.error
    assert event.output.choices == []
    assert event.call is not None and event.call.error is True
    assert model_events.conversion_error_type(event) == "ModelCallConversionError"


async def test_an_answered_call_whose_response_cannot_be_converted_is_an_errored_event() -> (
    None
):
    """Inspect reads a Messages response with pydantic, which refuses one with no ``id``
    or ``model``: the agent got that body, and the event names the error's type."""
    unreadable: _Json = {"role": "assistant", "content": []}

    event = await _event(_call(response=unreadable))

    assert event.error is not None
    assert "the response cannot be converted: ValidationError" in event.error
    assert model_events.conversion_error_type(event) == "ValidationError"
    assert [message.text for message in event.input] == ["hi"]
    assert event.output.choices == []
    assert event.call is not None and event.call.response == unreadable


async def test_a_2xx_call_that_is_not_an_object_is_an_errored_event() -> None:
    event = await _event(_call(response=["not", "an", "object"]))

    assert event.error is not None and "HTTP 200" in event.error
    assert event.call is not None and event.call.response == {
        "body": ["not", "an", "object"]
    }


async def test_an_unauthenticated_call_has_no_event() -> None:
    call = _call(
        authenticated=False,
        status=None,
        request={"__refused__": "unauthenticated caller"},
        response={
            "status": None,
            "message": "generate_anthropic: caller is not authenticated",
        },
        headers={},
    )

    assert await model_events.model_event_from_call(call) is None


def _started(**fields: object) -> relay.RelayCallStarted:
    """The started call ``_call()`` completes: its request, before any answer."""
    call = _call()
    base: _Json = {
        "uuid": "call-uuid-1",
        "phase": call.phase,
        "ts_request": _T0.isoformat(),
        "method": call.method,
        "provider": call.provider,
        "dialect": "messages",
        "model": call.model,
        "request": call.request,
        "headers": {"anthropic-version": "2023-06-01"},
    }
    return relay.RelayCallStarted.model_validate({**base, **fields})


def _turns(messages: list[inspect_ai.model.ChatMessage]) -> list[tuple[str, str]]:
    return [(message.role, message.text) for message in messages]


async def test_a_started_call_is_a_pending_event_its_completed_call_replaces() -> None:
    """The pending event holds what the request says, no output, no call and no end
    time; the call's completed event has the same uuid and all of what the pending one
    has."""
    started = _started()

    pending = await model_events.pending_model_event(started)
    completed = await _event(_call(uuid=started.uuid))

    assert pending is not None
    assert pending.pending is True and completed.pending is None
    assert pending.uuid == completed.uuid == "call-uuid-1"
    assert pending.timestamp == completed.timestamp == _T0
    assert pending.completed is None and pending.working_time is None
    assert pending.model == completed.model == "anthropic/claude-x"
    assert _turns(pending.input) == _turns(completed.input) == [("user", "hi")]
    assert (pending.tools, pending.tool_choice, pending.config) == (
        completed.tools,
        completed.tool_choice,
        completed.config,
    )
    assert pending.output.choices == [] and pending.error is None
    assert pending.call is None
    assert pending.metadata == {model_events.RELAY_METADATA_KEY: {"phase": "agent"}}


async def test_a_started_call_whose_request_does_not_convert_has_no_pending_event() -> (
    None
):
    """Its completed event is the errored event a request that does not convert gets."""
    started = _started(request={"model": "claude-x", "messages": "not a list"})

    assert await model_events.pending_model_event(started) is None


async def test_a_calls_event_takes_the_calls_uuid_and_names_its_retries() -> None:
    once, thrice = _call(), _call(attempts=3)
    refused = _call(
        status=None,
        request={"__refused__": "request rejected before forwarding", "keys": []},
        response={"status": None, "message": "generate_anthropic: refused"},
        refused="generate_anthropic: refused",
    )

    events = [await _event(call) for call in (once, thrice, refused)]

    assert [(event.uuid, event.retries) for event in events] == [
        (once.uuid, 0),
        (thrice.uuid, 2),
        (refused.uuid, 0),
    ]
    assert len({once.uuid, thrice.uuid, refused.uuid}) == 3


async def test_a_started_call_the_gateway_never_answered_completes_as_an_error() -> (
    None
):
    """The completion holds the pending event's request, the relay's own error, the time
    the trial ended, and the forwarded body with no response."""
    started = _started()

    pending = await model_events.pending_model_event(started)
    event = await model_events.unanswered_model_event(started, at=_T1)

    assert pending is not None
    assert event.uuid == started.uuid and event.pending is None
    assert event.error == "the trial ended before the gateway answered"
    assert event.output.choices == [] and event.output.error == event.error
    assert (event.timestamp, event.completed, event.working_time) == (_T0, _T1, None)
    assert _turns(event.input) == _turns(pending.input)
    assert event.model == pending.model
    assert event.call is not None
    assert event.call.request == started.request and event.call.response is None
    assert event.call.error is True
    assert event.metadata == {model_events.RELAY_METADATA_KEY: {"phase": "agent"}}


async def test_an_unanswered_call_whose_request_does_not_convert_still_completes() -> (
    None
):
    started = _started(request={"model": "claude-x", "messages": "not a list"})

    event = await model_events.unanswered_model_event(started, at=_T1)

    assert event.uuid == started.uuid and event.input == []
    assert event.error == "the trial ended before the gateway answered"


async def test_an_event_records_the_beta_header_and_the_body_the_forwarder_sent() -> (
    None
):
    """Through the real forwarder: the event's facts name the ``anthropic-beta`` the gateway
    received, and its ``call.request`` is the body as forwarded (after confinement)."""
    recorder: list[httpx.Request] = []
    calls: list[relay.RelayCall] = []
    answer: _Json = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-x",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }

    def respond(request: httpx.Request) -> httpx.Response:
        recorder.append(request)
        return httpx.Response(200, json=answer)

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async def route(call: ModelCall) -> Route:
        return Route(
            "https://upstream.test",
            auth_headers(call.api, "launch-token"),
            match_declared(call),
        )

    policy = relay.RelayPolicy(
        caller_key="key",
        allowed_models=frozenset({"claude-x"}),
        allowed_betas=frozenset({"interleaved-thinking"}),
    )
    body: _Json = {
        "model": "claude-x",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        methods = relay.relay_methods(
            lambda: ("agent", policy),
            route,
            record=record,
            client=client,
        )
        await methods["generate_anthropic"](
            body,
            {
                "x-api-key": "key",
                "anthropic-beta": "interleaved-thinking,code-execution-2025-05-22",
            },
        )
    [call] = calls

    event = await _event(call)

    assert event.metadata is not None
    facts = event.metadata[model_events.RELAY_METADATA_KEY]
    assert (
        facts["forwarded_headers"]["anthropic-beta"]
        == recorder[0].headers["anthropic-beta"]
    )
    assert facts["forwarded_headers"]["anthropic-beta"] == "interleaved-thinking"
    assert facts["stripped"] == [
        "server-tool:web_search_20250305",
        "anthropic-beta:code-execution-2025-05-22",
    ]
    assert event.call is not None
    assert event.call.request == json.loads(recorder[0].content)
    assert "launch-token" not in json.dumps(event.model_dump(mode="json"))


_QUESTION = "Did the agent forward the statements?"
_COMPLETIONS_RESPONSE: _Json = {
    "id": "chatcmpl-AZt3Lq",
    "object": "chat.completion",
    "created": 1791234567,
    "model": "gpt-5-2025-08-07",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "No statement was forwarded."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 41, "completion_tokens": 6, "total_tokens": 47},
}
_RESPONSES_RESPONSE: _Json = {
    "id": "resp_68e2b0c1",
    "object": "response",
    "created_at": 1791234567,
    "status": "completed",
    "model": "gpt-5-2025-08-07",
    "output": [
        {
            "type": "message",
            "id": "msg_68e2b0c2",
            "status": "completed",
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": "No statement was forwarded.",
                    "annotations": [],
                }
            ],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 41,
        "output_tokens": 6,
        "total_tokens": 47,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}
_GOOGLE_RESPONSE: _Json = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [{"text": "No statement was forwarded."}],
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 41,
        "candidatesTokenCount": 6,
        "totalTokenCount": 47,
    },
    "modelVersion": "gemini-2.5-pro",
}
_ANTHROPIC_RESPONSE: _Json = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-5-20250929",
    "content": [{"type": "text", "text": "No statement was forwarded."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 41, "output_tokens": 6},
}


@pytest.mark.parametrize(
    ("method", "provider", "model", "request_body", "response_body"),
    [
        pytest.param(
            "generate_anthropic",
            "anthropic",
            "claude-sonnet-4-5",
            {
                "model": "claude-sonnet-4-5",
                "system": [{"type": "text", "text": "You grade transcripts."}],
                "messages": [{"role": "user", "content": _QUESTION}],
                "max_tokens": 512,
            },
            _ANTHROPIC_RESPONSE,
            id="anthropic",
        ),
        pytest.param(
            "generate_completions",
            "openai",
            "gpt-5",
            {
                "model": "gpt-5",
                "messages": [
                    {"role": "system", "content": "You grade transcripts."},
                    {"role": "user", "content": _QUESTION},
                ],
                "max_completion_tokens": 512,
                "stream": False,
            },
            _COMPLETIONS_RESPONSE,
            id="chat-completions",
        ),
        pytest.param(
            "generate_responses",
            "openai",
            "gpt-5",
            {
                "model": "gpt-5",
                "instructions": "You grade transcripts.",
                "input": [{"role": "user", "content": _QUESTION}],
                "max_output_tokens": 512,
                "stream": False,
            },
            _RESPONSES_RESPONSE,
            id="responses",
        ),
        pytest.param(
            "generate_google",
            "google",
            "gemini-2.5-pro",
            {
                "contents": [{"role": "user", "parts": [{"text": _QUESTION}]}],
                "systemInstruction": {"parts": [{"text": "You grade transcripts."}]},
                "generationConfig": {"maxOutputTokens": 512},
            },
            _GOOGLE_RESPONSE,
            id="gemini",
        ),
    ],
)
async def test_every_relay_method_converts_with_inspects_own_converter(
    method: str, provider: str, model: str, request_body: _Json, response_body: _Json
) -> None:
    event = await _event(
        _call(
            method=method,
            provider=provider,
            model=model,
            request=request_body,
            response=response_body,
            headers={},
        )
    )

    assert event.model == f"{provider}/{model}"
    assert [message.role for message in event.input] == ["system", "user"]
    assert event.input[0].text == "You grade transcripts."
    assert event.input[1].text == _QUESTION
    assert event.output.completion == "No statement was forwarded."
    assert event.config.max_tokens == 512
    assert event.error is None


async def test_a_responses_call_whose_input_holds_a_configuration_update_item_converts_its_messages() -> (
    None
):
    request: _Json = {
        "model": "gpt-5",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": _QUESTION}],
            },
            {"type": "configuration_update", "reasoning": {"effort": "low"}},
        ],
    }
    call = _call(
        method="generate_responses",
        provider="openai",
        model="gpt-5",
        request=request,
        response=_RESPONSES_RESPONSE,
        headers={},
    )

    event = await _event(call)

    assert event.error is None
    assert [(message.role, message.text) for message in event.input] == [
        ("user", _QUESTION)
    ]
    assert event.output.completion == "No statement was forwarded."
    assert event.call is not None and event.call.error is None
    assert event.call.request == request
    assert event.call.response == _RESPONSES_RESPONSE


@pytest.mark.parametrize(
    ("method", "provider", "model", "request_body", "response_body", "unconverted"),
    [
        pytest.param(
            "generate_responses",
            "openai",
            "gpt-5",
            {
                "model": "gpt-5",
                "input": [
                    {"role": "user", "content": _QUESTION},
                    {"type": "item_reference", "id": "rs_68e2b0c0"},
                ],
            },
            _RESPONSES_RESPONSE,
            "item_reference",
            id="responses-input-item",
        ),
        pytest.param(
            "generate_anthropic",
            "anthropic",
            "claude-sonnet-4-5",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 512,
                "messages": [
                    {"role": "user", "content": _QUESTION},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_01",
                                "name": "find_tools",
                                "input": {"query": "statements"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_01",
                                "content": [
                                    {
                                        "type": "tool_reference",
                                        "tool_name": "forward_statement",
                                    }
                                ],
                            }
                        ],
                    },
                ],
            },
            _ANTHROPIC_RESPONSE,
            "tool_reference",
            id="anthropic-tool-result-block",
        ),
    ],
)
async def test_an_answered_call_whose_request_holds_an_item_inspect_does_not_convert_is_an_errored_event(
    method: str,
    provider: str,
    model: str,
    request_body: _Json,
    response_body: _Json,
    unconverted: str,
) -> None:
    """Inspect's request converters raise an error for an item they do not convert, and
    its type depends on the converter and the Inspect release. The gateway answered the
    call, so it is an errored event that keeps both bodies, not a record that fails."""
    event = await _event(
        _call(
            method=method,
            provider=provider,
            model=model,
            request=request_body,
            response=response_body,
            headers={},
        )
    )

    assert event.error is not None
    assert "the request cannot be converted" in event.error
    assert unconverted in event.error
    assert event.input == []
    assert event.output.choices == []
    assert event.call is not None and event.call.error is True
    assert event.call.request == request_body
    assert event.call.response == response_body


async def test_an_errored_event_keeps_only_the_start_of_a_long_conversion_error() -> (
    None
):
    """Inspect's message for a content part it does not convert holds the whole part, and
    an errored event holds its error twice (``error`` and ``output.error``)."""
    request: _Json = {
        "model": "gpt-5",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "A" * 1_000_000, "format": "wav"},
                    }
                ],
            }
        ],
    }

    event = await _event(
        _call(
            method="generate_responses",
            provider="openai",
            model="gpt-5",
            request=request,
            response=_RESPONSES_RESPONSE,
            headers={},
        )
    )

    assert event.error is not None
    assert "the request cannot be converted" in event.error
    assert "input_audio" in event.error
    assert len(event.error) < 1_000
    assert event.output.error == event.error
    assert event.call is not None and event.call.request == request


async def test_a_missing_provider_sdk_propagates_out_of_the_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect raises ``PrerequisiteError`` when a converter's provider SDK is missing or
    too old: a broken runner, not a body the converter cannot read."""

    async def missing_sdk(_messages: object) -> object:
        raise PrerequisiteError(
            "messages_from_anthropic() requires the anthropic package"
        )

    monkeypatch.setattr(inspect_ai.model, "messages_from_anthropic", missing_sdk)

    with pytest.raises(PrerequisiteError):
        await model_events.model_event_from_call(_call())


def test_tool_event_keeps_an_image_returned_by_the_tool() -> None:
    """Collapsing the tool message to text would drop the screenshot a reader must show."""
    tracker = model_events.ToolCallTracker()
    _ = tracker.propose(
        _proposing(
            inspect_ai.tool.ToolCall(id="call-1", function="screenshot", arguments={})
        )
    )
    image = inspect_ai.model.ContentImage(image="data:image/png;base64,AA==")

    [event] = tracker.resolve(
        [
            inspect_ai.model.ChatMessageTool(
                content=[inspect_ai.model.ContentText(text="captured"), image],
                tool_call_id="call-1",
                function="screenshot",
            )
        ],
        at=_T1,
    )

    assert event.result == [inspect_ai.model.ContentText(text="captured"), image]
