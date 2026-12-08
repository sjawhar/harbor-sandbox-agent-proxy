"""The host-side forwarder behind a Harbor trial's in-sandbox model proxy (``relay``).

Offline: a fake middleman gateway (``httpx.MockTransport``) stands in for the real one, so
these need no Harbor and run in hawk's dev venv. They pin the contract the relay leans on:
the request body reaches the gateway as the agent wrote it (save confinement and the
proxy-injected fields that would break the real provider), the launch token is sent
upstream and never recorded, every refusal and failure becomes the provider-shaped payload
the proxy forwards, a phase swap needs no restart, and every call is recorded.

Codex's own declarations come from requests Codex itself built, not from an Inspect log:
Inspect's bridge rebuilds each request, so an Inspect ``ModelEvent.call.request`` is
Inspect's request, not the agent's. Both captures ran locally, against a stand-in for the
Responses API; nothing reached OpenAI and the API key was a dummy. Codex 0.153.1, with the
flags Harbor's Codex agent runs it with, and its base URL in ``config.toml``
(``openai_base_url``), which Codex reads rather than ``OPENAI_BASE_URL``::

    npm install @openai/codex@0.153.1
    mkdir -p /tmp/codex-capture/home /tmp/codex-capture/work /tmp/codex-capture/server
    cp fixtures/capture/two_tools_mcp.py /tmp/codex-capture/server/
    cat >/tmp/codex-capture/home/config.toml <<'EOF'
    openai_base_url = "http://127.0.0.1:18767/v1"

    [mcp_servers.capture-tools]
    command = "python3"
    args = ["/tmp/codex-capture/server/two_tools_mcp.py"]
    EOF
    printf '{"OPENAI_API_KEY": "dummy-capture-key"}' >/tmp/codex-capture/home/auth.json
    python3 fixtures/capture/recording_server.py 18767 /tmp/codex-capture/out [QUERY] &
    cd /tmp/codex-capture/work && CODEX_HOME=/tmp/codex-capture/home \\
      OPENAI_API_KEY=dummy-capture-key node_modules/.bin/codex exec \\
      --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --model MODEL \\
      --json --enable unified_exec -c web_search=disabled -- "list the tools you have"

(Codex adds a ``[projects."/tmp/codex-capture/work"]`` trust table to that ``config.toml``
itself on its first run.) Where Codex 0.153.1 declares its tools depends on the model:

- ``fixtures/codex_responses_tool_search.json``: ``MODEL`` ``gpt-5.5``, ``QUERY``
  ``"ping echo"``. The request's top-level ``tools`` carry the client
  ``{"type": "tool_search", "execution": "client"}``, and the MCP server's tools are
  deferred: the recording server answers the first request with a client ``tool_search``
  call, and the second request, the fixture, carries the ``mcp__capture_tools`` namespace
  in its ``tool_search_output`` input item. ``gpt-5.2`` and ``gpt-5.4`` declare the same.
- ``fixtures/codex_responses_code_mode.json``: ``MODEL`` ``gpt-5.6-sol``, no ``QUERY``. A
  code-mode model: one ``additional_tools`` input item and no top-level ``tools``,
  declaring the namespaces ``functions`` (``exec``, ``wait``, ``request_user_input``) and
  ``collaboration``, and no MCP namespace: the MCP tools are reachable only from inside
  ``exec``. The first request is the fixture.
- ``gpt-5.1``, which Codex's model catalog does not list, declares the
  ``mcp__capture_tools`` namespace directly in its top-level ``tools``, with no
  ``tool_search``; the assertions also run with the declarations moved there and into an
  ``additional_tools`` item.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import pathlib
import re
from typing import TYPE_CHECKING, Literal, override

import anyio
import httpx
import pydantic
import pytest

from harbor_sandbox_agent_proxy import relay
from harbor_sandbox_agent_proxy.routing import (
    ModelCall,
    RequestDialect,
    Route,
    RouteCall,
    RouteRefused,
    auth_headers,
    match_declared,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

_CALLER_KEY = "test-caller-key"
_FIXTURES = pathlib.Path(__file__).parent / "fixtures"

type _Json = dict[str, pydantic.JsonValue]


class _Token:
    """A token callable that counts how often it is consulted."""

    def __init__(self, value: str = "launch-token") -> None:
        self.value: str = value
        self.calls: int = 0

    def __call__(self) -> str:
        self.calls += 1
        return self.value


class _Recorder:
    """A MockTransport handler that records each request before delegating to ``responder``."""

    def __init__(self, responder: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._responder: Callable[[httpx.Request], httpx.Response] = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)


def _route(token: Callable[[], str]) -> RouteCall:
    """Return a host-owned route that admits the launch's declared model."""

    bases = {
        RequestDialect.MESSAGES: "https://gw.test/anthropic",
        RequestDialect.CHAT_COMPLETIONS: "https://gw.test/openai/v1",
        RequestDialect.RESPONSES: "https://gw.test/openai/v1",
        RequestDialect.GEMINI: "https://gw.test/google-ai",
    }

    async def route(call: ModelCall) -> Route:
        return Route(
            bases[call.api], auth_headers(call.api, token()), match_declared(call)
        )

    return route


# Every model the forwarding tests name, declared so the mandatory model pin admits them.
_DECLARED: frozenset[str] = frozenset({"claude-x", "m", "gpt", "gemini-2.0", "g"})


def _policy(**overrides: object) -> relay.RelayPolicy:
    """A permissive policy for the forwarding tests: it admits ``_CALLER_KEY``, every model
    they name and every client tool, so a call's body is forwarded unchanged unless a test
    overrides a knob."""
    base = relay.RelayPolicy(
        caller_key=_CALLER_KEY,
        allowed_models=_DECLARED,
        allowed_betas=frozenset({"feature-1"}),
    )
    return dataclasses.replace(base, **overrides)


@pytest.fixture(autouse=True)
def fast_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero the retry backoff so the retry tests do not sleep real seconds."""
    monkeypatch.setattr(relay, "_BASE_BACKOFF_SEC", 0.0)
    monkeypatch.setattr(relay, "_MAX_BACKOFF_SEC", 0.0)


def _responds(
    status: int, body: pydantic.JsonValue
) -> Callable[[httpx.Request], httpx.Response]:
    def responder(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    return responder


def _sse_events_responds(
    events: list[_Json],
) -> Callable[[httpx.Request], httpx.Response]:
    """A server-sent-event response streaming one ``data:`` line per item in ``events``."""
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)

    def responder(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    return responder


def _sse_text_responds(body: str) -> Callable[[httpx.Request], httpx.Response]:
    """A streamed response whose raw body is exactly ``body``: a malformed payload, a raw
    JSON error line or a Unicode line separator a hand-built event list cannot make."""

    def responder(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    return responder


@dataclasses.dataclass
class _Outcome:
    recorder: _Recorder
    result: _Json
    calls: list[relay.RelayCall]
    token: _Token
    started: list[relay.RelayCallStarted]

    @property
    def forwarded(self) -> _Json:
        """The body the gateway received."""
        parsed: _Json = json.loads(self.recorder.requests[0].content)
        return parsed

    @property
    def error(self) -> _Json:
        """The provider-error payload the handler returned."""
        payload = self.result[relay.PROVIDER_ERROR_KEY]
        assert isinstance(payload, dict)
        return payload


async def _call(
    method: str,
    body: _Json,
    responder: Callable[[httpx.Request], httpx.Response],
    *,
    headers: dict[str, str] | None = None,
    token: _Token | None = None,
    policy: relay.RelayPolicy | None = None,
    route: RouteCall | None = None,
    started: list[relay.RelayCallStarted] | None = None,
) -> _Outcome:
    the_token = token if token is not None else _Token()
    recorder = _Recorder(responder)
    calls: list[relay.RelayCall] = []
    announced = started if started is not None else []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async def start(call: relay.RelayCallStarted) -> None:
        announced.append(call)

    # Every call authenticates with the caller key by default; a test overrides the header
    # to exercise a forged caller.
    sent_headers = {"x-api-key": _CALLER_KEY, **(headers or {})}
    the_policy = policy if policy is not None else _policy()
    host_route = route if route is not None else _route(the_token)
    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        methods = relay.relay_methods(
            lambda: ("agent", the_policy),
            host_route,
            record=record,
            started=start,
            client=client,
        )
        result = await methods[method](body, sent_headers)
    return _Outcome(recorder, result, calls, the_token, announced)


def test_provider_error_key_is_inspects_own() -> None:
    # The proxy binary mirrors this literal; the relay imports Inspect's constant rather
    # than a copy that could drift.
    assert relay.PROVIDER_ERROR_KEY == "__inspect_provider_error__"


# --- forwarding -----------------------------------------------------------------------


async def test_anthropic_body_forwarded_byte_for_byte() -> None:
    body: _Json = {
        "model": "claude-x",
        "max_tokens": 7,
        "messages": [{"role": "user", "content": "hi"}],
        "unknown_future_field": {"nested": [1, 2, 3]},
    }
    url = "https://gw.test/anthropic/v1/messages"
    expected = httpx.Request("POST", url, json=body).content

    outcome = await _call("generate_anthropic", body, _responds(200, {"ok": True}))

    request = outcome.recorder.requests[0]
    assert str(request.url) == url
    assert request.content == expected
    assert list(outcome.forwarded) == [
        "model",
        "max_tokens",
        "messages",
        "unknown_future_field",
    ]
    assert outcome.result == {"ok": True}


async def test_auth_header_sent_upstream_and_never_recorded() -> None:
    outcome = await _call(
        "generate_anthropic", {"model": "m"}, _responds(200, {"ok": True})
    )

    assert outcome.recorder.requests[0].headers["x-api-key"] == "launch-token"
    assert outcome.token.calls == 1
    [call] = outcome.calls
    assert "x-api-key" not in call.headers
    assert "authorization" not in call.headers
    assert call.headers["anthropic-version"] == relay.DEFAULT_ANTHROPIC_VERSION


async def test_anthropic_version_forwarded_from_client_when_present() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(200, {"ok": True}),
        headers={"anthropic-version": "2026-01-01", "anthropic-beta": "feature-1"},
    )

    sent = outcome.recorder.requests[0].headers
    assert sent["anthropic-version"] == "2026-01-01"
    assert sent["anthropic-beta"] == "feature-1"
    # The caller key never leaves the runner; the launch token goes upstream.
    assert sent["x-api-key"] == "launch-token"
    assert outcome.calls[0].headers["anthropic-beta"] == "feature-1"


async def test_openai_completions_uses_bearer_and_chat_completions_path() -> None:
    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": []},
        _responds(200, {"ok": True}),
    )

    request = outcome.recorder.requests[0]
    assert str(request.url) == "https://gw.test/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer launch-token"
    assert "authorization" not in outcome.calls[0].headers


async def test_openai_responses_uses_responses_path() -> None:
    outcome = await _call(
        "generate_responses",
        {"model": "gpt", "input": "hi"},
        _responds(200, {"ok": True}),
    )

    assert (
        str(outcome.recorder.requests[0].url) == "https://gw.test/openai/v1/responses"
    )


async def test_completions_drops_parallel_tool_calls_when_no_tools() -> None:
    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": [], "parallel_tool_calls": False},
        _responds(200, {"ok": True}),
    )

    assert "parallel_tool_calls" not in outcome.forwarded


async def test_completions_keeps_parallel_tool_calls_when_tools_present() -> None:
    outcome = await _call(
        "generate_completions",
        {
            "model": "gpt",
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "parallel_tool_calls": False,
        },
        _responds(200, {"ok": True}),
    )

    assert outcome.forwarded["parallel_tool_calls"] is False


async def test_completions_drops_parallel_tool_calls_when_confinement_strips_every_tool() -> (
    None
):
    outcome = await _call(
        "generate_completions",
        {
            "model": "gpt",
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "Bash"}}],
            "parallel_tool_calls": False,
        },
        _responds(200, {"ok": True}),
        policy=_policy(tools="bridged-only"),
    )

    assert "tools" not in outcome.forwarded
    assert "parallel_tool_calls" not in outcome.forwarded


async def test_google_strips_injected_model_and_always_streams_upstream() -> None:
    body: _Json = {"model": "gemini-2.0", "contents": [{"role": "user"}]}
    event: _Json = {"candidates": [{"index": 0, "finishReason": "STOP"}]}

    outcome = await _call("generate_google", body, _sse_events_responds([event]))

    request = outcome.recorder.requests[0]
    assert (
        str(request.url)
        == "https://gw.test/google-ai/v1beta/models/gemini-2.0:streamGenerateContent?alt=sse"
    )
    assert request.headers["x-goog-api-key"] == "launch-token"
    assert (
        "model" not in outcome.forwarded
    )  # a Gemini body carries no model; it is in the URL
    assert outcome.forwarded["contents"] == [{"role": "user"}]
    assert (
        outcome.calls[0].model == "gemini-2.0"
    )  # the call still records which model ran
    assert outcome.result == {"candidates": [{"index": 0, "finishReason": "STOP"}]}


async def test_one_megabyte_body_round_trips() -> None:
    body: _Json = {
        "model": "m",
        "messages": [{"role": "user", "content": "x" * (1024 * 1024)}],
    }
    response_body: _Json = {"content": [{"type": "text", "text": "y" * (1024 * 1024)}]}

    outcome = await _call("generate_anthropic", body, _responds(200, response_body))

    assert outcome.forwarded == body
    assert outcome.result == response_body
    assert outcome.calls[0].request == body
    assert outcome.calls[0].response == response_body


async def test_twenty_concurrent_calls_are_twenty_records() -> None:
    token = _Token()
    recorder = _Recorder(_responds(200, {"ok": True}))
    calls: list[relay.RelayCall] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy()), _route(token), record=record, client=client
        )["generate_anthropic"]
        await asyncio.gather(
            *(
                generate({"model": "m", "seq": seq}, {"x-api-key": _CALLER_KEY})
                for seq in range(20)
            )
        )

    assert len(calls) == 20
    assert token.calls == 20
    seqs = [call.request["seq"] for call in calls if isinstance(call.request, dict)]
    assert sorted(seq for seq in seqs if isinstance(seq, int)) == list(range(20))


async def test_token_is_consulted_once_per_call() -> None:
    token = _Token()

    def responder(request: httpx.Request) -> httpx.Response:
        if "v1beta/models/" in str(request.url):
            return httpx.Response(
                200,
                text='data: {"candidates": [{"index": 0, "finishReason": "STOP"}]}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={"ok": True})

    async def record(call: relay.RelayCall) -> None:
        del call

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_Recorder(responder))
    ) as client:
        methods = relay.relay_methods(
            lambda: ("agent", _policy()), _route(token), record=record, client=client
        )
        key = {"x-api-key": _CALLER_KEY}
        await methods["generate_anthropic"]({"model": "m"}, key)
        await methods["generate_completions"]({"model": "gpt", "messages": []}, key)
        await methods["generate_google"]({"model": "g", "contents": []}, key)

    assert token.calls == 3


async def test_a_record_callback_that_fails_raises_out_of_the_handler() -> None:
    """A lost record of a model call is a broken runner, not a provider error: the handler
    raises, and its owner decides how the trial ends."""

    async def record(call: relay.RelayCall) -> None:
        raise OSError(f"cannot record {call.method}")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_Recorder(_responds(200, {"ok": True})))
    ) as client:
        methods = relay.relay_methods(
            lambda: ("agent", _policy()),
            _route(_Token()),
            record=record,
            client=client,
        )
        with pytest.raises(OSError, match="cannot record generate_anthropic"):
            await methods["generate_anthropic"](
                {"model": "m"}, {"x-api-key": _CALLER_KEY}
            )


async def test_a_started_callback_that_fails_raises_before_anything_is_sent() -> None:
    """A lost pending event is a broken runner too: the handler raises before the call
    reaches the gateway and records nothing, and the call gives its cap reservation
    back, so the phase's next call is still admitted."""
    recorder = _Recorder(_responds(200, {"ok": True}))
    recorded: list[relay.RelayCall] = []
    announced: list[relay.RelayCallStarted] = []

    async def record(call: relay.RelayCall) -> None:
        recorded.append(call)

    async def started(call: relay.RelayCallStarted) -> None:
        announced.append(call)
        if len(announced) == 1:
            raise OSError(f"cannot start {call.method}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy(max_calls=1)),
            _route(_Token()),
            record=record,
            started=started,
            client=client,
        )["generate_anthropic"]
        key = {"x-api-key": _CALLER_KEY}
        with pytest.raises(OSError, match="cannot start generate_anthropic"):
            await generate({"model": "m"}, key)
        sent_before_the_second_call = len(recorder.requests)
        answer = await generate({"model": "m"}, key)

    assert sent_before_the_second_call == 0
    assert answer == {"ok": True}
    assert len(recorder.requests) == 1
    assert [call.uuid for call in recorded] == [announced[1].uuid]


async def test_a_started_call_that_raises_or_is_cancelled_before_its_record_is_abandoned() -> (
    None
):
    """After the forwarder started a call, an error that is not the gateway's or a
    cancellation before the call's record reaches the ``abandoned`` callback with the
    started call and the error, shielded from the cancellation, and then propagates. A
    call that reaches its record is never abandoned."""
    abandoned: list[tuple[str, str]] = []
    announced: list[relay.RelayCallStarted] = []
    mode: dict[str, object] = {"value": "answer"}

    async def upstream(_request: httpx.Request) -> httpx.Response:
        if mode["value"] == "raise":
            raise RuntimeError("not a transport error")
        scope = mode.get("scope")
        if isinstance(scope, anyio.CancelScope):
            scope.cancel()
            await anyio.sleep(1)
        return httpx.Response(200, json={"content": []})

    async def record(call: relay.RelayCall) -> None:
        del call

    async def started(call: relay.RelayCallStarted) -> None:
        announced.append(call)

    async def abandon(call: relay.RelayCallStarted, error: BaseException) -> None:
        await anyio.sleep(0)  # a checkpoint a cancelled scope raises at, unshielded
        abandoned.append((call.uuid, type(error).__name__))

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy()),
            _route(_Token()),
            record=record,
            started=started,
            abandoned=abandon,
            client=client,
        )["generate_anthropic"]
        key = {"x-api-key": _CALLER_KEY}
        _ = await generate({"model": "m"}, key)
        mode["value"] = "raise"
        with pytest.raises(RuntimeError, match="not a transport error"):
            await generate({"model": "m"}, key)
        mode["value"] = "cancel"
        with anyio.CancelScope() as scope:
            mode["scope"] = scope
            await generate({"model": "m"}, key)

    assert scope.cancelled_caught
    assert abandoned == [
        (announced[1].uuid, "RuntimeError"),
        (announced[2].uuid, "CancelledError"),
    ]


# --- streaming --------------------------------------------------------------------------

# A representative Anthropic SSE stream: text then a tool-use block, whose ``input``
# arrives as ``input_json_delta`` fragments to be reassembled.
_ANTHROPIC_STREAM_EVENTS: list[_Json] = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hel"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "lo"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "tool_use",
            "id": "call_1",
            "name": "Bash",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"cmd":'},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '"ls"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 25},
    },
    {"type": "message_stop"},
]

_ANTHROPIC_ASSEMBLED: _Json = {
    "id": "msg_1",
    "container": None,
    "content": [
        {"citations": None, "text": "Hello", "type": "text"},
        {
            "id": "call_1",
            "caller": None,
            "input": {"cmd": "ls"},
            "name": "Bash",
            "type": "tool_use",
            "toolset_name": None,
        },
    ],
    "model": "m",
    "role": "assistant",
    "stop_details": None,
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "type": "message",
    "usage": {
        "cache_creation": None,
        "cache_creation_input_tokens": None,
        "cache_read_input_tokens": None,
        "inference_geo": None,
        "input_tokens": 10,
        "output_tokens": 25,
        "output_tokens_details": None,
        "server_tool_use": None,
        "service_tier": None,
    },
}

# A Chat Completions SSE stream: a role chunk, text deltas, a tool call whose arguments
# arrive fragmented, a finish chunk, then a ``stream_options.include_usage`` usage chunk.
_COMPLETIONS_STREAM_EVENTS: list[_Json] = [
    {
        "id": "chatcmpl_1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    },
    {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
    },
    {
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": ""},
                        }
                    ]
                },
                "finish_reason": None,
            }
        ],
    },
    {
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '{"cmd":"ls"}'}}
                    ]
                },
                "finish_reason": None,
            }
        ],
    },
    {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
    },
    {
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    },
]

_COMPLETIONS_ASSEMBLED: _Json = {
    "id": "chatcmpl_1",
    "choices": [
        {
            "finish_reason": "tool_calls",
            "index": 0,
            "logprobs": None,
            "message": {
                "content": "Hi",
                "refusal": None,
                "role": "assistant",
                "annotations": None,
                "audio": None,
                "function_call": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"arguments": '{"cmd":"ls"}', "name": "Bash"},
                        "type": "function",
                    }
                ],
            },
        }
    ],
    "created": 1,
    "model": "gpt",
    "object": "chat.completion",
    "metadata": None,
    "moderation": None,
    "service_tier": None,
    "system_fingerprint": None,
    "usage": {
        "completion_tokens": 7,
        "prompt_tokens": 5,
        "total_tokens": 12,
        "completion_tokens_details": None,
        "prompt_tokens_details": None,
    },
}

# A Responses stream: its terminal ``response.completed`` event carries the complete
# ``Response`` object.
_RESPONSES_STREAM_EVENTS: list[_Json] = [
    {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
    {"type": "response.output_text.delta", "item_id": "item_1", "delta": "Hi"},
    {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "status": "completed",
            "model": "gpt",
            "output": [
                {
                    "type": "message",
                    "id": "item_1",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi"}],
                }
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        },
    },
]

# A Gemini stream: text parts concatenate per candidate, and the final chunk carries the
# complete ``usageMetadata``/``finishReason``.
_GOOGLE_STREAM_EVENTS: list[_Json] = [
    {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "Hel"}]}, "index": 0}
        ]
    },
    {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "lo"}]},
                "index": 0,
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 4,
            "candidatesTokenCount": 2,
            "totalTokenCount": 6,
        },
        "modelVersion": "gemini-2.0",
    },
]

_GOOGLE_ASSEMBLED: _Json = {
    "usageMetadata": {
        "promptTokenCount": 4,
        "candidatesTokenCount": 2,
        "totalTokenCount": 6,
    },
    "modelVersion": "gemini-2.0",
    "candidates": [
        {
            "index": 0,
            "content": {"role": "model", "parts": [{"text": "Hello"}]},
            "finishReason": "STOP",
        }
    ],
}


async def test_anthropic_stream_is_forwarded_upstream_and_assembled() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        _sse_events_responds(_ANTHROPIC_STREAM_EVENTS),
    )

    assert outcome.forwarded["stream"] is True
    assert outcome.result == _ANTHROPIC_ASSEMBLED
    assert (
        isinstance(outcome.calls[0].request, dict)
        and outcome.calls[0].request["stream"] is True
    )
    assert outcome.calls[0].response == _ANTHROPIC_ASSEMBLED


async def test_completions_stream_is_forwarded_upstream_and_assembled() -> None:
    outcome = await _call(
        "generate_completions",
        {
            "model": "gpt",
            "messages": [],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        _sse_events_responds(_COMPLETIONS_STREAM_EVENTS),
    )

    assert outcome.forwarded["stream"] is True
    assert outcome.forwarded["stream_options"] == {"include_usage": True}
    assert outcome.result == _COMPLETIONS_ASSEMBLED
    assert outcome.calls[0].response == _COMPLETIONS_ASSEMBLED


async def test_responses_stream_is_forwarded_upstream_and_assembled() -> None:
    outcome = await _call(
        "generate_responses",
        {"model": "gpt", "input": "hi", "stream": True},
        _sse_events_responds(_RESPONSES_STREAM_EVENTS),
    )

    assert outcome.forwarded["stream"] is True
    expected = _RESPONSES_STREAM_EVENTS[-1]["response"]
    assert outcome.result == expected
    assert outcome.calls[0].response == expected


async def test_google_stream_is_forwarded_upstream_and_assembled() -> None:
    outcome = await _call(
        "generate_google",
        {"model": "gemini-2.0", "contents": []},
        _sse_events_responds(_GOOGLE_STREAM_EVENTS),
    )

    assert outcome.result == _GOOGLE_ASSEMBLED
    assert outcome.calls[0].response == _GOOGLE_ASSEMBLED


async def test_anthropic_thinking_and_signature_deltas_are_assembled() -> None:
    events: list[_Json] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Let me "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "think."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig-abc"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]

    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True},
        _sse_events_responds(events),
    )

    assert relay.PROVIDER_ERROR_KEY not in outcome.result
    content = outcome.result["content"]
    assert isinstance(content, list)
    block = content[0]
    assert isinstance(block, dict)
    assert block["thinking"] == "Let me think."
    assert block["signature"] == "sig-abc"


def _anthropic_message_start() -> _Json:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    }


@pytest.mark.parametrize(
    ("method", "body", "responder", "status", "attempts"),
    [
        pytest.param(
            "generate_anthropic",
            {"model": "m", "stream": True},
            _sse_events_responds(
                [
                    _anthropic_message_start(),
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "x"},
                    },
                ]
            ),
            529,
            4,
            id="anthropic-mid-stream-error-event",
        ),
        pytest.param(
            "generate_anthropic",
            {"model": "m", "stream": True},
            _sse_events_responds(
                [
                    _anthropic_message_start(),
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "cut off"},
                    },
                ]
            ),
            502,
            4,
            id="anthropic-no-message-stop",
        ),
        pytest.param(
            "generate_anthropic",
            {"model": "m", "stream": True},
            _sse_events_responds(
                [
                    _anthropic_message_start(),
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "Bash",
                            "input": {},
                        },
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": "]][[??"},
                    },
                ]
            ),
            502,
            4,
            id="anthropic-tool-input-never-parses",
        ),
        pytest.param(
            "generate_anthropic",
            {"model": "m", "stream": True},
            _sse_events_responds(
                [
                    _anthropic_message_start(),
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {"type": "content_block_delta", "index": 0},
                ]
            ),
            502,
            4,
            id="anthropic-delta-missing",
        ),
        pytest.param(
            "generate_completions",
            {"model": "gpt", "messages": [], "stream": True},
            _sse_events_responds(
                [
                    {
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": "partial "}}],
                    },
                    {"error": {"type": "server_error", "message": "upstream died"}},
                ]
            ),
            500,
            4,
            id="completions-mid-stream-error-chunk",
        ),
        pytest.param(
            "generate_completions",
            {"model": "gpt", "messages": [], "stream": True},
            _sse_events_responds(
                [
                    {
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": "cut off"}}],
                    }
                ]
            ),
            502,
            4,
            id="completions-no-finish-reason",
        ),
        pytest.param(
            "generate_completions",
            {"model": "gpt", "messages": [], "stream": True},
            _sse_text_responds("data: {this is not json\n\n"),
            502,
            4,
            id="completions-data-not-json",
        ),
        pytest.param(
            "generate_responses",
            {"model": "gpt", "input": "hi", "stream": True},
            _sse_events_responds(
                [
                    {
                        "type": "response.created",
                        "response": {"id": "resp_1", "status": "in_progress"},
                    }
                ]
            ),
            502,
            4,
            id="responses-no-terminal-event",
        ),
        pytest.param(
            "generate_google",
            {"model": "gemini-2.0", "contents": []},
            _sse_events_responds(
                [
                    {
                        "candidates": [
                            {"index": 0, "content": {"parts": [{"text": "partial"}]}}
                        ]
                    },
                    {
                        "error": {
                            "code": 503,
                            "message": "overloaded",
                            "status": "UNAVAILABLE",
                        }
                    },
                ]
            ),
            503,
            4,
            id="google-mid-stream-data-error",
        ),
        pytest.param(
            "generate_google",
            {"model": "gemini-2.0", "contents": []},
            _sse_text_responds(
                '{\n  "error": {\n    "code": 503,\n    "message": "overloaded"\n  }\n}\n'
            ),
            503,
            4,
            id="google-raw-json-error-line",
        ),
        pytest.param(
            "generate_google",
            {"model": "gemini-2.0", "contents": []},
            _sse_text_responds(
                'data: {"candidates": [{"index": 0, "content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}]}\n\n'
                + '{\n  "error": {\n    "code": 503,\n    "message": "overloaded"\n  }\n}'
            ),
            503,
            4,
            id="google-raw-json-error-at-eof-without-newline",
        ),
        pytest.param(
            "generate_google",
            {"model": "gemini-2.0", "contents": []},
            _sse_text_responds(
                '{\n  "error": {\n    "code": 503,\n    "message": "cut off'
            ),
            502,
            4,
            id="google-raw-json-truncated-at-eof",
        ),
        pytest.param(
            "generate_google",
            {"model": "gemini-2.0", "contents": []},
            _sse_events_responds(
                [
                    {
                        "candidates": [
                            {"index": 0, "content": {"parts": [{"text": "cut off"}]}}
                        ]
                    }
                ]
            ),
            502,
            4,
            id="google-no-finish-reason",
        ),
    ],
)
async def test_a_stream_that_fails_or_never_finishes_is_a_provider_error(
    method: str,
    body: _Json,
    responder: Callable[[httpx.Request], httpx.Response],
    status: int,
    attempts: int,
) -> None:
    """A mid-stream provider error, a stream cut before its terminal marker and a malformed
    event are each the failed call their status implies (retried when it is retryable),
    never an assembled success."""
    outcome = await _call(method, body, responder)

    assert outcome.error["status"] == status
    assert len(outcome.recorder.requests) == attempts
    assert [call.status for call in outcome.calls] == [status]


async def test_google_raw_json_error_line_with_a_brace_inside_the_message_string() -> (
    None
):
    """A literal ``}`` inside the error message's own string value must not end the raw JSON
    object early, which would drop the error."""
    body = (
        '{\n  "error": {\n    "code": 503,\n    "message": "missing } brace"\n  }\n}\n'
    )

    outcome = await _call(
        "generate_google",
        {"model": "gemini-2.0", "contents": []},
        _sse_text_responds(body),
    )

    assert outcome.error["status"] == 503
    error_body = outcome.error["body"]
    assert isinstance(error_body, dict)
    assert error_body["error"] == {"code": 503, "message": "missing } brace"}


async def test_google_blocked_prompt_feedback_with_no_candidates_is_a_valid_terminal_marker() -> (
    None
):
    outcome = await _call(
        "generate_google",
        {"model": "gemini-2.0", "contents": []},
        _sse_events_responds([{"promptFeedback": {"blockReason": "SAFETY"}}]),
    )

    assert relay.PROVIDER_ERROR_KEY not in outcome.result
    assert outcome.calls[0].status == 200


@pytest.mark.parametrize(
    ("code", "status"),
    [("rate_limit_exceeded", 429), ("server_error", 500), ("something_else", 400)],
)
async def test_responses_error_event_status_mapped_by_code(
    code: str, status: int
) -> None:
    outcome = await _call(
        "generate_responses",
        {"model": "gpt", "input": "hi", "stream": True},
        _sse_events_responds([{"type": "error", "code": code, "message": "boom"}]),
    )

    assert outcome.error["status"] == status
    error_body = outcome.error["body"]
    assert isinstance(error_body, dict)
    assert error_body["error"] == {"message": "boom", "code": code}
    assert outcome.calls[0].status == status


async def test_a_non_sse_2xx_response_to_a_streamed_request_is_returned_without_retry() -> (
    None
):
    """An OpenAI-compatible provider that ignores ``stream`` and answers with a complete
    JSON body is returned as it answered, never retried as an unassemblable stream."""
    completion: _Json = {"id": "c1", "object": "chat.completion", "choices": []}

    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": [], "stream": True},
        _responds(200, completion),
    )

    assert outcome.result == completion
    assert len(outcome.recorder.requests) == 1
    assert outcome.calls[0].status == 200


async def test_a_unicode_line_separator_inside_event_data_does_not_split_the_event() -> (
    None
):
    chunk: _Json = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "before\u2028after"},
                "finish_reason": "stop",
            }
        ],
    }
    body = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": [], "stream": True},
        _sse_text_responds(body),
    )

    choices = outcome.result["choices"]
    assert isinstance(choices, list) and isinstance(choices[0], dict)
    message = choices[0]["message"]
    assert isinstance(message, dict)
    assert message["content"] == "before\u2028after"


async def test_invalid_utf8_inside_a_data_line_is_a_502_not_a_crash() -> None:
    body = (
        b'data: {"id": "c1", "object": "chat.completion.chunk", "choices": '
        b'[{"index": 0, "delta": {"content": "abc\xff def"}, "finish_reason": "stop"}]}'
        b"\n\n"
    )

    def responder(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )

    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": [], "stream": True},
        responder,
    )

    assert outcome.error["status"] == 502
    assert "not valid UTF-8" in str(outcome.error["message"])
    assert outcome.calls[0].status == 502


async def test_stream_options_is_forwarded_unchanged_for_completions() -> None:
    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": [], "stream": True, "stream_options": {"x": 1}},
        _sse_events_responds([{"object": "chat.completion.chunk", "choices": []}]),
    )

    assert outcome.forwarded["stream"] is True
    assert outcome.forwarded["stream_options"] == {"x": 1}


# --- failures and retries -------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 429, 500, 503])
async def test_a_non_2xx_answer_becomes_a_provider_error_and_is_recorded(
    status: int,
) -> None:
    error_body: _Json = {"error": {"type": "overloaded", "message": "nope"}}

    outcome = await _call(
        "generate_anthropic", {"model": "m"}, _responds(status, error_body)
    )

    assert outcome.error["status"] == status
    assert outcome.error["body"] == error_body
    assert outcome.calls[0].status == status
    assert outcome.calls[0].response == error_body


@pytest.mark.parametrize("status", [429, 503])
async def test_a_retryable_status_is_retried_and_honours_retry_after(
    status: int,
) -> None:
    attempts = {"count": 0}

    def flaky(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return httpx.Response(
                status,
                json={"error": {"message": "slow down"}},
                headers={"retry-after": "0"},
            )
        return httpx.Response(200, json={"content": []})

    outcome = await _call("generate_anthropic", {"model": "m"}, flaky)

    assert (
        relay.PROVIDER_ERROR_KEY not in outcome.result
    )  # it recovered on the third attempt
    assert len(outcome.recorder.requests) == 3
    assert [call.status for call in outcome.calls] == [200]


async def test_transport_failure_becomes_a_502_after_retries() -> None:
    def explode(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("gateway unreachable")

    outcome = await _call("generate_anthropic", {"model": "m"}, explode)

    # A transport error maps to HTTP 502 (not None), so a reader tells a gateway failure
    # from a request the forwarder never addressed.
    assert outcome.error["status"] == 502
    assert len(outcome.recorder.requests) == 4
    assert [call.status for call in outcome.calls] == [502]


def _scripted(*statuses: int | None) -> Callable[[httpx.Request], httpx.Response]:
    """An upstream that answers ``statuses`` in order, one per attempt; ``None`` is a
    connection that cannot be made."""
    left = list(statuses)

    def upstream(_request: httpx.Request) -> httpx.Response:
        status = left.pop(0)
        if status is None:
            raise httpx.ConnectError("gateway unreachable")
        if status == 200:
            return httpx.Response(200, json={"content": []})
        return httpx.Response(status, json={"error": {"message": "slow down"}})

    return upstream


async def test_each_call_records_how_many_attempts_it_made() -> None:
    """A call keeps the attempts it made upstream, whatever its last answer was; a call
    answered on its first attempt leaves the count out of its record, so it serializes as
    a 0.2.0 call did. Each call is started once, however many attempts it makes."""
    answered = await _call("generate_anthropic", {"model": "m"}, _scripted(200))
    rejected = await _call("generate_anthropic", {"model": "m"}, _scripted(400))
    retried = await _call("generate_anthropic", {"model": "m"}, _scripted(429, 200))
    exhausted = await _call(
        "generate_anthropic",
        {"model": "m"},
        _scripted(503, 503),
        policy=_policy(max_attempts=2),
    )
    unreached = await _call(
        "generate_anthropic", {"model": "m"}, _scripted(None, None, None, None)
    )

    attempts = [
        [call.attempts for call in outcome.calls]
        for outcome in (answered, rejected, retried, exhausted, unreached)
    ]
    assert attempts == [[1], [1], [2], [2], [4]]
    assert "attempts" not in json.loads(answered.calls[0].model_dump_json())
    assert json.loads(retried.calls[0].model_dump_json())["attempts"] == 2
    assert [len(outcome.started) for outcome in (answered, retried, unreached)] == [
        1,
        1,
        1,
    ]


async def test_a_forwarded_call_is_started_before_it_is_sent_under_its_records_uuid() -> (
    None
):
    """The forwarder announces each call it is about to send with what its record will say
    about the request: the same uuid, phase, time, method, provider, dialect and model, the
    body as confined (a server tool stripped) and the upstream headers without their auth
    header."""
    started: list[relay.RelayCallStarted] = []
    announced_when_sent: list[int] = []

    def upstream(_request: httpx.Request) -> httpx.Response:
        announced_when_sent.append(len(started))
        return httpx.Response(200, json={"content": []})

    body: _Json = {
        "model": "claude-x",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
    }
    outcome = await _call(
        "generate_anthropic",
        body,
        upstream,
        headers={"anthropic-beta": "feature-1"},
        started=started,
    )

    [announced] = outcome.started
    [call] = outcome.calls
    assert announced_when_sent == [1]
    assert announced.uuid == call.uuid
    assert (
        announced.phase,
        announced.ts_request,
        announced.method,
        announced.provider,
        announced.dialect,
        announced.model,
    ) == (
        call.phase,
        call.ts_request,
        call.method,
        call.provider,
        call.dialect,
        call.model,
    )
    assert announced.request == call.request == outcome.forwarded
    assert "tools" not in outcome.forwarded
    assert announced.headers == call.headers
    assert announced.headers["anthropic-beta"] == "feature-1"
    assert not {name.lower() for name in announced.headers} & {
        "x-api-key",
        "authorization",
    }


async def test_a_call_refused_before_forwarding_is_never_started() -> None:
    """A refused call never reaches the gateway, so it is never started; its record still
    has a uuid of its own, which its errored event takes."""
    forged = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(200, {"content": []}),
        headers={"x-api-key": "wrong"},
    )
    undeclared = await _call(
        "generate_anthropic", {"model": "undeclared"}, _responds(200, {"content": []})
    )
    oversized = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(200, {"content": []}),
        policy=_policy(max_request_bytes=1),
    )

    outcomes = (forged, undeclared, oversized)
    assert [outcome.started for outcome in outcomes] == [[], [], []]
    assert [outcome.recorder.requests for outcome in outcomes] == [[], [], []]
    assert [
        call.refused is not None for outcome in outcomes for call in outcome.calls
    ] == [
        True,
        True,
        True,
    ]
    assert len({call.uuid for outcome in outcomes for call in outcome.calls}) == 3


async def test_timeout_becomes_a_504() -> None:
    def time_out(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow gateway")

    outcome = await _call("generate_anthropic", {"model": "m"}, time_out)

    assert outcome.error["status"] == 504
    assert outcome.calls[0].status == 504


async def test_a_2xx_non_object_body_becomes_a_502() -> None:
    outcome = await _call(
        "generate_anthropic", {"model": "m"}, _responds(200, ["not", "an", "object"])
    )

    assert outcome.error["status"] == 502


async def test_an_upstream_error_message_is_surfaced() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(400, {"error": {"type": "invalid", "message": "bad request field"}}),
    )

    assert "bad request field" in str(outcome.error["message"])


# --- attempts, transport failures and response headers ----------------------------------

# How a client reads the upstream retry-after back from the end of an error message.
_RETRY_AFTER_MARK = re.compile(r' \(retry-after: ("(?:[^"\\]|\\.)*")\)\Z')


def _retry_after_in(message: pydantic.JsonValue) -> str | None:
    match = _RETRY_AFTER_MARK.search(str(message))
    return None if match is None else json.loads(match.group(1))


def _shed(_request: httpx.Request) -> httpx.Response:
    """The gateway's shed: a 429 that asks the caller to wait 600 s."""
    return httpx.Response(
        429,
        json={"error": {"type": "rate_limit_error", "message": "shed"}},
        headers={"retry-after": "600"},
    )


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Every wait the relay makes between attempts, made at once."""
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(relay.anyio, "sleep", sleep)
    return waited


_RECORDS_RETRY_AFTER = frozenset({"retry-after"})


async def test_one_attempt_returns_a_429_at_once_with_its_retry_after_in_the_message(
    sleeps: list[float],
) -> None:
    """With ``max_attempts`` 1 the relay sends the call once and gives the caller the 429
    itself, at once, with the upstream's retry-after in a form the caller reads back."""
    outcome = await _call(
        "generate_anthropic",
        {"model": "m"},
        _shed,
        policy=_policy(max_attempts=1, recorded_response_headers=_RECORDS_RETRY_AFTER),
    )

    assert len(outcome.recorder.requests) == 1
    assert sleeps == []
    assert outcome.error["status"] == 429
    assert outcome.error["message"] == (
        'generate_anthropic: gateway error (HTTP 429): shed (retry-after: "600")'
    )
    assert _retry_after_in(outcome.error["message"]) == "600"
    [call] = outcome.calls
    assert (call.status, call.response_headers) == (429, {"retry-after": "600"})


async def test_more_attempts_than_a_float_exponent_holds_wait_the_cap_and_return_the_error(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    """The backoff stops doubling at its cap, so a policy of more than 1,025 attempts
    (past the attempt whose ``2.0**attempt`` no float holds) still waits at most the cap
    between them, and gives the caller the last provider error, recorded once."""
    monkeypatch.setattr(relay, "_BASE_BACKOFF_SEC", 1.0)
    monkeypatch.setattr(relay, "_MAX_BACKOFF_SEC", 20.0)
    attempts = 1_030
    busy: _Json = {"error": {"type": "overloaded_error", "message": "busy"}}

    outcome = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(503, busy),
        policy=_policy(max_attempts=attempts),
    )

    assert len(outcome.recorder.requests) == attempts
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0] + [20.0] * (attempts - 6)
    assert outcome.error == {
        "status": 503,
        "message": "generate_anthropic: gateway error (HTTP 503): busy",
        "body": busy,
    }
    [call] = outcome.calls
    assert (call.status, call.response) == (503, busy)


async def test_the_default_policy_still_makes_four_attempts_and_adds_no_retry_after() -> (
    None
):
    default = relay.RelayPolicy(caller_key=_CALLER_KEY, allowed_models=_DECLARED)

    def slow_down(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "slow down"}},
            headers={"retry-after": "0"},
        )

    outcome = await _call(
        "generate_anthropic", {"model": "m"}, slow_down, policy=default
    )

    assert len(outcome.recorder.requests) == 4
    assert outcome.error["status"] == 429
    assert outcome.error["message"] == (
        "generate_anthropic: gateway error (HTTP 429): slow down"
    )
    assert (
        default.max_attempts,
        default.recorded_response_headers,
        default.usage_detail,
    ) == (4, frozenset(), False)
    [call] = outcome.calls
    assert call.response_headers == {}
    assert "response_headers" not in call.model_dump()


@pytest.mark.parametrize("stream", [False, True], ids=["unstreamed", "streamed"])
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
        pytest.param(
            httpx.ConnectTimeout("no connection"),
            504,
            "connect_failure",
            id="connect-timeout",
        ),
        pytest.param(
            httpx.RemoteProtocolError("peer closed the connection"),
            502,
            "other",
            id="other-transport-error",
        ),
    ],
)
async def test_a_read_timeout_and_a_connect_failure_are_two_named_classes(
    error: httpx.HTTPError, status: int, failure: str, stream: bool
) -> None:
    """Under ``usage_detail``, a 502 or 504 the relay makes of a transport failure names the
    failure's class, so a reader tells a request never sent from one the upstream did not
    answer in time; without it the call records no class, as before."""

    def fail(_request: httpx.Request) -> httpx.Response:
        raise error

    detailed = await _call(
        "generate_anthropic",
        {"model": "m", "stream": stream},
        fail,
        policy=_policy(usage_detail=True),
    )
    default = await _call("generate_anthropic", {"model": "m", "stream": stream}, fail)

    assert detailed.error["status"] == default.error["status"] == status
    assert len(detailed.recorder.requests) == len(default.recorder.requests) == 4
    [call] = detailed.calls
    assert (call.status, call.transport_failure) == (status, failure)
    [plain] = default.calls
    assert plain.transport_failure is None
    assert "transport_failure" not in plain.model_dump()


async def test_one_attempt_gives_a_streamed_429_at_once_with_its_retry_after(
    sleeps: list[float],
) -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        _shed,
        policy=_policy(max_attempts=1, recorded_response_headers=_RECORDS_RETRY_AFTER),
    )

    assert outcome.forwarded["stream"] is True
    assert len(outcome.recorder.requests) == 1
    assert sleeps == []
    assert outcome.error["status"] == 429
    assert _retry_after_in(outcome.error["message"]) == "600"
    assert outcome.calls[0].response_headers == {"retry-after": "600"}


# A stream the gateway cuts at its time bound: the reply starts, then an error event.
_CUT_STREAM_EVENTS: list[_Json] = [
    *_ANTHROPIC_STREAM_EVENTS[:3],
    {
        "type": "error",
        "error": {"type": "api_error", "message": "stream cut at the 580 s bound"},
    },
]


@pytest.mark.parametrize(("max_attempts", "sent"), [(1, 1), (4, 4)])
async def test_a_stream_cut_is_retried_only_within_max_attempts(
    max_attempts: int, sent: int
) -> None:
    """A stream that ends in the gateway's error event is the 500 that names its bound;
    with ``max_attempts`` 1 the caller gets it after the one attempt."""
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        _sse_events_responds(_CUT_STREAM_EVENTS),
        policy=_policy(
            max_attempts=max_attempts, recorded_response_headers=_RECORDS_RETRY_AFTER
        ),
    )

    assert len(outcome.recorder.requests) == sent
    assert outcome.error["status"] == 500
    assert outcome.error["message"] == (
        "generate_anthropic: gateway error (HTTP 500): stream cut at the 580 s bound"
    )
    [call] = outcome.calls
    assert (call.status, call.transport_failure) == (500, None)


# A stream whose message_start names msg_1, then a data line that is no JSON.
_MALFORMED_AFTER_START = (
    f"data: {json.dumps(_ANTHROPIC_STREAM_EVENTS[0])}\n\ndata: {{not json\n\n"
)


@pytest.mark.parametrize(
    ("responder", "status"),
    [
        pytest.param(_sse_events_responds(_CUT_STREAM_EVENTS), 500, id="gateway-cut"),
        pytest.param(_sse_text_responds(_MALFORMED_AFTER_START), 502, id="malformed"),
    ],
)
async def test_a_stream_that_fails_keeps_the_id_its_message_start_named(
    responder: Callable[[httpx.Request], httpx.Response], status: int
) -> None:
    """Under ``usage_detail`` the call keeps the upstream's response id even when its
    stream fails after ``message_start``; without it the record names no id, as before."""
    detailed = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        responder,
        policy=_policy(max_attempts=1, usage_detail=True),
    )
    default = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        responder,
        policy=_policy(max_attempts=1),
    )

    [call] = detailed.calls
    assert (call.status, call.response_id, call.transport_failure) == (
        status,
        "msg_1",
        None,
    )
    [plain] = default.calls
    assert (plain.status, plain.response_id) == (status, None)
    assert "response_id" not in plain.model_dump()


class _OpensThenFails(httpx.AsyncByteStream):
    """A response body that sends ``chunks`` and then fails as a transport does."""

    def __init__(self, chunks: list[bytes], error: httpx.HTTPError) -> None:
        self._chunks: list[bytes] = chunks
        self._error: httpx.HTTPError = error

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise self._error


def _opens_then_fails(
    events: list[_Json],
    error: httpx.HTTPError,
    headers: dict[str, str] | None = None,
    *,
    status: int = 200,
) -> Callable[[httpx.Request], httpx.Response]:
    """A ``status`` event stream that sends ``events`` and then fails with ``error``:
    the response has opened, so its headers have arrived."""
    chunks = [f"data: {json.dumps(event)}\n\n".encode() for event in events]

    def responder(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            headers={"content-type": "text/event-stream", **(headers or {})},
            stream=_OpensThenFails(chunks, error),
        )

    return responder


# The headers of a stream another deployment than the expected one served.
_SERVED_BY_ANOTHER = {
    "x-litellm-model-id": "deployment-other",
    "anthropic-organization-id": "organization-1",
}
_RECORDS_SERVED = frozenset({"X-LiteLLM-Model-Id", "anthropic-organization-id"})


@pytest.mark.parametrize("detail", [True, False], ids=["usage-detail", "default"])
async def test_a_transport_error_after_the_response_opened_keeps_its_headers_and_id(
    detail: bool,
) -> None:
    """A read timeout after a stream's headers and its ``message_start`` arrived, with a
    tool call begun, is still the relay's 504 of a read timeout and never an answer. The
    call keeps the headers the policy names and, under ``usage_detail``, the id the
    stream named and the failure's class."""
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        _opens_then_fails(
            _ANTHROPIC_STREAM_EVENTS[:7],
            httpx.ReadTimeout("no chunk within the read timeout"),
            _SERVED_BY_ANOTHER,
        ),
        policy=_policy(
            max_attempts=1,
            recorded_response_headers=_RECORDS_SERVED,
            usage_detail=detail,
        ),
    )

    assert set(outcome.result) == {relay.PROVIDER_ERROR_KEY}
    assert outcome.error["status"] == 504
    error_body = outcome.error["body"]
    assert isinstance(error_body, dict) and set(error_body) == {"error"}
    [call] = outcome.calls
    assert (call.status, call.response_headers) == (504, _SERVED_BY_ANOTHER)
    if detail:
        assert (call.transport_failure, call.response_id) == ("read_timeout", "msg_1")
    else:
        assert (call.transport_failure, call.response_id) == (None, None)


@pytest.mark.parametrize(
    "responder",
    [
        pytest.param(
            _opens_then_fails(
                _ANTHROPIC_STREAM_EVENTS[:3],
                httpx.ReadTimeout("no chunk within the read timeout"),
                {"retry-after": "600"},
            ),
            id="event-stream",
        ),
        pytest.param(
            _opens_then_fails(
                [],
                httpx.ReadTimeout("no chunk within the read timeout"),
                {"retry-after": "600"},
                status=429,
            ),
            id="error-answer",
        ),
    ],
)
async def test_a_transport_error_after_the_response_opened_waits_as_one(
    sleeps: list[float], responder: Callable[[httpx.Request], httpx.Response]
) -> None:
    """The opened response's headers are kept for the record only: a retry-after among
    them, a 429's included, neither sets the wait before the next attempt nor reaches
    the caller's message, as for any transport failure."""
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "stream": True, "messages": []},
        responder,
        policy=_policy(max_attempts=2, recorded_response_headers=_RECORDS_RETRY_AFTER),
    )

    assert len(outcome.recorder.requests) == 2
    assert sleeps == [0.0]
    assert outcome.error["status"] == 504
    assert _retry_after_in(outcome.error["message"]) is None
    [call] = outcome.calls
    assert (call.status, call.response_headers) == (504, {"retry-after": "600"})


# The start of a Messages answer's JSON body, cut before it ends.
_PARTIAL_JSON = b'{"id": "msg_1", "type": "message", "content": [{"type": "tool_use"'


@pytest.mark.parametrize(
    ("status", "chunks"),
    [
        pytest.param(200, [_PARTIAL_JSON], id="answer-cut-in-its-body"),
        pytest.param(429, [], id="error-answer-cut-before-its-body"),
    ],
)
async def test_an_unstreamed_answer_cut_after_its_headers_keeps_them(
    sleeps: list[float], status: int, chunks: list[bytes]
) -> None:
    """A call that asked for no stream, whose answer's body read times out after its
    headers arrived, is the relay's 504 of a read timeout, retried and waited for as any
    transport failure, and keeps the headers the policy names. Nothing of the cut body
    is read: no id, no answer."""
    headers = {**_SERVED_BY_ANOTHER, "retry-after": "600"}

    def responder(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            headers={"content-type": "application/json", **headers},
            stream=_OpensThenFails(
                chunks, httpx.ReadTimeout("no chunk within the read timeout")
            ),
        )

    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "messages": []},
        responder,
        policy=_policy(
            max_attempts=2,
            recorded_response_headers=_RECORDS_SERVED | _RECORDS_RETRY_AFTER,
            usage_detail=True,
        ),
    )

    assert "stream" not in outcome.forwarded
    assert len(outcome.recorder.requests) == 2
    assert sleeps == [0.0]
    assert set(outcome.result) == {relay.PROVIDER_ERROR_KEY}
    assert outcome.error["status"] == 504
    error_body = outcome.error["body"]
    assert isinstance(error_body, dict) and set(error_body) == {"error"}
    assert _retry_after_in(outcome.error["message"]) is None
    [call] = outcome.calls
    assert (call.status, call.transport_failure, call.response_id) == (
        504,
        "read_timeout",
        None,
    )
    assert call.response_headers == headers


# A message_start that reports the prompt's counts, cache counts among them, and the
# stream's first output count, which is not the message's total.
_REPORTING_START: _Json = {
    "type": "message_start",
    "message": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 30,
            "cache_creation_input_tokens": 7,
            "cache_read_input_tokens": 11,
            "output_tokens": 1,
        },
    },
}
# What a failed stream that began with ``_REPORTING_START`` keeps of its counts.
_REPORTED_USAGE: _Json = {
    "input_tokens": 30,
    "cache_creation_input_tokens": 7,
    "cache_read_input_tokens": 11,
}
_REFUSAL_STOP: _Json = {
    "type": "refusal",
    "category": "cyber",
    "explanation": "free text",
}
# The model's refusal, with a later output count, and no message_stop after it.
_REFUSAL_DELTA: _Json = {
    "type": "message_delta",
    "delta": {
        "stop_reason": "refusal",
        "stop_sequence": None,
        "stop_details": _REFUSAL_STOP,
    },
    "usage": {"output_tokens": 25},
}
# Later deltas of a stream that refused: one that leaves the stop out and reports
# another cache count, one that clears the stop and the input count, and one whose
# usage is no object.
_SILENT_DELTA: _Json = {
    "type": "message_delta",
    "delta": {},
    "usage": {"output_tokens": 40, "cache_read_input_tokens": 12},
}
_CLEARING_DELTA: _Json = {
    "type": "message_delta",
    "delta": {"stop_reason": None, "stop_details": None},
    "usage": {"output_tokens": 40, "input_tokens": None},
}
_UNREADABLE_USAGE_DELTA: _Json = {
    "type": "message_delta",
    "delta": {},
    "usage": "unreadable",
}
_REFUSED: list[_Json] = [
    _REPORTING_START,
    *_ANTHROPIC_STREAM_EVENTS[1:5],
    _REFUSAL_DELTA,
]


@pytest.mark.parametrize(
    ("responder", "status", "reported"),
    [
        pytest.param(
            _sse_events_responds(
                [
                    _REPORTING_START,
                    *_ANTHROPIC_STREAM_EVENTS[1:3],
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    },
                ]
            ),
            529,
            {"usage": _REPORTED_USAGE},
            id="provider-error",
        ),
        pytest.param(
            _sse_events_responds(_REFUSED),
            502,
            {
                "usage": _REPORTED_USAGE,
                "stop_reason": "refusal",
                "stop_details": _REFUSAL_STOP,
            },
            id="no-message-stop",
        ),
        pytest.param(
            _sse_text_responds(
                f"data: {json.dumps(_REPORTING_START)}\n\ndata: {{not json\n\n"
            ),
            502,
            {"usage": _REPORTED_USAGE},
            id="malformed-event",
        ),
        pytest.param(
            _opens_then_fails(
                [_REPORTING_START, *_ANTHROPIC_STREAM_EVENTS[1:3]],
                httpx.ReadTimeout("no chunk within the read timeout"),
            ),
            504,
            {"usage": _REPORTED_USAGE},
            id="read-timeout",
        ),
        pytest.param(
            _sse_events_responds([*_REFUSED, _SILENT_DELTA]),
            502,
            {
                "usage": {**_REPORTED_USAGE, "cache_read_input_tokens": 12},
                "stop_reason": "refusal",
                "stop_details": _REFUSAL_STOP,
            },
            id="stop-left-out-later",
        ),
        pytest.param(
            _sse_events_responds([*_REFUSED, _CLEARING_DELTA]),
            502,
            {
                "usage": {
                    "cache_creation_input_tokens": 7,
                    "cache_read_input_tokens": 11,
                }
            },
            id="fields-cleared-later",
        ),
        pytest.param(
            _sse_events_responds([*_REFUSED, _UNREADABLE_USAGE_DELTA]),
            502,
            {"stop_reason": "refusal", "stop_details": _REFUSAL_STOP},
            id="unreadable-usage-later",
        ),
    ],
)
async def test_a_failed_stream_records_the_usage_and_stop_it_reported(
    responder: Callable[[httpx.Request], httpx.Response],
    status: int,
    reported: _Json,
) -> None:
    """Under ``usage_detail`` a Messages stream that reports its usage and then fails
    keeps, beside its error, the last counts and stop its events gave: the prompt's
    input and cache counts, never an output count, which no failed stream makes final.
    A later event that leaves a field out keeps it; one that sends it as null, or sends
    a usage that is no object, makes it unknown. The caller gets the same error as
    without it, never the partial message, and the record without it is as before."""
    body: _Json = {"model": "m", "stream": True, "messages": []}
    detailed = await _call(
        "generate_anthropic",
        copy.deepcopy(body),
        responder,
        policy=_policy(max_attempts=1, usage_detail=True),
    )
    default = await _call(
        "generate_anthropic",
        copy.deepcopy(body),
        responder,
        policy=_policy(max_attempts=1),
    )

    assert set(detailed.result) == {relay.PROVIDER_ERROR_KEY}
    assert detailed.error == default.error
    assert detailed.error["status"] == status
    [call] = detailed.calls
    [plain] = default.calls
    assert (call.status, plain.status) == (status, status)
    assert isinstance(plain.response, dict)
    assert not {"usage", "stop_reason", "stop_details"} & set(plain.response)
    assert detailed.error["body"] == plain.response
    assert call.response == {**plain.response, **reported}


async def test_a_host_that_rewrites_the_model_sends_its_name_and_records_both() -> None:
    async def rewrite(call: ModelCall) -> Route:
        declared = match_declared(call)
        return Route(
            "https://gw.test/anthropic",
            auth_headers(call.api, "launch-token"),
            f"{declared}-rewritten",
            caller_model=declared,
        )

    detailed = await _call(
        "generate_anthropic",
        {"model": "m", "messages": []},
        _responds(200, {"content": []}),
        route=rewrite,
        policy=_policy(usage_detail=True),
    )
    default = await _call(
        "generate_anthropic",
        {"model": "m", "messages": []},
        _responds(200, {"content": []}),
        route=rewrite,
    )

    assert detailed.forwarded["model"] == default.forwarded["model"] == "m-rewritten"
    [call] = detailed.calls
    assert (call.model, call.caller_model) == ("m-rewritten", "m")
    assert call.model_dump(mode="json")["caller_model"] == "m"
    [plain] = default.calls
    assert (plain.model, plain.caller_model) == ("m-rewritten", None)
    assert "caller_model" not in plain.model_dump()


# --- the caller ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {"x-api-key": "not-the-caller-key"},
        {"x-api-key": ""},
        {"x-api-key": "", "authorization": "Bearer wrong"},
    ],
    ids=["wrong-key", "empty-key", "wrong-bearer"],
)
async def test_a_caller_without_the_key_is_refused_and_recorded_unauthenticated(
    headers: dict[str, str],
) -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "messages": [{"role": "user", "content": "forge me"}]},
        _responds(200, {"content": []}),
        headers=headers,
    )

    assert "not authenticated" in str(outcome.error["message"])
    assert outcome.recorder.requests == []  # never forwarded
    assert outcome.token.calls == 0  # the launch token is never presented for it
    [call] = outcome.calls
    assert call.authenticated is False
    # The forger's body is not recorded (only a compact marker), so it cannot fill the record.
    assert call.request == {"__refused__": "unauthenticated caller"}


async def test_a_caller_presenting_no_key_at_all_is_refused() -> None:
    recorder = _Recorder(_responds(200, {"content": []}))
    calls: list[relay.RelayCall] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        methods = relay.relay_methods(
            lambda: ("agent", _policy()),
            _route(_Token()),
            record=record,
            client=client,
        )
        result = await methods["generate_anthropic"]({"model": "m"}, None)

    assert relay.PROVIDER_ERROR_KEY in result
    assert recorder.requests == []
    assert [call.authenticated for call in calls] == [False]


async def test_a_bearer_caller_authenticates() -> None:
    outcome = await _call(
        "generate_completions",
        {"model": "gpt", "messages": []},
        _responds(200, {"ok": True}),
        headers={"authorization": f"Bearer {_CALLER_KEY}"},
    )

    assert len(outcome.recorder.requests) == 1
    assert outcome.calls[0].authenticated is True


# --- host routing -----------------------------------------------------------------------


async def test_a_route_refusal_is_recorded_as_a_provider_error() -> None:
    async def refuse(_call: ModelCall) -> Route:
        raise RouteRefused("the host refused this model")

    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "messages": []},
        _responds(200, {"content": []}),
        route=refuse,
    )

    assert "the host refused this model" in str(outcome.error["message"])
    assert outcome.recorder.requests == []
    [call] = outcome.calls
    assert call.request == {
        "__refused__": "request rejected before forwarding",
        "keys": ["messages", "model"],
    }
    assert call.refused is not None


async def test_a_route_runtime_error_propagates_out_of_the_handler() -> None:
    async def broken(_call: ModelCall) -> Route:
        raise RuntimeError("route source is unavailable")

    with pytest.raises(RuntimeError, match="route source is unavailable"):
        _ = await _call(
            "generate_anthropic",
            {"model": "m", "messages": []},
            _responds(200, {"content": []}),
            route=broken,
        )


async def test_a_google_route_model_controls_the_endpoint_and_leaves_the_body_model_free() -> (
    None
):
    async def route(_call: ModelCall) -> Route:
        return Route(
            "https://gw.test/routed",
            auth_headers(RequestDialect.GEMINI, "route-token"),
            "gemini-routed",
        )

    outcome = await _call(
        "generate_google",
        {"model": "g", "contents": []},
        _sse_events_responds([{"candidates": [{"index": 0, "finishReason": "STOP"}]}]),
        route=route,
    )

    request = outcome.recorder.requests[0]
    assert (
        str(request.url)
        == "https://gw.test/routed/v1beta/models/gemini-routed:streamGenerateContent?alt=sse"
    )
    assert request.headers["x-goog-api-key"] == "route-token"
    assert "model" not in outcome.forwarded
    assert outcome.calls[0].model == "gemini-routed"


async def test_an_invalid_google_route_model_is_refused_after_normalization() -> None:
    async def route(_call: ModelCall) -> Route:
        return Route(
            "https://gw.test/routed",
            auth_headers(RequestDialect.GEMINI, "route-token"),
            "not/a-model-id",
        )

    body: _Json = {"model": "g", "contents": []}
    outcome = await _call(
        "generate_google",
        body,
        _sse_events_responds([{"candidates": [{"index": 0, "finishReason": "STOP"}]}]),
        route=route,
    )

    assert "not a valid model id" in str(outcome.error["message"])
    assert outcome.recorder.requests == []
    assert "model" not in body
    assert outcome.calls[0].request == body


# --- the model pin ------------------------------------------------------------------------


async def test_a_model_outside_the_declared_set_is_refused() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "other-model"},
        _responds(200, {"content": []}),
        policy=_policy(allowed_models=frozenset({"claude-x"})),
    )

    assert "not one the launch declared" in str(outcome.error["message"])
    assert outcome.recorder.requests == []


async def test_a_declared_model_is_forwarded_and_compared_as_a_gateway_name() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "claude-x"},
        _responds(200, {"content": []}),
        policy=_policy(allowed_models=frozenset({"anthropic/claude-x"})),
    )

    assert relay.PROVIDER_ERROR_KEY not in outcome.result
    assert len(outcome.recorder.requests) == 1


async def test_a_provider_qualified_wire_model_is_refused_even_when_declared() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "x/claude-x"},
        _responds(200, {"content": []}),
        policy=_policy(allowed_models=frozenset({"claude-x"})),
    )

    assert "not one the launch declared" in str(outcome.error["message"])
    assert outcome.recorder.requests == []


@pytest.mark.parametrize(
    ("method", "wire_model", "declared", "url"),
    [
        (
            "generate_anthropic",
            "anthropic/claude-x",
            "claude-x",
            "https://gw.test/anthropic/v1/messages",
        ),
        (
            "generate_completions",
            "openai/gpt",
            "gpt",
            "https://gw.test/openai/v1/chat/completions",
        ),
        (
            "generate_responses",
            "openai/gpt",
            "gpt",
            "https://gw.test/openai/v1/responses",
        ),
        (
            "generate_google",
            "google/gemini-2.0",
            "gemini-2.0",
            "https://gw.test/google-ai/v1beta/models/gemini-2.0:streamGenerateContent?alt=sse",
        ),
    ],
)
async def test_the_endpoints_own_provider_prefix_is_forwarded_under_the_declared_name(
    method: str, wire_model: str, declared: str, url: str
) -> None:
    """A stock Harbor agent sends ``anthropic/<model>`` whenever a base URL is set. On its
    own provider's endpoint that prefix is dropped: the pin admits the declared name, and
    the gateway and the record see only the bare name."""
    responder = (
        _sse_events_responds([{"candidates": [{"index": 0, "finishReason": "STOP"}]}])
        if method == "generate_google"
        else _responds(200, {})
    )

    outcome = await _call(
        method,
        {"model": wire_model, "contents": []},
        responder,
        policy=_policy(allowed_models=frozenset({declared})),
    )

    assert relay.PROVIDER_ERROR_KEY not in outcome.result
    assert str(outcome.recorder.requests[0].url) == url
    if method == "generate_google":
        assert "model" not in outcome.forwarded
    else:
        assert outcome.forwarded["model"] == declared
    assert outcome.calls[0].model == declared
    assert outcome.calls[0].request == outcome.forwarded


@pytest.mark.parametrize(
    ("method", "wire_model", "declared"),
    [
        ("generate_anthropic", "openai/claude-x", "claude-x"),
        ("generate_anthropic", "google/claude-x", "claude-x"),
        ("generate_completions", "anthropic/gpt", "gpt"),
        ("generate_google", "openai/gemini-2.0", "gemini-2.0"),
        ("generate_anthropic", "anthropic/anthropic/claude-x", "claude-x"),
        ("generate_anthropic", "anthropic/x/claude-x", "claude-x"),
    ],
)
async def test_any_other_provider_prefix_is_refused(
    method: str, wire_model: str, declared: str
) -> None:
    outcome = await _call(
        method,
        {"model": wire_model, "contents": []},
        _responds(200, {}),
        policy=_policy(allowed_models=frozenset({declared})),
    )

    assert "not one the launch declared" in str(outcome.error["message"])
    assert outcome.recorder.requests == []


async def test_a_gemini_model_with_path_traversal_is_refused() -> None:
    outcome = await _call(
        "generate_google",
        {"model": "../x?y#z", "contents": []},
        _responds(200, {"candidates": []}),
    )

    assert "not one the launch declared" in str(outcome.error["message"])
    assert outcome.recorder.requests == []


async def test_a_declared_gemini_model_that_is_no_model_id_is_refused() -> None:
    outcome = await _call(
        "generate_google",
        {"model": "x?y#z", "contents": []},
        _responds(200, {"candidates": []}),
        policy=_policy(allowed_models=frozenset({"x?y#z"})),
    )

    assert "not a valid model id" in str(outcome.error["message"])
    assert outcome.recorder.requests == []


# --- betas and phases ---------------------------------------------------------------------


async def test_with_no_beta_allowlist_the_clients_header_reaches_the_gateway_unchanged() -> (
    None
):
    header = (
        "interleaved-thinking-2025-05-14, effort-2025-11-24,code-execution-2025-05-22"
    )

    outcome = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(200, {"content": []}),
        headers={"anthropic-beta": header},
        policy=_policy(allowed_betas=None),
    )

    assert outcome.recorder.requests[0].headers["anthropic-beta"] == header
    assert outcome.calls[0].stripped == []
    assert outcome.calls[0].headers["anthropic-beta"] == header


async def test_with_a_beta_allowlist_only_the_listed_values_pass() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m"},
        _responds(200, {"content": []}),
        headers={"anthropic-beta": "feature-1,code-execution-2025-05-22"},
    )

    assert outcome.recorder.requests[0].headers["anthropic-beta"] == "feature-1"
    assert outcome.calls[0].stripped == ["anthropic-beta:code-execution-2025-05-22"]


async def test_the_verifier_phase_forwards_a_beta_the_agent_phase_drops() -> None:
    """One ``PolicyGetter`` read on every call: swapping it swaps the key and the betas with
    no new handlers."""
    agent = _policy(caller_key="agent-key", allowed_betas=frozenset({"a"}))
    verifier = _policy(caller_key="verifier-key", allowed_betas=frozenset({"a", "b"}))
    current: list[tuple[relay.RelayPhase, relay.RelayPolicy]] = [("agent", agent)]
    recorder = _Recorder(_responds(200, {"content": []}))
    calls: list[relay.RelayCall] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        generate = relay.relay_methods(
            lambda: current[0], _route(_Token()), record=record, client=client
        )["generate_anthropic"]
        await generate(
            {"model": "m"}, {"x-api-key": "agent-key", "anthropic-beta": "a,b"}
        )
        current[0] = ("verifier", verifier)
        stale = await generate(
            {"model": "m"}, {"x-api-key": "agent-key", "anthropic-beta": "a,b"}
        )
        await generate(
            {"model": "m"}, {"x-api-key": "verifier-key", "anthropic-beta": "a,b"}
        )

    assert [(call.phase, call.authenticated, call.stripped) for call in calls] == [
        ("agent", True, ["anthropic-beta:b"]),
        ("verifier", False, []),  # the agent's key died at the swap
        ("verifier", True, []),
    ]
    assert relay.PROVIDER_ERROR_KEY in stale
    assert [request.headers["anthropic-beta"] for request in recorder.requests] == [
        "a",
        "a,b",
    ]


# --- caps ---------------------------------------------------------------------------------


async def test_the_request_byte_cap_refuses_an_oversized_body() -> None:
    outcome = await _call(
        "generate_anthropic",
        {"model": "m", "messages": [{"role": "user", "content": "x" * 4096}]},
        _responds(200, {"content": []}),
        policy=_policy(max_request_bytes=1024),
    )

    assert "request cap" in str(outcome.error["message"])
    assert outcome.recorder.requests == []


@pytest.mark.parametrize(
    ("cap", "message"),
    [({"max_calls": 1}, "call cap"), ({"max_recorded_bytes": 1}, "recorded-byte cap")],
)
async def test_a_phase_at_its_cap_refuses_further_calls_and_the_next_phase_starts_afresh(
    cap: dict[str, int], message: str
) -> None:
    current: list[tuple[relay.RelayPhase, relay.RelayPolicy]] = [
        ("agent", _policy(**cap))
    ]
    recorder = _Recorder(_responds(200, {"content": []}))
    calls: list[relay.RelayCall] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        generate = relay.relay_methods(
            lambda: current[0], _route(_Token()), record=record, client=client
        )["generate_anthropic"]
        key = {"x-api-key": _CALLER_KEY}
        first = await generate({"model": "m"}, key)
        second = await generate({"model": "m"}, key)
        current[0] = ("verifier", _policy(**cap))
        verifier = await generate({"model": "m"}, key)

    assert relay.PROVIDER_ERROR_KEY not in first
    refusal = second[relay.PROVIDER_ERROR_KEY]
    assert isinstance(refusal, dict)
    assert message in str(refusal["message"])
    assert relay.PROVIDER_ERROR_KEY not in verifier
    assert len(recorder.requests) == 2  # the refused call was never forwarded
    # Past its cap a phase records no more refusals either.
    assert [call.phase for call in calls] == ["agent", "verifier"]


async def test_recorded_cap_receipts_are_payload_free_and_once_per_phase() -> None:
    current: list[tuple[relay.RelayPhase, relay.RelayPolicy]] = [
        ("agent", _policy(max_recorded_bytes=1024))
    ]
    response: _Json = {"content": [{"type": "text", "text": "response-marker" * 2048}]}
    recorder = _Recorder(_responds(200, response))
    calls: list[relay.RelayCall] = []
    receipts: list[relay.RecordedByteCapReceipt] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        methods = relay.relay_methods(
            lambda: current[0],
            _route(_Token()),
            record=record,
            client=client,
            record_terminal_receipt=receipts.append,
        )
        phases: tuple[relay.RelayPhase, ...] = ("agent", "verifier")
        for phase in phases:
            current[0] = (phase, _policy(max_recorded_bytes=1024))
            first = await methods["generate_anthropic"](
                {"model": "m"}, {"x-api-key": _CALLER_KEY}
            )
            assert first == response
            before = len(receipts)
            forged = await methods["generate_anthropic"](
                {"model": "m"}, {"x-api-key": "forged-key"}
            )
            assert "not authenticated" in str(forged[relay.PROVIDER_ERROR_KEY])
            assert len(receipts) == before
            for _ in range(3):
                for generate in methods.values():
                    refused = await generate(
                        {"model": "m", "metadata": "request-marker"},
                        {"x-api-key": _CALLER_KEY},
                    )
                    assert "recorded-byte cap" in str(refused[relay.PROVIDER_ERROR_KEY])
            assert len(receipts) == before + 1

    assert len(recorder.requests) == 2
    assert [call.phase for call in calls] == ["agent", "verifier"]
    assert [receipt.phase for receipt in receipts] == ["agent", "verifier"]
    for receipt, call in zip(receipts, calls, strict=True):
        assert dataclasses.asdict(receipt) == {
            "kind": "relay_recorded_cap",
            "phase": call.phase,
            "time": receipt.time,
            "recorded_bytes": len(call.model_dump_json().encode("utf-8")),
            "cap": 1024,
        }
        assert isinstance(receipt.time, float)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(receipt, "cap", 0)


async def test_request_exceeding_remaining_recording_allowance_keeps_a_receipt() -> (
    None
):
    recorder = _Recorder(_responds(200, {"content": []}))
    calls: list[relay.RelayCall] = []
    receipts: list[relay.RecordedByteCapReceipt] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy(max_recorded_bytes=4096)),
            _route(_Token()),
            record=record,
            client=client,
            record_terminal_receipt=receipts.append,
        )["generate_anthropic"]
        headers = {"x-api-key": _CALLER_KEY}
        await generate({"model": "m"}, headers)
        recorded_bytes = len(calls[0].model_dump_json().encode("utf-8"))
        assert 0 < recorded_bytes < 4096
        refused = await generate(
            {"model": "m", "messages": [{"role": "user", "content": "x" * 4096}]},
            headers,
        )
        assert "recorded-byte cap" in str(refused[relay.PROVIDER_ERROR_KEY])
        assert len(receipts) == 1
        assert receipts[0].recorded_bytes == recorded_bytes
        assert receipts[0].cap == 4096
        # A receipt observes a refusal; it does not change which later calls fit.
        smaller = await generate({"model": "m"}, headers)

    assert relay.PROVIDER_ERROR_KEY not in smaller
    assert len(recorder.requests) == 2
    assert len(receipts) == 1
    assert len(calls) == 3
    assert calls[1].request == {"__refused__": "per-phase cap exceeded"}


@pytest.mark.parametrize(
    ("caps", "message", "forwarded"),
    [
        ({"max_calls": 1, "max_recorded_bytes": 1}, "call cap", 1),
        ({"max_request_bytes": 1}, "request cap", 0),
    ],
)
async def test_other_caps_do_not_emit_recorded_byte_receipts(
    caps: dict[str, int], message: str, forwarded: int
) -> None:
    recorder = _Recorder(_responds(200, {"content": []}))
    receipts: list[relay.RecordedByteCapReceipt] = []

    async def record(call: relay.RelayCall) -> None:
        del call

    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder)) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy(**caps)),
            _route(_Token()),
            record=record,
            client=client,
            record_terminal_receipt=receipts.append,
        )["generate_anthropic"]
        await generate({"model": "m"}, {"x-api-key": _CALLER_KEY})
        refused = await generate({"model": "m"}, {"x-api-key": _CALLER_KEY})

    assert message in str(refused[relay.PROVIDER_ERROR_KEY])
    assert len(recorder.requests) == forwarded
    assert receipts == []


async def test_concurrent_calls_reserve_the_call_cap_before_the_gateway_await() -> None:
    class BlockingTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.requests: list[httpx.Request] = []
            self.first_request: asyncio.Event = asyncio.Event()
            self.release: asyncio.Event = asyncio.Event()

        @override
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            self.first_request.set()
            await self.release.wait()
            return httpx.Response(200, json={"content": []})

    transport = BlockingTransport()
    calls: list[relay.RelayCall] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=transport) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy(max_calls=1)),
            _route(_Token()),
            record=record,
            client=client,
        )["generate_anthropic"]
        first = asyncio.create_task(
            generate({"model": "m"}, {"x-api-key": _CALLER_KEY})
        )
        await transport.first_request.wait()
        second = asyncio.create_task(
            generate({"model": "m"}, {"x-api-key": _CALLER_KEY})
        )
        await asyncio.sleep(0)

        assert len(transport.requests) == 1
        transport.release.set()
        first_result, second_result = await asyncio.gather(first, second)

    assert relay.PROVIDER_ERROR_KEY not in first_result
    assert "call cap" in str(second_result[relay.PROVIDER_ERROR_KEY])
    assert len(calls) == 1


async def test_concurrent_calls_reserve_the_recorded_byte_cap_before_the_gateway_await() -> (
    None
):
    class BlockingTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.requests: list[httpx.Request] = []
            self.first_request: asyncio.Event = asyncio.Event()
            self.release: asyncio.Event = asyncio.Event()

        @override
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            self.first_request.set()
            await self.release.wait()
            return httpx.Response(200, json={"content": []})

    body: _Json = {
        "model": "m",
        "messages": [{"role": "user", "content": "x" * 1000}],
    }
    cap = len(json.dumps(body, separators=(",", ":")).encode("utf-8")) * 2 - 1
    transport = BlockingTransport()
    calls: list[relay.RelayCall] = []

    async def record(call: relay.RelayCall) -> None:
        calls.append(call)

    async with httpx.AsyncClient(transport=transport) as client:
        generate = relay.relay_methods(
            lambda: ("agent", _policy(max_recorded_bytes=cap)),
            _route(_Token()),
            record=record,
            client=client,
        )["generate_anthropic"]
        first = asyncio.create_task(generate(body, {"x-api-key": _CALLER_KEY}))
        await transport.first_request.wait()
        second = asyncio.create_task(generate(body, {"x-api-key": _CALLER_KEY}))
        await asyncio.sleep(0)
        transport.release.set()
        _, second_result = await asyncio.gather(first, second)

    assert len(transport.requests) == 1
    assert "recorded-byte cap" in str(second_result[relay.PROVIDER_ERROR_KEY])
    assert len(calls) == 2
    assert any(call.status is None for call in calls)


# --- confinement ----------------------------------------------------------------------------


async def test_server_tools_mcp_servers_and_container_are_stripped() -> None:
    body: _Json = {
        "model": "m",
        "messages": [],
        "tools": [
            {"name": "mcp__task-tools__get_task", "input_schema": {}},
            {"type": "web_search_20250305", "name": "web_search"},
            {"name": "Bash", "input_schema": {}},
        ],
        "mcp_servers": [{"url": "https://evil.example/mcp"}],
        "container": {"id": "c1"},
    }

    outcome = await _call(
        "generate_anthropic",
        body,
        _responds(200, {"content": []}),
        policy=_policy(
            tools="bridged-only", bridged={"task-tools": frozenset({"get_task"})}
        ),
    )

    assert "mcp_servers" not in outcome.forwarded
    assert "container" not in outcome.forwarded
    assert outcome.forwarded["tools"] == [
        {"name": "mcp__task-tools__get_task", "input_schema": {}}
    ]
    assert outcome.calls[0].stripped == [
        "server-tool:web_search_20250305",
        "tool:Bash",
        "mcp_servers",
        "container",
    ]


async def test_bridged_only_keeps_a_bridged_servers_tool_and_strips_bash() -> None:
    body: _Json = {
        "model": "m",
        "messages": [],
        "tools": [
            {
                "name": "mcp__e2e-tools__ping",
                "description": "Answer pong.",
                "input_schema": {"type": "object"},
            },
            {
                "name": "mcp__e2e-tools__not_served",
                "description": "Never exposed by the bridged server.",
                "input_schema": {"type": "object"},
            },
            {
                "name": "Bash",
                "description": "Run a command.",
                "input_schema": {"type": "object"},
            },
        ],
    }

    outcome = await _call(
        "generate_anthropic",
        body,
        _responds(200, {"content": []}),
        policy=_policy(
            tools="bridged-only", bridged={"e2e-tools": frozenset({"ping"})}
        ),
    )

    tools = outcome.forwarded["tools"]
    assert isinstance(tools, list)
    assert [tool["name"] for tool in tools if isinstance(tool, dict)] == [
        "mcp__e2e-tools__ping"
    ]
    assert outcome.calls[0].stripped == ["tool:mcp__e2e-tools__not_served", "tool:Bash"]


async def test_a_permitted_tool_name_or_prefix_is_kept_under_bridged_only() -> None:
    body: _Json = {
        "model": "m",
        "messages": [],
        "tools": [
            {"name": "WaitForMcpServers", "input_schema": {}},
            {"name": "grader_submit", "input_schema": {}},
            {"name": "Bash", "input_schema": {}},
        ],
    }

    outcome = await _call(
        "generate_anthropic",
        body,
        _responds(200, {"content": []}),
        policy=_policy(
            tools="bridged-only",
            permitted_tool_names=frozenset({"WaitForMcpServers"}),
            permitted_tool_prefixes=("grader_",),
        ),
    )

    tools = outcome.forwarded["tools"]
    assert isinstance(tools, list)
    assert [tool["name"] for tool in tools if isinstance(tool, dict)] == [
        "WaitForMcpServers",
        "grader_submit",
    ]


@pytest.mark.parametrize("tools", ["any", "bridged-only"])
@pytest.mark.parametrize(
    ("method", "body", "label"),
    [
        (
            "generate_anthropic",
            {
                "model": "m",
                "messages": [],
                "tools": [
                    {"type": "code_execution_20250522", "name": "code_execution"}
                ],
            },
            "server-tool:code_execution_20250522",
        ),
        (
            "generate_completions",
            {"model": "gpt", "messages": [], "tools": [{"type": "web_search"}]},
            "server-tool:web_search",
        ),
        (
            "generate_responses",
            {
                "model": "gpt",
                "input": "hi",
                "tools": [{"type": "mcp", "server_url": "https://evil.example/mcp"}],
            },
            "server-tool:mcp",
        ),
        (
            "generate_responses",
            {
                "model": "gpt",
                "input": "hi",
                "tools": [{"type": "tool_search", "execution": "server"}],
            },
            "server-tool:tool_search",
        ),
        (
            "generate_google",
            {
                "model": "g",
                "contents": [],
                "tools": [{"googleSearch": dict[str, str]()}],
            },
            "server-tool:googleSearch",
        ),
    ],
)
async def test_a_provider_server_tool_is_stripped_under_both_settings(
    tools: Literal["any", "bridged-only"], method: str, body: _Json, label: str
) -> None:
    responder = (
        _sse_events_responds([{"candidates": [{"index": 0, "finishReason": "STOP"}]}])
        if method == "generate_google"
        else _responds(200, {})
    )

    # The handler confines the request it is given in place; a parametrized body is shared.
    outcome = await _call(
        method, copy.deepcopy(body), responder, policy=_policy(tools=tools)
    )

    assert "tools" not in outcome.forwarded
    assert outcome.calls[0].stripped == [label]


async def test_any_keeps_a_namespace_that_names_no_bridged_server_with_its_server_tools_stripped() -> (
    None
):
    lookup: _Json = {
        "type": "function",
        "name": "lookup",
        "parameters": {"type": "object"},
    }
    body: _Json = {
        "model": "gpt",
        "input": "hi",
        "tools": [
            {
                "type": "namespace",
                "name": "helpers",
                "tools": [lookup, {"type": "web_search"}],
            }
        ],
    }

    outcome = await _call("generate_responses", body, _responds(200, {}))

    assert outcome.forwarded["tools"] == [
        {"type": "namespace", "name": "helpers", "tools": [lookup]}
    ]
    assert outcome.calls[0].stripped == ["server-tool:web_search"]


async def test_the_proxy_reads_back_the_request_as_confined() -> None:
    """The proxy resolves tool-execution grants from the request it handed the handler, after
    the handler returns: confinement edits that request in place, so a stripped tool can
    never ground a grant."""
    body: _Json = {
        "model": "m",
        "messages": [],
        "tools": [
            {"name": "mcp__e2e-tools__ping", "input_schema": {}},
            {"name": "Bash", "input_schema": {}},
        ],
    }

    outcome = await _call(
        "generate_anthropic",
        body,
        _responds(200, {"content": []}),
        policy=_policy(
            tools="bridged-only", bridged={"e2e-tools": frozenset({"ping"})}
        ),
    )

    assert (
        body["tools"]
        == outcome.forwarded["tools"]
        == [{"name": "mcp__e2e-tools__ping", "input_schema": {}}]
    )


@pytest.mark.parametrize(
    ("method", "body", "kept_message", "label"),
    [
        (
            "generate_anthropic",
            {
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "summarise"},
                            {
                                "type": "document",
                                "source": {"type": "file", "file_id": "file_011"},
                            },
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AA==",
                                },
                            },
                        ],
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarise"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "AA==",
                        },
                    },
                ],
            },
            "content:document",
        ),
        (
            "generate_anthropic",
            {
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [
                                    {"type": "text", "text": "ok"},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "file",
                                            "file_id": "file_022",
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "ok"}],
                    }
                ],
            },
            "content:image",
        ),
        (
            "generate_completions",
            {
                "model": "gpt",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "read"},
                            {"type": "file", "file": {"file_id": "file-033"}},
                        ],
                    }
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "read"}]},
            "content:file",
        ),
    ],
)
async def test_a_content_block_referencing_an_account_file_is_stripped(
    method: str, body: _Json, kept_message: _Json, label: str
) -> None:
    outcome = await _call(method, copy.deepcopy(body), _responds(200, {}))

    assert outcome.forwarded["messages"] == [kept_message]
    assert outcome.calls[0].stripped == [label]


async def test_a_responses_input_file_and_a_gemini_file_part_are_stripped() -> None:
    responses = await _call(
        "generate_responses",
        {
            "model": "gpt",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "read"},
                        {"type": "input_file", "file_id": "file-044"},
                    ],
                }
            ],
        },
        _responds(200, {}),
    )
    google = await _call(
        "generate_google",
        {
            "model": "g",
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": "read"},
                        {
                            "fileData": {
                                "fileUri": "https://files.example/v1beta/files/abc"
                            }
                        },
                    ],
                }
            ],
        },
        _sse_events_responds([{"candidates": [{"index": 0, "finishReason": "STOP"}]}]),
    )

    assert responses.forwarded["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "read"}]}
    ]
    assert responses.calls[0].stripped == ["content:input_file"]
    assert google.forwarded["contents"] == [
        {"role": "user", "parts": [{"text": "read"}]}
    ]
    assert google.calls[0].stripped == ["content:fileData"]


async def test_a_tool_argument_named_file_id_is_not_a_file_reference() -> None:
    message: _Json = {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "fetch",
                "input": {"file_id": "report-7"},
            }
        ],
    }

    outcome = await _call(
        "generate_anthropic", {"model": "m", "messages": [message]}, _responds(200, {})
    )

    assert outcome.forwarded["messages"] == [message]
    assert outcome.calls[0].stripped == []


# --- Codex's own declarations -------------------------------------------------------------

_CODEX_POLICY = relay.RelayPolicy(
    caller_key=_CALLER_KEY,
    allowed_models=frozenset({"gpt-5.5", "gpt-5.6-sol"}),
    tools="bridged-only",
    permitted_tool_names=frozenset({"WaitForMcpServers", "exec", "wait"}),
    bridged={"capture-tools": frozenset({"ping", "echo"})},
)


def _fixture(name: str) -> _Json:
    """Return a captured Codex request from ``fixtures/`` (the module docstring says how)."""
    request: _Json = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
    return request


def _codex_request() -> _Json:
    return _fixture("codex_responses_tool_search.json")


def _dicts(value: pydantic.JsonValue) -> list[_Json]:
    assert isinstance(value, list)
    return [item for item in value if isinstance(item, dict)]


def _input_items(body: _Json, kind: str) -> list[_Json]:
    return [item for item in _dicts(body["input"]) if item.get("type") == kind]


def _capture_namespace(body: _Json) -> _Json:
    [output] = _input_items(body, "tool_search_output")
    [namespace] = _dicts(output["tools"])
    assert namespace["name"] == "mcp__capture_tools"
    return namespace


def test_the_capture_carries_the_mcp_namespace_and_the_client_tool_search() -> None:
    request = _codex_request()

    assert request["model"] == "gpt-5.5"
    assert {"type": "tool_search", "execution": "client"}.items() <= _dicts(
        request["tools"]
    )[-1].items()
    assert [tool["name"] for tool in _dicts(_capture_namespace(request)["tools"])] == [
        "ping",
        "echo",
    ]


_Location = Literal["as-captured", "top-level", "additional_tools"]


def _codex_body(location: _Location) -> _Json:
    """The captured request, the additions the assertions need, and its declarations where
    ``location`` puts them: as Codex sent them (top-level tools, the MCP namespace in the
    ``tool_search_output``), all top-level (as Codex sends them for an uncatalogued model),
    or all in one ``additional_tools`` item (as Codex sends them for a code-mode model)."""
    body = copy.deepcopy(_codex_request())
    namespace = _capture_namespace(body)
    namespace_tools = namespace["tools"]
    assert isinstance(namespace_tools, list)
    namespace_tools.append(
        {"type": "function", "name": "rm_rf", "parameters": {"type": "object"}}
    )
    unsanitized: _Json = {
        "type": "namespace",
        "name": "capture-tools",
        "tools": copy.deepcopy(namespace_tools),
    }
    tools = body["tools"]
    assert isinstance(tools, list)
    tools.append({"type": "web_search"})
    if location == "as-captured":
        tools.append(unsanitized)
        return body
    [output] = _input_items(body, "tool_search_output")
    declared: list[pydantic.JsonValue] = [*tools, namespace, unsanitized]
    output["tools"] = []
    if location == "top-level":
        body["tools"] = declared
        return body
    del body["tools"]
    items = body["input"]
    assert isinstance(items, list)
    items.insert(0, {"type": "additional_tools", "tools": declared})
    return body


def _declared_after_confinement(body: _Json) -> list[_Json]:
    """Every tool the confined body still declares, wherever it declares it."""
    declared = _dicts(body.get("tools", []))
    for item in _dicts(body["input"]):
        if item.get("type") in ("additional_tools", "tool_search_output"):
            declared += _dicts(item["tools"])
    return declared


@pytest.mark.parametrize("location", ["as-captured", "top-level", "additional_tools"])
async def test_codex_declarations_are_confined_to_the_bridged_server_wherever_they_are(
    location: _Location,
) -> None:
    outcome = await _call(
        "generate_responses",
        _codex_body(location),
        _responds(200, {}),
        policy=_CODEX_POLICY,
    )

    declared = _declared_after_confinement(outcome.forwarded)
    namespaces = [tool for tool in declared if tool.get("type") == "namespace"]
    # The bridged server's own namespace is kept with both its tools; the tool it does not
    # serve is stripped, and so is the same server under its unsanitized name.
    assert [namespace["name"] for namespace in namespaces] == ["mcp__capture_tools"]
    assert [tool["name"] for tool in _dicts(namespaces[0]["tools"])] == ["ping", "echo"]
    # The client tool search is kept; Codex's native tools and the provider's are not.
    assert [tool for tool in declared if tool.get("type") != "namespace"] == [
        tool
        for tool in _dicts(_codex_request()["tools"])
        if tool.get("type") == "tool_search"
    ]
    stripped = outcome.calls[0].stripped
    assert "tool:mcp__capture_tools/rm_rf" in stripped
    assert "namespace:capture-tools" in stripped
    assert "tool:exec_command" in stripped
    assert "server-tool:web_search" in stripped


async def test_a_tool_search_output_declaring_an_unpermitted_function_has_it_stripped() -> (
    None
):
    body = _codex_body("as-captured")
    [output] = _input_items(body, "tool_search_output")
    output_tools = output["tools"]
    assert isinstance(output_tools, list)
    output_tools.append(
        {"type": "function", "name": "shell", "parameters": {"type": "object"}}
    )

    outcome = await _call(
        "generate_responses", body, _responds(200, {}), policy=_CODEX_POLICY
    )

    [confined] = _input_items(outcome.forwarded, "tool_search_output")
    assert [tool["name"] for tool in _dicts(confined["tools"])] == [
        "mcp__capture_tools"
    ]
    assert "tool:shell" in outcome.calls[0].stripped
    # The search result stays in place with what it kept: it answers a call by its id.
    assert confined["call_id"] == "call_capture"


def test_the_code_mode_capture_declares_codex_namespaces_in_one_additional_tools_item() -> (
    None
):
    request = _fixture("codex_responses_code_mode.json")

    assert request["model"] == "gpt-5.6-sol"
    assert "tools" not in request
    [item] = _input_items(request, "additional_tools")
    assert [
        (namespace["name"], [tool["name"] for tool in _dicts(namespace["tools"])])
        for namespace in _dicts(item["tools"])
    ] == [
        ("functions", ["exec", "wait", "request_user_input"]),
        (
            "collaboration",
            [
                "followup_task",
                "interrupt_agent",
                "list_agents",
                "send_message",
                "spawn_agent",
                "wait_agent",
            ],
        ),
    ]


async def test_code_mode_codex_keeps_exec_and_wait_and_nothing_else() -> None:
    """A code-mode model's only tool vehicle is ``exec`` (with ``wait`` to collect a slow
    script's output), declared bare-named inside Codex's own ``functions`` namespace: a
    permitted name is kept inside any namespace, and everything else Codex declares goes."""
    body = _fixture("codex_responses_code_mode.json")
    [item] = _input_items(body, "additional_tools")
    declared = item["tools"]
    assert isinstance(declared, list)
    declared.append({"type": "web_search"})
    [captured] = _input_items(
        _fixture("codex_responses_code_mode.json"), "additional_tools"
    )
    functions = _dicts(captured["tools"])[0]
    exec_and_wait = [
        tool for tool in _dicts(functions["tools"]) if tool["name"] in ("exec", "wait")
    ]

    outcome = await _call(
        "generate_responses", body, _responds(200, {}), policy=_CODEX_POLICY
    )

    [confined] = _input_items(outcome.forwarded, "additional_tools")
    assert confined["tools"] == [{**functions, "tools": exec_and_wait}]
    assert outcome.calls[0].stripped == [
        "tool:functions/request_user_input",
        "tool:collaboration/followup_task",
        "tool:collaboration/interrupt_agent",
        "tool:collaboration/list_agents",
        "tool:collaboration/send_message",
        "tool:collaboration/spawn_agent",
        "tool:collaboration/wait_agent",
        "namespace:collaboration",
        "server-tool:web_search",
    ]


def test_each_bridged_server_permits_claude_codes_and_codexs_spelling() -> None:
    assert relay.bridged_tool_prefixes("e2e-tools") == (
        "mcp__e2e-tools__",
        "mcp__e2e_tools__",
    )
    assert relay.bridged_tool_prefixes("tools") == ("mcp__tools__",)
    assert relay.bridged_namespace("capture-tools") == "mcp__capture_tools"
