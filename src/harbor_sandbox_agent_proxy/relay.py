"""The host-side model-request forwarder for a Harbor trial's in-sandbox model proxy.

Inspect's in-sandbox model proxy (``inspect_ai.agent.sandbox_model_proxy``) serves the
provider REST APIs on ``localhost:<port>`` inside the sandbox and passes each model
request to a host-side method table. ``relay_methods`` builds that table's four
``generate_*`` handlers. Each handler authenticates the caller, confines the request to
the phase's tool surface, asks its injected ``Upstream`` for the destination and host
credentials, returns the provider's response body, and hands one ``RelayCall`` per call
to the caller's ``record`` callback. There is no Inspect ``Model`` and no eval loop: the
agent's calls and the verifier's calls alike go through this one raw forwarder. An
injected event sink receives the resulting records.

Trust boundary: the proxy listens on loopback inside the sandbox, which every uid in the
sandbox can reach, so the sandbox client is NOT trusted. A caller is admitted only when it
presents the current phase's own minted key (``RelayPolicy.caller_key``), compared in
constant time; a mismatch is refused with a provider-shaped error, never forwarded, and
recorded as a refused call (``authenticated`` false) that no reader takes for a model
call. The caller's key is the only credential in the sandbox: the launch token never
leaves the runner, and neither key enters a record (``RelayCall.headers`` are the upstream
headers without their auth header).

Confinement: before forwarding, the request is confined to the phase's permitted tool
surface (``RelayPolicy``), by one rule applied at every place a request declares tools:
the ``tools`` of Anthropic Messages, Chat Completions and Gemini requests, and a Responses
request's top-level ``tools``, the ``tools`` of each ``additional_tools`` input item and
the ``tools`` of each ``tool_search_output`` input item. Provider server tools (web search,
web fetch, code execution, computer, bash, text editor, memory, file search, image
generation, remote MCP and every other tool the provider runs) are always stripped, inside
a Responses ``namespace`` too, and so are ``mcp_servers``, ``container`` and content blocks
that reference an account resource (a ``file_id``, a ``source`` of type ``file``, a Gemini
``fileData`` part), whatever the phase allows. Client tools are a function or custom tool,
a Responses ``namespace`` (a client container of function tools) and a client-executed
``{"type": "tool_search", "execution": "client"}``. Under ``tools="any"`` every client
tool is kept. Under ``tools="bridged-only"`` a function or custom tool is kept only when
its name is permitted by name or by prefix, where each bridged MCP server ``s`` permits
two prefixes (``bridged_tool_prefixes``): Claude Code's ``mcp__<s>__`` and Codex's
``mcp__<sanitized s>__``. Inside any namespace, ``"bridged-only"`` keeps a tool only when
the namespace is a bridged server's own (``bridged_namespace``) and that server serves it,
or when its bare name is permitted by name (code-mode Codex declares ``exec`` and ``wait``
in its ``functions`` namespace); a namespace left with no tool is stripped. The client
``tool_search`` is kept under both settings. Only an allowed ``anthropic-beta`` passes
when the phase names an allowlist (``RelayPolicy.allowed_betas``); with none, the header
is forwarded as the client sent it. The model is pinned to the launch's declared set
(``RelayPolicy.allowed_models``, which every policy names: there is no unpinned relay). A
wire model prefixed with the endpoint's own provider (``anthropic/`` on
``generate_anthropic``) is forwarded under its bare name; any other prefix is refused.
Whatever confinement removed is recorded on the call (``RelayCall.stripped``). Per-phase
caps bound a runaway or hostile loop's request bytes, call count and recorded bytes.

Division of labour with the proxy: ``sandbox_model_proxy`` owns ``list_tools``/
``call_tool`` from its own ``bridged_tools`` and mints each tool-execution grant by parsing
the tool calls out of the responses these handlers return, matching each against the
tools the request declared, so this module ships ONLY the four ``generate_*`` handlers.
A handler confines and normalizes the request it is given in place: the proxy reads that
same request back to resolve grants, so it resolves them against the tools the model was
actually offered, never ones confinement removed. A handler answers a refusal or a gateway failure with
``{PROVIDER_ERROR_KEY: {...}}``, which the proxy turns into a provider-dialect error
response, so a model API error never ends the trial. Conditions that mean the runner
itself is broken (no launch token, a ``record`` callback that fails, a provider SDK
missing from the runner's venv) raise out of the handler instead. The proxy answers the
client with a provider error for those too (logging it), so the handlers' owner must make
a failed ``record`` fatal itself rather than rely on the raise reaching the trial.

Send as written: the body is forwarded as the sandbox client sent it, with only the
normalizations the proxy's own request edits force, the model prefix and the confinement
described above. ``generate_completions`` drops the ``parallel_tool_calls`` the proxy sets
when the request names no tools (OpenAI rejects it there). ``generate_google`` drops the
``model`` the proxy injects from the URL path (a Gemini request carries its model in the
URL, not the body). Key order and every other field are preserved.

Streaming: ``stream``/``stream_options`` are forwarded exactly as the agent's own request
sets them, so a model call that asks for a stream gets one on the upstream leg and a long
call never idles on one unstreamed HTTP response.
``generate_google`` is never told whether the sandboxed client itself called
``generateContent`` or ``streamGenerateContent`` (the proxy keeps that distinction to
itself when replaying the result), so it streams upstream unconditionally. Whichever
handler streams reads the upstream SSE to completion and assembles the complete response
object the proxy's contract requires (the handler returns one complete response either
way; the proxy builds its own replay stream from it). Assembly prefers each provider's own
SDK accumulator over hand-written merging (Anthropic's
``anthropic.lib.streaming._messages.accumulate_event``, OpenAI's
``ChatCompletionStreamState``) wherever one exists, so the assembled shape tracks the
SDK's own fidelity; no SDK accumulator exists for a Responses terminal snapshot or for
Gemini's streamed ``GenerateContentResponse``, so those two are hand-written. A
mid-stream provider error event, or a stream that ends without reaching its provider's
terminal marker, becomes the same provider-error payload a non-streaming call's failure
would (``_StreamAssemblyError``); the call's ``status`` can therefore differ from the HTTP
status the initial response carried (a 200 connection whose stream ends in a provider
error event records that error's own status, e.g. 529).

Credentials are resolved fresh per call by ``Upstream``, never copied to the sandbox or
captured when the trial begins. A 401 from that upstream remains a provider error and is
not retried.

Attempts and answers: a transient failure is retried until the call has made
``RelayPolicy.max_attempts`` attempts in all (4 by default; 1 gives the caller every
answer, a retryable one too). Under ``RelayPolicy.usage_detail``, a 502 or 504 the
relay makes of a transport failure records that failure's class
(``RelayCall.transport_failure``), each call whose host route names the declared model
it matched records it (``RelayCall.caller_model``; ``default_route`` names none), and
each answer records the upstream's id for it (``RelayCall.response_id``): a Messages
stream's ``message_start`` id, kept when the stream ends in an error event, fails to
assemble or meets a transport error after it opened, else a 2xx answer's own ``id``.
Under it too, such a failed Messages stream's record keeps, beside its error, what the
stream last reported before it failed: its prompt's input and cache counts and the stop
it named, never an output count, which no failed stream makes final (``RelayCall``).
Each forwarded call records the response headers of its final answer that
``RelayPolicy.recorded_response_headers`` names (``RelayCall.response_headers``), a
transport failure's too when the error came after its response opened, streamed or
not; when those name ``retry-after``, the message of an error answer that carried one
ends with ``(retry-after: "<value>")``, the value as a JSON string. A transport
failure's error message has no such suffix, and its retry wait ignores any
``retry-after`` on the cut response.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import enum
import json
import re
import secrets
import time
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol

import anyio
import httpx
import pydantic

from ._inspect_compat import PROVIDER_ERROR_KEY
from .budget import (
    RULE,
    Attempt,
    BudgetRefused,
    Plan,
    TrialBudget,
    encode_refusal_code,
)
from .budget_shadow import ShadowBudget, ShadowObservation
from .budget_usage import Measurement, UsageMeter
from .routing import ModelCall, RequestDialect, RouteCall, RouteRefused, endpoint_url

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

__all__ = [
    "DEFAULT_ANTHROPIC_VERSION",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_CALLS",
    "DEFAULT_MAX_RECORDED_BYTES",
    "DEFAULT_MAX_REQUEST_BYTES",
    "GATEWAY_TIMEOUT",
    "PROVIDER_ERROR_KEY",
    "GenerateMethod",
    "PolicyGetter",
    "RecordCall",
    "RecordedByteCapReceipt",
    "RelayCall",
    "RelayPhase",
    "RelayPolicy",
    "TransportFailure",
    "bridged_namespace",
    "bridged_tool_prefixes",
    "mint_caller_key",
    "relay_methods",
]

# An upstream response body, validated where it is parsed (the HTTP-boundary rule).
_JSON_VALUE: Final[pydantic.TypeAdapter[pydantic.JsonValue]] = pydantic.TypeAdapter(
    pydantic.JsonValue
)

# The Anthropic API version header sent when the sandbox client's request carried none.
DEFAULT_ANTHROPIC_VERSION: Final = "2023-06-01"

# Auth header names, lowercased, that carry a token and must never reach a record.
_AUTH_HEADER_NAMES: Final = frozenset({"x-api-key", "authorization", "x-goog-api-key"})

# One gateway call is one whole model turn, which a long generation can stretch to
# minutes. The timeout the owner of the handlers' ``httpx.AsyncClient`` builds it with.
GATEWAY_TIMEOUT: Final = httpx.Timeout(900.0, connect=30.0)


# What Codex does to an MCP server's name to form its tools' namespace: every character
# outside [A-Za-z0-9_] becomes `_`.
_CODEX_UNSAFE_NAME_CHARS: Final = re.compile(r"[^A-Za-z0-9_]")

# Retry policy: a transient gateway/provider failure is retried a few times with capped
# exponential backoff, honouring an upstream ``retry-after``.
_RETRY_STATUSES: Final = frozenset({408, 409, 429})
# The attempts one call makes in all when its policy names no other number.
DEFAULT_MAX_ATTEMPTS: Final = 4
_BASE_BACKOFF_SEC: Final = 1.0
_MAX_BACKOFF_SEC: Final = 20.0
_MAX_RETRY_AFTER_SEC: Final = 60.0

# Per-phase caps. Each is sized well above a real two-hour coding-agent run and bounds a
# runaway or hostile loop on a shared runner pod, where many trials share one memory, one
# disk and one gateway budget.
# - A single request body serialized to JSON. A coding agent resends its whole
#   conversation each turn; a full 200k-token context is on the order of a few MB, so
#   32 MiB is several times the largest real request.
DEFAULT_MAX_REQUEST_BYTES: Final = 32 * 1024 * 1024
# - The number of model calls in a phase. A long agent phase makes at most low thousands
#   of calls; 10,000 is well above any real run and stops an unbounded forging loop.
DEFAULT_MAX_CALLS: Final = 10_000
# - The bytes of the calls recorded in a phase (each call's JSON). With per-turn
#   full-context resend a long run records on the order of hundreds of MB; 2 GiB clears a
#   real run while bounding a loop that would fill the runner's memory and the log.
DEFAULT_MAX_RECORDED_BYTES: Final = 2 * 1024 * 1024 * 1024


type _BodyNormalizer = Callable[[dict[str, pydantic.JsonValue]], None]
type _StreamAssembler = Callable[
    [list[dict[str, pydantic.JsonValue]]], dict[str, pydantic.JsonValue]
]
type RelayPhase = Literal["agent", "verifier"]
# The class of the transport failure a relay-made 502 or 504 stands for:
# ``connect_failure`` when no connection to the upstream was made, so the request was
# never sent (httpx's ``ConnectError``, ``ConnectTimeout`` and ``PoolTimeout``);
# ``read_timeout`` when the request was sent and one read of the answer, its first byte
# or a later stream chunk, waited past the read timeout (``ReadTimeout``); ``other`` for
# any other transport error.
type TransportFailure = Literal["connect_failure", "read_timeout", "other"]


class _Provider(enum.StrEnum):
    """The provider dialect one ``generate_*`` method forwards."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GOOGLE = "google"

    @property
    def dialect(self) -> RequestDialect:
        match self:
            case _Provider.ANTHROPIC:
                return RequestDialect.MESSAGES
            case _Provider.OPENAI:
                return RequestDialect.CHAT_COMPLETIONS
            case _Provider.GOOGLE:
                return RequestDialect.GEMINI


class _RejectedRequest(Exception):
    """A request the relay refuses before forwarding it, with a provider-error message."""

    def __init__(self, message: str, *, stripped: list[str] | None = None) -> None:
        super().__init__(message)
        self.message: str = message
        self.stripped: list[str] = stripped or []


class _StreamAssemblyError(Exception):
    """A streamed response could not be assembled into the provider's complete shape.

    Raised for a mid-stream provider error event (Anthropic's and Google's own ``error``
    event or raw error line, an OpenAI chat-completions ``error`` chunk, a Responses
    ``error``/``response.failed`` with no usable response), a stream that ends without
    reaching its provider's terminal marker (``message_stop`` for Anthropic, a
    ``finish_reason`` on every choice for Chat Completions, a terminal ``response.*``
    event for Responses, a ``finishReason`` on every candidate or a blocked
    ``promptFeedback`` for Google), or a malformed event an assembler or its SDK
    accumulator could not merge (a non-JSON SSE payload, an out-of-range content-block
    index, tool-call-argument JSON that never parses). Model output is
    attacker-influenced through injected content, so a malformed stream is treated as a
    provider failure to retry, never silently dropped or partially assembled.
    ``status``/``body`` feed the same retry decision and recorded call a non-streaming
    provider error's status/body would.
    """

    def __init__(self, status: int, body: dict[str, pydantic.JsonValue]) -> None:
        super().__init__(body)
        self.status: int = status
        self.body: dict[str, pydantic.JsonValue] = body


def mint_caller_key() -> str:
    """A fresh per-trial, per-phase credential for the in-sandbox client.

    Handed to the sandbox client through the phase's client environment and nowhere else;
    the relay admits only a caller that presents it.
    """
    return secrets.token_urlsafe(32)


def _model_name_for_endpoint(model: str, provider: _Provider) -> str:
    """Return an endpoint's bare model name or reject a mismatched provider prefix."""
    prefix, separator, bare = model.partition("/")
    if not separator:
        return model
    if prefix != provider.value:
        raise _RejectedRequest(
            f"model {model!r} is not one the launch declared for the {provider.value} endpoint"
        )
    return bare


def _declared_model_name(model: str, provider: _Provider) -> str | None:
    """Return a declaration's model name when it belongs to ``provider``."""
    prefix, separator, bare = model.partition("/")
    if not separator:
        return model
    return bare if prefix == provider.value else None


def bridged_namespace(server: str) -> str:
    """The Responses ``namespace`` Codex declares an MCP server ``server``'s tools in.

    ``mcp__`` plus the server name with every character outside ``[A-Za-z0-9_]``
    replaced by ``_`` (``e2e-tools`` becomes ``mcp__e2e_tools``).
    """
    return "mcp__" + _CODEX_UNSAFE_NAME_CHARS.sub("_", server)


def bridged_tool_prefixes(server: str) -> tuple[str, ...]:
    """The tool-name prefixes a bridged MCP server ``server`` permits.

    Claude Code names a server's tools ``mcp__<server>__<tool>`` with the name unchanged;
    Codex's tool-search spelling is ``<bridged_namespace(server)>__<tool>``. One prefix
    when the two agree.
    """
    return tuple(dict.fromkeys((f"mcp__{server}__", f"{bridged_namespace(server)}__")))


def _no_bridged_servers() -> Mapping[str, frozenset[str]]:
    return {}


@dataclasses.dataclass(frozen=True)
class RelayPolicy:
    """What one phase's relay admits and forwards.

    Attributes:
        caller_key: The one credential the in-sandbox client presents; a call that does
            not present it (constant-time compared) is refused and never forwarded.
        allowed_models: The models the phase may call, as the launch declared them.
            Required: a request whose model is not one of them, compared as gateway names
            (``gateway_model_name``) and named on the wire as a gateway name (after the
            endpoint's own provider prefix is removed), is refused before forwarding.
            There is no unpinned policy.
        tools: ``"any"`` keeps every client tool a request declares; ``"bridged-only"``
            keeps a function or custom tool only when ``permits_tool`` admits its name, and
            inside a namespace only when ``permits_namespaced_tool`` does. Provider server
            tools are stripped under both.
        permitted_tool_names: Exact tool names ``"bridged-only"`` keeps, declared on their
            own or inside any namespace.
        permitted_tool_prefixes: Tool-name prefixes ``"bridged-only"`` keeps, beside the
            two each bridged server permits (``bridged_tool_prefixes``).
        bridged: Each bridged MCP server's name to the tools it serves (after its
            excluded tools are removed): the namespace rule's inner allowlist and the
            source of the bridged prefixes.
        allowed_betas: ``anthropic-beta`` values passed through; any other value is
            dropped and recorded. ``None`` forwards the client's header as it sent it.
        max_request_bytes / max_calls / max_recorded_bytes: Per-phase resource caps.
        max_attempts: The upstream attempts one call makes in all; 1 retries nothing.
        recorded_response_headers: Response header names, compared case-insensitively,
            that each forwarded call records from its final answer. Naming
            ``retry-after`` also ends an error answer's message with its retry-after.
        usage_detail: Whether each call records ``caller_model``,
            ``transport_failure`` and ``response_id``, and a failed Messages stream's
            record keeps what the stream reported beside its error; ``False`` records
            none of them.
    """

    caller_key: str
    allowed_models: frozenset[str]
    tools: Literal["any", "bridged-only"] = "any"
    permitted_tool_names: frozenset[str] = frozenset()
    permitted_tool_prefixes: tuple[str, ...] = ()
    bridged: Mapping[str, frozenset[str]] = dataclasses.field(
        default_factory=_no_bridged_servers
    )
    allowed_betas: frozenset[str] | None = None
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES
    max_calls: int = DEFAULT_MAX_CALLS
    max_recorded_bytes: int = DEFAULT_MAX_RECORDED_BYTES
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    recorded_response_headers: frozenset[str] = frozenset()
    usage_detail: bool = False

    def permits_tool(self, name: str | None) -> bool:
        """Whether a function or custom tool named ``name`` is admitted to the request."""
        if self.tools == "any":
            return True
        if not name:
            return False
        if name in self.permitted_tool_names:
            return True
        for server, served in self.bridged.items():
            for prefix in bridged_tool_prefixes(server):
                if name.startswith(prefix):
                    return name.removeprefix(prefix) in served
        return name.startswith(self.permitted_tool_prefixes)

    def namespace_tools(self, namespace: str | None) -> frozenset[str] | None:
        """The tools of the bridged server whose own namespace ``namespace`` is, else ``None``."""
        if not namespace:
            return None
        for server, served in self.bridged.items():
            if namespace == bridged_namespace(server):
                return served
        return None

    def permits_namespaced_tool(self, namespace: str | None, name: str | None) -> bool:
        """Whether a function or custom tool named ``name`` inside the Responses namespace
        ``namespace`` is admitted.

        Under ``"any"`` every one is. Under ``"bridged-only"``, one the bridged server whose
        own namespace it is serves, or one whose bare name is in ``permitted_tool_names``,
        whatever the namespace (a permitted prefix names a tool by its full name, which a
        namespaced tool does not carry).
        """
        if self.tools == "any":
            return True
        if not name:
            return False
        served = self.namespace_tools(namespace)
        return name in self.permitted_tool_names or (
            served is not None and name in served
        )


@dataclasses.dataclass(frozen=True)
class RecordedByteCapReceipt:
    """Payload-free evidence of a phase's first recorded-byte-cap refusal."""

    phase: RelayPhase
    time: float
    recorded_bytes: int
    cap: int
    kind: Literal["relay_recorded_cap"] = dataclasses.field(
        default="relay_recorded_cap", init=False
    )


def _is_none(value: object) -> bool:
    return value is None


def _is_empty(value: object) -> bool:
    return value == {}


class RelayCall(pydantic.BaseModel):
    """One request/response pair the forwarder exchanged with the gateway, or refused.

    ``phase`` is the trial phase the call came from: the agent's, or the verifier's.
    ``request``/``response`` are the exact provider-dialect bodies (as forwarded and as
    received, or assembled from the received stream). ``headers`` are the upstream request
    headers with the auth header stripped, so a call never carries a token. ``status`` is
    ``None`` when the request never reached the gateway (a refused caller, a
    confinement/cap refusal, or a request the forwarder could not address); a transport
    failure or timeout records the mapped ``502``/``504`` instead. For a streamed call,
    ``status`` can differ from the HTTP status the connection carried: a 200 connection
    whose stream ends in a provider error event or without its terminal marker records
    that failure's own mapped status (``529`` for an Anthropic ``overloaded_error``).
    ``authenticated`` is false for a call whose caller did not present the phase's key.
    ``stripped`` names what confinement removed from the request.

    ``model`` is the name the host's route selected to send upstream (``Route.model``);
    ``caller_model`` is the declared model the route matched (``Route.caller_model``).
    ``response_headers`` are the final answer's headers the policy names
    (``RelayPolicy.recorded_response_headers``), keyed by lowercase name; a call that a
    transport error cuts after its response opened keeps that response's.
    ``transport_failure`` is the class of the transport failure a mapped ``502``/``504``
    stands for. ``response_id`` is the upstream's id for its answer: the id a Messages
    stream's ``message_start`` named, kept when the stream then ends in an error event
    (a gateway's cut, whose body names no id), fails to assemble or meets a transport
    error, else a 2xx answer's ``id``. ``caller_model``, ``transport_failure`` and
    ``response_id`` are recorded only under ``RelayPolicy.usage_detail``, and
    ``caller_model`` only when the host's route sets it. A record leaves each of these
    four out while it holds its default (``exclude_if``), so a call that carries none of
    them serializes without their keys, at no extra cost (the recorded-byte cap and a
    usage line's ``recorded_bytes`` count those bytes).

    Under ``usage_detail`` too, a Messages stream that ends in an error event, fails to
    assemble or meets a transport error keeps in ``response``, beside its error body's
    keys, what it reported before it failed: ``usage`` with the last value it gave for
    each of ``input_tokens``, ``cache_creation_input_tokens`` and
    ``cache_read_input_tokens``, and the last ``stop_reason`` and ``stop_details`` it
    named. A later event that leaves a field out keeps its value, and so does one whose
    ``message``, ``usage`` or ``delta`` is absent or null. One that sends a field as
    null makes it unknown, and one whose ``message``, ``usage`` or ``delta`` is neither
    null nor an object makes unknown each field it would hold; an unknown field is not
    there. Its ``output_tokens`` never is: before ``message_stop`` that count is no
    total, so a reader that finds none keeps the output unknown. The caller's error
    carries the error body alone.
    """

    model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(
        extra="forbid", frozen=True
    )

    phase: RelayPhase
    ts_request: datetime.datetime
    ts_response: datetime.datetime
    method: str
    provider: str
    dialect: RequestDialect
    model: str | None
    status: int | None
    latency_ms: float
    request: pydantic.JsonValue
    response: pydantic.JsonValue
    headers: dict[str, str]
    authenticated: bool = True
    stripped: list[str] = []
    refused: str | None = None
    caller_model: str | None = pydantic.Field(default=None, exclude_if=_is_none)
    response_headers: dict[str, str] = pydantic.Field(
        default_factory=dict, exclude_if=_is_empty
    )
    transport_failure: TransportFailure | None = pydantic.Field(
        default=None, exclude_if=_is_none
    )
    response_id: str | None = pydantic.Field(default=None, exclude_if=_is_none)
    budget: dict[str, pydantic.JsonValue] | None = pydantic.Field(
        default=None, exclude_if=lambda v: v is None
    )


# Receives each call the relay exchanged or refused, as the call completes.
type RecordCall = Callable[[RelayCall], Awaitable[None]]

# The current phase and its policy, read on every call, so a phase swap needs no restart.
type PolicyGetter = Callable[[], tuple[RelayPhase, RelayPolicy]]


class GenerateMethod(Protocol):
    """The signature ``sandbox_model_proxy`` calls each ``generate_*`` handler with."""

    async def __call__(
        self,
        json_data: dict[str, pydantic.JsonValue],
        headers: dict[str, str] | None = None,
        *,
        metadata_headers: dict[str, str] | None = None,
    ) -> dict[str, pydantic.JsonValue]: ...


@dataclasses.dataclass
class _PhaseUsage:
    """What a phase has recorded so far, against its caps."""

    calls: int = 0
    recorded_bytes: int = 0
    recorded_cap_receipt: bool = False


@dataclasses.dataclass
class _Forwarder:
    """The shared state the four ``generate_*`` handlers forward through."""

    policy: PolicyGetter
    route: RouteCall
    record: RecordCall
    client: httpx.AsyncClient
    record_terminal_receipt: Callable[[RecordedByteCapReceipt], None] | None
    budget: TrialBudget | None = None
    usage_only: bool = False
    shadow: ShadowBudget | None = None
    usage: dict[RelayPhase, _PhaseUsage] = dataclasses.field(
        default_factory=lambda: {"agent": _PhaseUsage(), "verifier": _PhaseUsage()}
    )


@dataclasses.dataclass(frozen=True)
class _Endpoint:
    """How one ``generate_*`` method confines and assembles its upstream call."""

    method: str
    provider: _Provider
    normalize: _BodyNormalizer
    confine: Callable[[dict[str, pydantic.JsonValue], RelayPolicy], list[str]]
    assemble_stream: _StreamAssembler

    @property
    def dialect(self) -> RequestDialect:
        if self.method == "generate_responses":
            return RequestDialect.RESPONSES
        return self.provider.dialect


def relay_methods(
    policy: PolicyGetter,
    route: RouteCall,
    *,
    record: RecordCall,
    client: httpx.AsyncClient,
    record_terminal_receipt: Callable[[RecordedByteCapReceipt], None] | None = None,
    budget: TrialBudget | None = None,
    usage_only: bool = False,
    shadow: ShadowBudget | None = None,
) -> dict[str, GenerateMethod]:
    """Build the four handlers, optionally reporting one recorded-cap receipt per phase
    and accounting the agent phase's calls against a per-trial token ``budget``.

    An enforcing ``budget`` gates and charges each agent call. A ``shadow``, or a
    ``budget`` whose config does not enforce, only observes: every call is forwarded,
    answered and recorded exactly as with no budget."""
    if budget is not None and not budget.config.enforce:
        shadow = shadow or ShadowBudget(
            budget.config, budget.directory, budget.trial, ledger=budget
        )
        budget = None
    if budget is not None and shadow is not None:
        raise ValueError("choose one budget mode: enforcing or shadow")
    forwarder = _Forwarder(
        policy=policy,
        route=route,
        record=record,
        client=client,
        record_terminal_receipt=record_terminal_receipt,
        budget=budget,
        usage_only=usage_only,
        shadow=shadow,
    )
    endpoints = (
        _Endpoint(
            "generate_anthropic",
            _Provider.ANTHROPIC,
            _normalize_anthropic,
            _confine_anthropic,
            _assemble_anthropic_stream,
        ),
        _Endpoint(
            "generate_completions",
            _Provider.OPENAI,
            _normalize_completions,
            _confine_openai_completions,
            _assemble_completions_stream,
        ),
        _Endpoint(
            "generate_responses",
            _Provider.OPENAI,
            _normalize_responses,
            _confine_openai_responses,
            _assemble_responses_stream,
        ),
        _Endpoint(
            "generate_google",
            _Provider.GOOGLE,
            _normalize_google,
            _confine_google,
            _assemble_google_stream,
        ),
    )
    return {endpoint.method: _handler(endpoint, forwarder) for endpoint in endpoints}


def _handler(endpoint: _Endpoint, forwarder: _Forwarder) -> GenerateMethod:
    async def generate(
        json_data: dict[str, pydantic.JsonValue],
        headers: dict[str, str] | None = None,
        *,
        metadata_headers: dict[str, str] | None = None,
    ) -> dict[str, pydantic.JsonValue]:
        del metadata_headers  # bridge routing metadata, not a provider header
        return await _Call(endpoint, forwarder, json_data, headers).forward()

    return generate


class _Call:
    """One handler invocation: its phase, its timing and how it is recorded."""

    def __init__(
        self,
        endpoint: _Endpoint,
        forwarder: _Forwarder,
        json_data: dict[str, pydantic.JsonValue],
        incoming_headers: dict[str, str] | None,
    ) -> None:
        self._endpoint: _Endpoint = endpoint
        self._forwarder: _Forwarder = forwarder
        self._phase: RelayPhase
        self._policy: RelayPolicy
        self._phase, self._policy = forwarder.policy()
        self._usage: _PhaseUsage = forwarder.usage[self._phase]
        self._incoming: dict[str, str] | None = incoming_headers
        self._ts_request: datetime.datetime = datetime.datetime.now(datetime.UTC)
        self._start: float = time.monotonic()
        # The selected declaration decides the model name, provider route and record. It is
        # resolved after confinement inside ``forward`` so an invalid model becomes the
        # proxy's provider-shaped refusal rather than escaping the handler.
        self._wire_model: str | None = _model_name(json_data)
        self._model: str | None = None
        self._caller_model: str | None = None
        self._json_data: dict[str, pydantic.JsonValue] = json_data
        # A token budget gates and charges only the agent's calls; the verifier's are
        # measured without spending the agent's allocation.
        self._budget: TrialBudget | None = (
            forwarder.budget if self._phase == "agent" else None
        )
        self._compact_record: bool = (
            forwarder.budget is not None and forwarder.usage_only
        )
        self._budget_attempts: list[dict[str, object]] = []
        self._budget_code: str | None = None
        self._budget_status: int = 400
        self._call_id: str = secrets.token_hex(16)
        self._plan: Plan | None = None
        self._shadow: ShadowBudget | None = (
            forwarder.shadow if self._phase == "agent" else None
        )
        self._shadow_surface_ok: bool = True
        self._shadow_plan: Plan | None = None

    async def forward(self) -> dict[str, pydantic.JsonValue]:
        method = self._endpoint.method
        # 1) Authenticate the caller before any other work. A forged caller is recorded as
        #    a refused call (so tampering stays visible), and its request body is not
        #    recorded (it is attacker-controlled and could fill the record).
        if not _authenticated(self._incoming, self._policy.caller_key):
            return await self._refuse(
                f"{method}: caller is not authenticated",
                request={"__refused__": "unauthenticated caller"},
                authenticated=False,
            )

        # 2) Confine the request, then ask the host whether and where it may run. The
        # host selects the recorded model; Google normalization removes that model from
        # the request only after the host has selected it.
        stripped: list[str] = []
        try:
            body = self._json_data
            self._budget_preflight(body)
            stripped = self._endpoint.confine(body, self._policy)
            route = await self._forwarder.route(
                ModelCall(
                    self._endpoint.dialect,
                    self._wire_model,
                    tuple(sorted(self._policy.allowed_models)),
                )
            )
            self._model = route.model
            self._caller_model = route.caller_model
            if body.get("model") != self._model:
                body["model"] = self._model
            self._endpoint.normalize(body)
            self._plan_budgets(body)
        except BudgetRefused as refusal:
            return await self._refuse_budget(method, refusal)
        except RouteRefused as refusal:
            return await self._refuse(
                f"{method}: {refusal}",
                request=_safe_request(self._json_data),
                stripped=stripped,
            )
        except _RejectedRequest as rejection:
            return await self._refuse(
                f"{method}: {rejection.message}",
                request=_safe_request(self._json_data),
                stripped=rejection.stripped,
            )

        # 3) Join the host's base URL to the endpoint, then add allowed request metadata.
        assert self._model is not None
        try:
            url = endpoint_url(route.base_url, self._endpoint.dialect, self._model)
            headers, dropped_betas = _upstream_headers(
                self._endpoint.provider,
                route.headers,
                self._incoming,
                self._policy,
            )
        except RouteRefused as refusal:
            return await self._refuse(
                f"{method}: {refusal}", request=body, stripped=stripped
            )
        except _RejectedRequest as rejection:
            return await self._refuse(
                f"{method}: {rejection.message}", request=body, stripped=stripped
            )
        stripped = [*stripped, *dropped_betas]
        recorded_headers = {
            key: value
            for key, value in headers.items()
            if key.lower() not in _AUTH_HEADER_NAMES
        }
        self._adopt_host_call_id(recorded_headers)

        # 4) Reserve this request synchronously before the first await. Python cannot
        # interleave another request between this reservation and the gateway await, so a
        # concurrent burst sees in-flight calls against the same cap. The response changes
        # the byte reservation to the actual record after the recorder accepts it.
        reservation_bytes = _body_size(body)
        cap = self._reserve(reservation_bytes)
        if cap is not None:
            return await self._refuse(
                f"{method}: {cap}",
                request={"__refused__": "per-phase cap exceeded"},
                stripped=stripped,
            )

        # 5) Forward with bounded retries. A transport/timeout failure maps to 502/504.
        recorded = False
        try:
            answer = await _send_with_retries(
                method,
                self._forwarder.client,
                url,
                body,
                headers,
                self._endpoint,
                max_attempts=self._policy.max_attempts,
                detail=self._policy.usage_detail,
                budget=self._budget,
                plan=self._plan,
                call_id=self._call_id,
                budget_facts=self._budget_attempts,
                meter_enabled=self._forwarder.budget is not None,
                shadow=self._shadow,
                shadow_plan=self._shadow_plan,
            )
            status, resp_body = answer.status, answer.body
            response_headers = _recorded_response_headers(
                answer.headers, self._policy.recorded_response_headers
            )
            await self._emit(
                status,
                resp_body,
                request=body,
                headers=recorded_headers,
                stripped=stripped,
                reservation_bytes=reservation_bytes,
                response_headers=response_headers,
                answer=answer,
            )
            recorded = True
            if 200 <= status < 300:
                if isinstance(resp_body, dict):
                    return resp_body
                payload = _error_payload(
                    502,
                    f"{method}: gateway returned a {status} with a non-object body",
                    resp_body,
                )
                return {PROVIDER_ERROR_KEY: payload}
            message = _upstream_message(method, status, resp_body)
            # `retry_after` is read from the answer's own headers, so the policy names
            # `retry-after` exactly when the recorded headers hold it.
            if answer.retry_after is not None and "retry-after" in response_headers:
                message += f" (retry-after: {json.dumps(answer.retry_after)})"
            payload = _error_payload(status, message, resp_body)
            return {PROVIDER_ERROR_KEY: payload}
        except BudgetRefused as refusal:
            return await self._refuse_budget(method, refusal)
        finally:
            if not recorded:
                self._release_reservation(reservation_bytes)

    def _plan_budgets(self, body: dict[str, pydantic.JsonValue]) -> None:
        """Plan this agent call's normalized ``body`` for the budget, or for the
        shadow, keyed by the declared model the host's route matched when it names
        one. The shadow plans a copy, so the forwarded body is left as it was."""
        assert self._model is not None
        profile_model = _declared_bare_name(self._caller_model)
        if self._budget is not None:
            self._plan = self._budget.prepare(
                self._endpoint.dialect,
                self._model,
                body,
                profile_model=profile_model,
            )
        if self._shadow is not None and self._shadow_surface_ok:
            self._shadow_plan = self._shadow.prepare(
                self._endpoint.dialect,
                self._model,
                body,
                self._call_id,
                profile_model=profile_model,
            )

    def _adopt_host_call_id(self, headers: Mapping[str, str]) -> None:
        """Key a budgeted call by the host's own call id when its route sets one."""
        if self._forwarder.budget is not None:
            self._call_id = _host_call_id(headers) or self._call_id

    def _budget_preflight(self, body: dict[str, pydantic.JsonValue]) -> None:
        """Refuse an agent call once the budget has stopped admitting, and any request
        shape the budget cannot bound, before confinement touches it. A shadow only
        records whether it would have refused the shape."""
        if self._shadow is not None:
            self._shadow_surface_ok = self._shadow.surface(
                self._endpoint.dialect, body, self._call_id
            )
        budget = self._budget
        if budget is None:
            return
        stopped = budget.latch_cause or budget.admission_fence
        if budget.config.enforce and stopped:
            budget.refuse(self._call_id, stopped, 0)
        budget.validate_surface(self._endpoint.dialect, body)

    async def _refuse_budget(
        self, method: str, refusal: BudgetRefused
    ) -> dict[str, pydantic.JsonValue]:
        """Answer a budget refusal with its status and closed code."""
        self._budget_status = refusal.status
        self._budget_code = refusal.code
        return await self._refuse(
            f"{method}: {refusal}", request={"__refused__": refusal.code}
        )

    def _budget_record(self) -> dict[str, pydantic.JsonValue] | None:
        """The call's budget facts for its record: its id, its refusal code and each
        attempt's settlement; ``None`` when the trial has no budget."""
        if self._forwarder.budget is None:
            return None
        attempts: list[pydantic.JsonValue] = [
            _JSON_VALUE.validate_python(facts) for facts in self._budget_attempts
        ]
        return {
            "phase": self._phase,
            "call_id": self._call_id,
            "refusal_code": self._budget_code,
            "attempts": attempts,
        }

    async def _refuse(
        self,
        message: str,
        *,
        request: pydantic.JsonValue,
        authenticated: bool = True,
        stripped: list[str] | None = None,
    ) -> dict[str, pydantic.JsonValue]:
        """Answer with a provider error; record the refusal unless the phase is over its caps."""
        if self._budget_code:
            message = encode_refusal_code(message, self._budget_code)
        payload = _error_payload(
            self._budget_status if self._budget_code else None, message, None
        )
        if self._budget_code:
            payload["code"] = self._budget_code
        if not self._over_caps():
            await self._emit(
                None,
                payload,
                request=request,
                headers={},
                authenticated=authenticated,
                stripped=stripped,
                refused=message,
            )
        return {PROVIDER_ERROR_KEY: payload}

    async def _emit(
        self,
        status: int | None,
        response: pydantic.JsonValue,
        *,
        request: pydantic.JsonValue,
        headers: dict[str, str],
        authenticated: bool = True,
        stripped: list[str] | None = None,
        refused: str | None = None,
        reservation_bytes: int | None = None,
        response_headers: dict[str, str] | None = None,
        answer: _Answer | None = None,
    ) -> None:
        detail = self._policy.usage_detail
        transport_failure: TransportFailure | None = None
        response_id: str | None = None
        if detail and answer is not None:
            transport_failure = answer.transport_failure
            response_id = answer.response_id or _answered_id(answer.status, answer.body)
            if answer.reported and isinstance(response, dict):
                # A failed stream's record keeps, beside its error, what the stream had
                # reported (``_failed_stream_report``); the caller's error stays as it was.
                response = {**response, **answer.reported}
        call = RelayCall(
            phase=self._phase,
            ts_request=self._ts_request,
            ts_response=datetime.datetime.now(datetime.UTC),
            method=self._endpoint.method,
            provider=self._endpoint.provider.value,
            dialect=self._endpoint.dialect,
            model=self._model,
            status=status,
            latency_ms=(time.monotonic() - self._start) * 1000.0,
            request=request,
            response=response,
            headers=headers,
            authenticated=authenticated,
            stripped=stripped or [],
            refused=refused,
            caller_model=self._caller_model if detail else None,
            response_headers=response_headers or {},
            transport_failure=transport_failure,
            response_id=response_id,
            budget=self._budget_record(),
        )
        await self._forwarder.record(call)
        if self._compact_record:
            if reservation_bytes is None:
                self._usage.calls += 1
            self._usage.recorded_bytes = self._compact_recorded_bytes()
            return
        actual_bytes = len(call.model_dump_json().encode("utf-8"))
        if reservation_bytes is None:
            self._usage.calls += 1
            self._usage.recorded_bytes += actual_bytes
        else:
            self._usage.recorded_bytes += actual_bytes - reservation_bytes

    def _compact_recorded_bytes(self) -> int:
        """What a budgeted usage-only trial has written: its usage lines and its
        budget journal and snapshot, which stand in for the call records it keeps none of."""
        assert self._forwarder.budget is not None
        return self._forwarder.budget.recorded_bytes()

    def _recorded_bytes(self) -> int:
        """The bytes this phase counts against its recording cap. An enforcing budget's
        journal and snapshot count too; a shadow's files never do."""
        budget = self._forwarder.budget
        if self._compact_record:
            return self._compact_recorded_bytes()
        accounting = budget.accounting_bytes() if budget is not None else 0
        return self._usage.recorded_bytes + accounting

    def _over_caps(self) -> bool:
        """Whether recording even a compact refusal would breach a count/byte cap."""
        return (
            self._usage.calls >= self._policy.max_calls
            or self._recorded_bytes() >= self._policy.max_recorded_bytes
        )

    def _caps_refusal(self, request_size: int) -> str | None:
        """The per-phase cap this call breaches, or ``None`` when it is within every cap."""
        if self._compact_record:
            self._usage.recorded_bytes = self._compact_recorded_bytes()
        recorded_bytes = self._recorded_bytes()
        if self._usage.calls >= self._policy.max_calls:
            return f"per-phase call cap of {self._policy.max_calls} reached"
        if (
            recorded_bytes > 0
            and recorded_bytes + (0 if self._compact_record else request_size)
            > self._policy.max_recorded_bytes
        ):
            record_receipt = self._forwarder.record_terminal_receipt
            if not self._usage.recorded_cap_receipt and record_receipt is not None:
                self._usage.recorded_cap_receipt = True
                record_receipt(
                    RecordedByteCapReceipt(
                        phase=self._phase,
                        time=time.time(),
                        recorded_bytes=recorded_bytes,
                        cap=self._policy.max_recorded_bytes,
                    )
                )
            return f"per-phase recorded-byte cap of {self._policy.max_recorded_bytes} reached"
        if request_size > self._policy.max_request_bytes:
            return (
                f"request of {request_size} bytes exceeds the per-phase request cap of "
                + f"{self._policy.max_request_bytes}"
            )
        return None

    def _reserve(self, request_bytes: int) -> str | None:
        """Reserve one call and its request bytes before the gateway await."""
        cap = self._caps_refusal(request_bytes)
        if cap is not None:
            return cap
        self._usage.calls += 1
        self._usage.recorded_bytes += 0 if self._compact_record else request_bytes
        return None

    def _release_reservation(self, request_bytes: int) -> None:
        """Undo an in-flight reservation whose call never reached the recorder."""
        self._usage.calls -= 1
        self._usage.recorded_bytes -= 0 if self._compact_record else request_bytes


@dataclasses.dataclass(frozen=True)
class _Answer:
    """The final answer to one forwarded call: the upstream's, or the relay's own 502/504
    for a transport failure, with that failure's class and, when the error came after
    the response opened, that response's ``headers``. When the call records its detail
    (``RelayPolicy.usage_detail``), ``response_id`` is the id a Messages stream's
    ``message_start`` named, and ``reported`` what the stream reported about its message
    before it failed (``_failed_stream_report``): each is kept when the stream ends in
    an error event, fails to assemble, or meets a transport error."""

    status: int
    body: pydantic.JsonValue
    headers: httpx.Headers = dataclasses.field(default_factory=httpx.Headers)
    retry_after: str | None = None
    transport_failure: TransportFailure | None = None
    response_id: str | None = None
    reported: dict[str, pydantic.JsonValue] = dataclasses.field(default_factory=dict)


async def _send_with_retries(
    method: str,
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, pydantic.JsonValue],
    headers: dict[str, str],
    endpoint: _Endpoint,
    *,
    max_attempts: int,
    detail: bool,
    budget: TrialBudget | None = None,
    plan: Plan | None = None,
    call_id: str = "",
    budget_facts: list[dict[str, object]] | None = None,
    meter_enabled: bool = False,
    shadow: ShadowBudget | None = None,
    shadow_plan: Plan | None = None,
) -> _Answer:
    """POST ``body`` in at most ``max_attempts`` attempts; return the final answer.

    Streams the request and assembles the complete response whenever the agent's own
    request asks for one (``stream`` true) or the provider is Google, whose handler is
    never told which endpoint the sandboxed client itself called. Every other call is a
    single unstreamed POST.

    Retries a transport error, a timeout, a retryable status (408/409/429/5xx) -- a
    streamed call's assembly failure included, via the status ``_StreamAssemblyError``
    carries -- with capped exponential backoff, honouring an upstream ``retry-after``,
    until the call has made ``max_attempts`` attempts; the last attempt's answer is
    returned whatever it is. A transport failure on the last attempt maps a timeout to
    HTTP 504 and any other transport error to HTTP 502 (never ``None``), so a reader can
    tell a gateway failure from a request the forwarder never addressed, and names the
    failure's class (``TransportFailure``). A transport error after the response opened
    comes back from ``_send_stream`` or ``_send_unstreamed`` as that same 502 or 504,
    carrying no ``retry-after``, so it is retried and waited for as one before the
    response opened. ``detail`` (``RelayPolicy.usage_detail``) says whether a streamed
    answer names the stream's ``message_start`` id and what a failed stream reported.

    With a token budget, each attempt is admitted to ``budget`` before it is sent, its
    body is the ``plan``'s serialized ``wire`` bytes, and its own ``UsageMeter``
    measures the usage it is settled with when it ends, however it ends; each attempt's
    settled facts are appended to ``budget_facts``. ``meter_enabled`` without a budget
    (the verifier's calls) measures each attempt without charging it. A ``shadow``
    queues each attempt's hypothetical admission and its measured settlement, and the
    attempt is sent exactly as with no budget.
    """
    streaming = endpoint.provider is _Provider.GOOGLE or body.get("stream") is True
    wire = plan.wire if plan is not None else None
    last_transport: _Answer | None = None
    for attempt in range(max_attempts):
        observation: ShadowObservation | None = None
        if shadow is not None:
            branches = shadow_plan.branches if shadow_plan else 1
            meter = shadow.meter(
                endpoint.dialect, branches, streaming, call_id, attempt + 1
            )
            observation = shadow.admit(shadow_plan, call_id, attempt + 1)
        else:
            meter = (
                UsageMeter(endpoint.dialect, plan.branches if plan else 1, streaming)
                if meter_enabled
                else None
            )
        item = None
        if budget is not None:
            assert plan is not None  # a budgeted call is always prepared
            item = await budget.admit(plan, call_id, attempt + 1)
        answer: _Answer | None = None
        connect_failed = False
        try:
            if streaming:
                answer = await _send_stream(
                    method,
                    client,
                    url,
                    body,
                    headers,
                    endpoint.assemble_stream,
                    detail=detail,
                    meter=meter,
                    wire=wire,
                )
            else:
                answer = await _send_unstreamed(
                    method, client, url, body, headers, meter=meter, wire=wire
                )
        except httpx.HTTPError as exc:
            connect_failed = isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout)
            last_transport = _transport_answer(method, exc)
        finally:
            status = None if answer is None else answer.status
            if shadow is not None:
                _settle_shadow(
                    shadow,
                    observation,
                    meter,
                    plan=shadow_plan,
                    call_id=call_id,
                    attempt=attempt + 1,
                    status=status,
                    connect_failed=connect_failed,
                )
            elif meter is not None:
                facts = _settle_attempt(
                    budget,
                    item,
                    meter,
                    attempt=attempt + 1,
                    status=status,
                    connect_failed=connect_failed,
                )
                if budget_facts is not None:
                    budget_facts.append(facts)
        if answer is not None:
            retryable = answer.status in _RETRY_STATUSES or 500 <= answer.status < 600
            if not retryable or attempt == max_attempts - 1:
                return answer
            await anyio.sleep(_retry_delay(attempt, answer.retry_after))
            continue
        if attempt == max_attempts - 1:
            break
        await anyio.sleep(_retry_delay(attempt, None))
    assert last_transport is not None  # the loop only breaks after a transport failure
    return last_transport


def _settle_attempt(
    budget: TrialBudget | None,
    item: Attempt | None,
    meter: UsageMeter,
    *,
    attempt: int,
    status: int | None,
    connect_failed: bool,
) -> dict[str, object]:
    """Settle one ended attempt with what its meter measured; return its facts.

    ``status`` is the attempt's final answer status, ``None`` when it raised. The status
    the budget reads is the one the upstream's response opened with, when it opened. A
    complete measurement that still ends in an error (a stream that opened with a 2xx
    and then failed, or an attempt that raised) is a terminal error. An attempt with no
    budget admission (the verifier's) is measured and charged nothing.
    """
    usage = meter.measurement()
    if budget is None or item is None:
        return dict(
            state="verifier",
            n=usage.n,
            o=usage.o,
            charge=0,
            attempt=attempt,
            rule=RULE,
        )
    opened = meter.http_status
    return budget.settle(
        item,
        usage,
        sent=True,
        status=opened if opened is not None else status,
        connect_failed=connect_failed,
        terminal_error=_terminal_error(usage, opened, status, connect_failed),
    )


def _terminal_error(
    usage: Measurement, opened: int | None, status: int | None, connect_failed: bool
) -> bool:
    """Whether an attempt whose usage is complete still ended in an error: it raised,
    or its response opened with a 2xx and then failed."""
    return (
        usage.complete
        and not connect_failed
        and (
            status is None
            or (status >= 400 and opened is not None and 200 <= opened < 300)
        )
    )


def _settle_shadow(
    shadow: ShadowBudget,
    observation: ShadowObservation | None,
    meter: UsageMeter | None,
    *,
    plan: Plan | None,
    call_id: str,
    attempt: int,
    status: int | None,
    connect_failed: bool,
) -> None:
    """Queue one ended attempt's shadow settlement, with what its meter measured."""
    usage = meter.measurement() if meter is not None else Measurement()
    opened = meter.http_status if meter is not None else None
    shadow.settle(
        observation,
        usage,
        plan=plan,
        call_id=call_id,
        attempt=attempt,
        status=opened if opened is not None else status,
        response_status=status,
        connect_failed=connect_failed,
        terminal_error=_terminal_error(usage, opened, status, connect_failed),
    )


def _transport_answer(method: str, error: httpx.HTTPError) -> _Answer:
    """The relay's own answer to a transport failure: 504 for a timeout, else 502."""
    if isinstance(error, httpx.TimeoutException):
        status, message = 504, f"{method}: gateway timed out: {error}"
    else:
        status, message = 502, f"{method}: gateway transport error: {error}"
    failure: TransportFailure
    if isinstance(error, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
        failure = "connect_failure"
    elif isinstance(error, httpx.ReadTimeout):
        failure = "read_timeout"
    else:
        failure = "other"
    return _Answer(status, {"error": {"message": message}}, transport_failure=failure)


def _open_stream(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, pydantic.JsonValue],
    headers: dict[str, str],
    wire: bytes | None,
) -> contextlib.AbstractAsyncContextManager[httpx.Response]:
    """POST ``body`` as JSON, or the budget's serialized ``wire`` bytes when it has them."""
    if wire is None:
        return client.stream("POST", url, json=body, headers=headers)
    return client.stream(
        "POST",
        url,
        content=wire,
        headers={"content-type": "application/json", **headers},
    )


async def _send_unstreamed(
    method: str,
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, pydantic.JsonValue],
    headers: dict[str, str],
    *,
    meter: UsageMeter | None = None,
    wire: bytes | None = None,
) -> _Answer:
    """POST ``body`` and read the whole answer (``_read_answer``).

    The body is kept as it was read, whatever its ``content-type``: a call that asked
    for no stream is never assembled as one. A transport error before the response
    opens raises out of this function. ``meter`` measures the answer it read.
    """
    async with _open_stream(client, url, body, headers, wire) as response:
        if meter is not None:
            meter.http_status = response.status_code
        return await _read_answer(method, response, meter)


async def _read_answer(
    method: str, response: httpx.Response, meter: UsageMeter | None = None
) -> _Answer:
    """Read an opened ``response`` whole; return its status, its body, its headers and
    its ``retry-after``. A transport error while its body is read becomes the relay's
    502 or 504 (``_transport_answer``) with the response's headers, no ``retry-after``
    and nothing of the body; ``meter`` measures only a body that was read whole."""
    try:
        await response.aread()
    except httpx.HTTPError as exc:
        return dataclasses.replace(
            _transport_answer(method, exc), headers=response.headers
        )
    body = _response_body(response)
    if meter is not None:
        meter.observe(body)
    return _Answer(
        response.status_code,
        body,
        response.headers,
        response.headers.get("retry-after"),
    )


async def _send_stream(
    method: str,
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, pydantic.JsonValue],
    headers: dict[str, str],
    assemble: _StreamAssembler,
    *,
    detail: bool,
    meter: UsageMeter | None = None,
    wire: bytes | None = None,
) -> _Answer:
    """POST ``body`` as a stream; return one attempt's answer: its status, its assembled
    or error body, its response headers, its ``retry-after`` and, under ``detail``, the
    id its ``message_start`` named and, when it fails, what it had reported.

    A non-2xx initial response is read and returned exactly as the unstreamed path
    would (``_read_answer``), and so is a 2xx response whose ``content-type`` is not
    ``text/event-stream``: an OpenAI-compatible provider that ignores ``stream`` and
    answers with a complete JSON body must not be discarded and retried as an empty,
    unassemblable stream. A genuine 2xx SSE response is read to its completion and
    handed to ``assemble``; an assembly failure (``_StreamAssemblyError``) becomes the
    failed call its status implies, carrying no ``retry-after`` (the initial 2xx
    headers never had one). A transport error before the response opens raises out of
    this function; one after it opened becomes the relay's 502 or 504
    (``_transport_answer``) with the response's headers and no ``retry-after``. The
    events are kept as they arrive, so under ``detail`` a stream that ends in an error
    event, fails to assemble or meets a transport error after its ``message_start``
    still names the upstream's id for the answer and what it reported
    (``_failed_stream_report``). ``meter`` measures each event as it arrives.
    """
    async with _open_stream(client, url, body, headers, wire) as response:
        if meter is not None:
            meter.http_status = response.status_code
        content_type = response.headers.get("content-type", "")
        if not (
            200 <= response.status_code < 300
            and content_type.startswith("text/event-stream")
        ):
            return await _read_answer(method, response, meter)
        events: list[dict[str, pydantic.JsonValue]] = []
        try:
            async for event in _iter_sse_events(response):
                if meter is not None:
                    meter.feed(event)
                events.append(event)
            assembled = assemble(events)
        except _StreamAssemblyError as exc:
            return _Answer(
                exc.status,
                exc.body,
                response.headers,
                response_id=_message_start_id(events) if detail else None,
                reported=_failed_stream_report(events) if detail else {},
            )
        except httpx.HTTPError as exc:
            return dataclasses.replace(
                _transport_answer(method, exc),
                headers=response.headers,
                response_id=_message_start_id(events) if detail else None,
                reported=_failed_stream_report(events) if detail else {},
            )
        return _Answer(
            response.status_code,
            assembled,
            response.headers,
            response_id=_message_start_id(events) if detail else None,
        )


def _message_start_id(events: list[dict[str, pydantic.JsonValue]]) -> str | None:
    """The id a Messages stream's ``message_start`` named, if the stream sent one."""
    for event in events:
        if event.get("type") == "message_start":
            message = event.get("message")
            if not isinstance(message, dict):
                return None
            return _str_or_none(message.get("id"))
    return None


# The counts a failed Messages stream keeps of the usage its events reported: the
# prompt's. Its ``output_tokens`` is left out: before ``message_stop`` it is only the
# count so far (``message_start`` gives a first one, each ``message_delta`` a later one),
# never the message's total.
_FAILED_STREAM_COUNTS: Final = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
_FAILED_STREAM_STOP: Final = ("stop_reason", "stop_details")


def _failed_stream_report(
    events: list[dict[str, pydantic.JsonValue]],
) -> dict[str, pydantic.JsonValue]:
    """What a Messages stream reported about its message before it failed.

    ``usage`` holds the last value ``message_start``'s message or a later
    ``message_delta`` gave for each of ``_FAILED_STREAM_COUNTS``; ``stop_reason`` and
    ``stop_details`` are the last ones they named (``_merge_reported``). A count is kept
    as the stream sent it, so a reader that finds it is no count keeps it unknown. A
    field no event gave, or the last event that sent it cleared, is left out, never
    filled with a default, so a reader keeps it unknown. It is read from the events as
    they arrived, whether or not they assemble; empty when they report none of these, as
    every other provider's stream does.
    """
    usage: dict[str, pydantic.JsonValue] = {}
    stop: dict[str, pydantic.JsonValue] = {}
    for event in events:
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message")
            _merge_reported(stop, message, _FAILED_STREAM_STOP)
            counts = message.get("usage") if isinstance(message, dict) else message
            _merge_reported(usage, counts, _FAILED_STREAM_COUNTS)
        elif kind == "message_delta":
            _merge_reported(stop, event.get("delta"), _FAILED_STREAM_STOP)
            _merge_reported(usage, event.get("usage"), _FAILED_STREAM_COUNTS)
    return {"usage": usage, **stop} if usage else stop


def _merge_reported(
    kept: dict[str, pydantic.JsonValue],
    source: pydantic.JsonValue,
    keys: tuple[str, ...],
) -> None:
    """Merge into ``kept`` what one event's ``source`` object says of ``keys``.

    A field the object holds replaces the kept value, and one it holds as null clears
    it; a field it leaves out keeps the earlier value. An absent or null ``source`` says
    nothing. A ``source`` that is there but is no object can be read for none of
    ``keys``, so it clears them all rather than leave an earlier value standing as if it
    were still the stream's word.
    """
    if source is None:
        return
    if not isinstance(source, dict):
        for key in keys:
            kept.pop(key, None)
        return
    for key in keys:
        if key not in source:
            continue
        value = source[key]
        if value is None:
            kept.pop(key, None)
        else:
            kept[key] = value


def _answered_id(status: int, body: pydantic.JsonValue) -> str | None:
    """A 2xx answer's own ``id``, if it names one."""
    if 200 <= status < 300 and isinstance(body, dict):
        return _str_or_none(body.get("id"))
    return None


# SSE line terminators are CR, LF or CRLF only (never a Unicode line separator such as
# U+2028/U+2029/U+0085, which JSON may legally contain unescaped in a string). Splitting
# on those would silently tear a JSON payload in two and drop the event; the anthropic
# SDK's own stream decoder splits raw bytes for the same reason.
_SSE_LINE_BREAK_RE: Final = re.compile(rb"\r\n|\r|\n")
_SSE_IGNORED_FIELDS: Final = (b":", b"event:", b"id:", b"retry:")


def _json_brace_delta(
    text: str, *, in_string: bool, escaped: bool
) -> tuple[int, bool, bool]:
    """The net ``{``/``}`` balance change in ``text``, tracking JSON string boundaries.

    Counts a brace only outside a JSON string literal: an unescaped ``"`` toggles
    ``in_string``, and a backslash inside a string escapes the character after it, so a
    ``{``/``}`` inside a string value's text (``{"message": "unexpected { token"}``)
    never perturbs the balance. Returns ``(delta, in_string, escaped)`` for the caller to
    carry across lines, since a raw error line's string could span more than one.
    """
    delta = 0
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            delta += 1
        elif char == "}":
            delta -= 1
    return delta, in_string, escaped


def _stream_error(message: str) -> _StreamAssemblyError:
    return _StreamAssemblyError(502, {"error": {"message": message}})


class _SseDecoder:
    """The event payloads of one server-sent-event body, decoded line by line.

    Multiple ``data:`` lines in one event are joined with ``\\n`` as SSE requires. A
    ``data:`` payload that is not valid UTF-8, not JSON, or not a JSON object is raised
    (``_StreamAssemblyError``) rather than silently dropped or corrupted -- the
    ``[DONE]`` sentinel and an empty buffer are the only payloads skipped. Every other
    recognized field (``event:``, ``id:``, ``retry:``, a ``:`` comment) is ignored: each
    provider's own JSON payload already names its event type. A line that is none of
    those -- Google's alternate error form, a raw JSON object sent line by line with no
    ``data:`` prefix and no blank line terminating it -- is buffered by brace balance
    exactly as google-genai's own streamed-response reader does and yielded as an event
    once it parses as a complete JSON object; each assembler decides what a bare ``error``
    key in any event means for its provider.
    """

    def __init__(self) -> None:
        self._data_lines: list[bytes] = []
        self._raw_text: str = ""
        self._raw_balance: int = 0
        self._raw_in_string: bool = False
        self._raw_escaped: bool = False

    def line(self, raw_line: bytes) -> dict[str, pydantic.JsonValue] | None:
        """The event ``raw_line`` completes, if any."""
        if raw_line == b"":
            return self.flush_data()
        if raw_line.startswith(b"data:"):
            self._data_lines.append(raw_line[len(b"data:") :].removeprefix(b" "))
            return None
        if raw_line.startswith(_SSE_IGNORED_FIELDS):
            return None
        self._raw_line(raw_line)
        if self._raw_text and self._raw_balance <= 0 and not self._raw_in_string:
            candidate, self._raw_text, self._raw_balance = self._raw_text, "", 0
            try:
                parsed = _JSON_VALUE.validate_json(candidate)
            except ValueError:
                # As google-genai's own streamed-response reader treats it: an accumulated,
                # brace-balanced line that still fails to parse is inert non-JSON content.
                return None
            if isinstance(parsed, dict):
                return parsed
        return None

    def end(self, tail: bytes) -> list[dict[str, pydantic.JsonValue]]:
        """The events the end of the body completes, ``tail`` being its unterminated rest.

        A transport can end its body exactly at a raw JSON error line's closing brace,
        with no trailing CR/LF to complete the line: the tail is processed as one final
        line so that error is parsed rather than silently dropped. A tail that leaves a raw
        JSON line unterminated or unparseable raises instead, never a false success.
        """
        if tail.startswith(b"data:"):
            self._data_lines.append(tail[len(b"data:") :].removeprefix(b" "))
        elif tail and not tail.startswith(_SSE_IGNORED_FIELDS):
            self._raw_line(tail)
        events: list[dict[str, pydantic.JsonValue]] = []
        event = self.flush_data()
        if event is not None:
            events.append(event)
        if not self._raw_text:
            return events
        if self._raw_balance <= 0 and not self._raw_in_string:
            try:
                parsed = _JSON_VALUE.validate_json(self._raw_text)
            except ValueError as exc:
                raise _stream_error(
                    f"stream ended with an unparseable raw JSON line: {exc}"
                ) from exc
            if isinstance(parsed, dict):
                events.append(parsed)
                return events
        raise _stream_error(
            "stream ended mid a raw JSON line, never reaching a closing brace"
        )

    def _raw_line(self, raw_line: bytes) -> None:
        text = raw_line.decode("utf-8", errors="replace")
        delta, self._raw_in_string, self._raw_escaped = _json_brace_delta(
            text, in_string=self._raw_in_string, escaped=self._raw_escaped
        )
        self._raw_balance += delta
        self._raw_text += text

    def flush_data(self) -> dict[str, pydantic.JsonValue] | None:
        """The event the buffered ``data:`` lines make, if any."""
        if not self._data_lines:
            return None
        joined = b"\n".join(self._data_lines)
        self._data_lines.clear()
        try:
            payload = joined.decode("utf-8")
        except UnicodeDecodeError as exc:
            # Never replace an invalid byte here: this is the main content payload, so a
            # replaced byte could survive into an assembled 200 as quietly corrupted text
            # or tool-call input. Raise instead, as for malformed JSON.
            raise _stream_error(
                f"stream carried a data payload that is not valid UTF-8: {exc}"
            ) from exc
        if payload == "[DONE]":
            return None
        try:
            parsed = _JSON_VALUE.validate_json(payload)
        except ValueError as exc:
            raise _stream_error(
                f"stream carried a data payload that is not JSON: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise _stream_error(
                "stream carried a data payload that is not a JSON object"
            )
        return parsed


async def _iter_sse_events(
    response: httpx.Response,
) -> AsyncIterator[dict[str, pydantic.JsonValue]]:
    """Each event's JSON payload from ``response``'s server-sent-event body (``_SseDecoder``)."""
    decoder = _SseDecoder()
    buffer = b""
    async for chunk in response.aiter_bytes():
        buffer += chunk
        while (match := _SSE_LINE_BREAK_RE.search(buffer)) is not None:
            raw_line = buffer[: match.start()]
            buffer = buffer[match.end() :]
            event = decoder.line(raw_line)
            if event is not None:
                yield event
    for event in decoder.end(buffer):
        yield event


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before the next attempt: an upstream ``retry-after``, else backoff."""
    if retry_after is not None:
        seconds = _parse_retry_after(retry_after)
        if seconds is not None:
            return min(seconds, _MAX_RETRY_AFTER_SEC)
    return _backoff(attempt)


def _backoff(attempt: int) -> float:
    """The base backoff doubled once per earlier attempt, never above the cap.

    The doubling stops as soon as it reaches the cap, so it takes a few steps at most and
    never computes ``2.0**attempt``, which no float holds past attempt 1023.
    """
    delay = _BASE_BACKOFF_SEC
    for _ in range(attempt):
        if delay <= 0.0 or delay >= _MAX_BACKOFF_SEC:
            break
        delay *= 2.0
    return min(delay, _MAX_BACKOFF_SEC)


def _parse_retry_after(value: str) -> float | None:
    """A ``retry-after`` delta-seconds value; an HTTP-date form is ignored (backoff wins)."""
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _authenticated(incoming: Mapping[str, str] | None, caller_key: str) -> bool:
    """Whether the caller presented the phase's key, compared in constant time."""
    presented = (
        _header_value(incoming, "x-api-key")
        or _bearer(_header_value(incoming, "authorization"))
        or _header_value(incoming, "x-goog-api-key")
    )
    if presented is None:
        return False
    return secrets.compare_digest(presented, caller_key)


def _bearer(value: str | None) -> str | None:
    if value is None:
        return None
    return value.removeprefix("Bearer ")


def _body_size(body: dict[str, pydantic.JsonValue]) -> int:
    return len(json.dumps(body, separators=(",", ":")).encode("utf-8"))


def _safe_request(json_data: dict[str, pydantic.JsonValue]) -> pydantic.JsonValue:
    """A compact note of a rejected request's shape, never its (confined-away) content."""
    keys: list[pydantic.JsonValue] = [*sorted(json_data)]
    return {"__refused__": "request rejected before forwarding", "keys": keys}


def _model_name(json_data: dict[str, pydantic.JsonValue]) -> str | None:
    model = json_data.get("model")
    return model if isinstance(model, str) else None


# A host's route may name each call with this header; the budget keys its journal by it.
_CALL_ID_HEADER: Final = "x-bet-eval-call-id"


def _host_call_id(headers: Mapping[str, str]) -> str | None:
    """The host's own call id from ``headers``, when it is a token of at most 128
    letters, digits, ``-``, ``_``, ``.`` or ``:`` (the rule usage.jsonl applies)."""
    for key, value in headers.items():
        if (
            key.lower() == _CALL_ID_HEADER
            and 0 < len(value) <= 128
            and all(c.isalnum() or c in "-_.:" for c in value)
        ):
            return value
    return None


def _declared_bare_name(model: str | None) -> str | None:
    """A declared model's name without its provider prefix, as budget profiles key it."""
    return None if model is None else model.split("/", 1)[-1]


def _normalize_anthropic(body: dict[str, pydantic.JsonValue]) -> None:
    """Nothing to normalize: an Anthropic request is forwarded as confined."""
    del body


def _normalize_completions(body: dict[str, pydantic.JsonValue]) -> None:
    """Drop the ``parallel_tool_calls`` the proxy injects when the request names no tools.

    OpenAI rejects the field there. Read after confinement, so a request whose every tool
    was stripped loses it too.
    """
    if "parallel_tool_calls" in body and not body.get("tools"):
        del body["parallel_tool_calls"]


def _normalize_responses(body: dict[str, pydantic.JsonValue]) -> None:
    """Nothing to normalize: a Responses request is forwarded as confined."""
    del body


def _normalize_google(body: dict[str, pydantic.JsonValue]) -> None:
    """Remove the Gemini URL-path model identifier from the forwarded body."""
    body.pop("model", None)


def _json_dicts(value: pydantic.JsonValue) -> list[dict[str, pydantic.JsonValue]]:
    """The dict items of ``value`` when it is a list, else none (a malformed chunk)."""
    return (
        [item for item in value if isinstance(item, dict)]
        if isinstance(value, list)
        else []
    )


_ANTHROPIC_ERROR_STATUS: Final[dict[str, int]] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "timeout_error": 408,
    "api_error": 500,
    "overloaded_error": 529,
}


def _assemble_anthropic_stream(
    events: list[dict[str, pydantic.JsonValue]],
) -> dict[str, pydantic.JsonValue]:
    """The complete Anthropic ``Message`` an SSE event stream assembles to.

    Delegates the merge to the SDK's own accumulator,
    ``anthropic.lib.streaming._messages.accumulate_event`` -- the function
    ``MessageStream`` drives chunk by chunk, so every field it merges (text, thinking,
    signature, tool-use input built from ``input_json_delta`` fragments, ``stop_details``,
    ``container``, cache-aware ``usage``, ``citations_delta``) tracks the SDK's own
    fidelity. A mid-stream ``error`` event -- Anthropic's own content, never a transport
    failure -- is mapped to the status its ``error.type`` implies and raised so the retry
    loop and the recorded call treat it exactly as a non-streaming provider error; the
    accumulator has no ``error`` case, so it is intercepted before the event reaches it. A
    stream that never reaches ``message_stop``, or an event the accumulator itself rejects
    -- an out-of-range content-block index, tool-call JSON that never parses, a required
    field missing from a malformed event -- is caught broadly: this is
    attacker-influenced model output, so any exception the SDK raises on it becomes the
    same failed-call payload a non-streaming provider error would, never an uncaught crash.
    """
    try:
        from anthropic.lib.streaming._messages import accumulate_event
    except ModuleNotFoundError as missing:
        raise _missing_sdk("anthropic") from missing

    snapshot = None
    # The accumulator's buffer of each tool-use block's partial input JSON, by content
    # block index: one per stream, as the SDK's own ``MessageStream`` keeps it.
    # ``accumulate_event`` is a private SDK helper, so its signature can change under a
    # minor release. The package's provider dependency floor is the first release with
    # this signature, and the relay's stream tests, which run the real helper, are the
    # guard.
    json_bufs: dict[int, bytes] = {}
    saw_message_stop = False
    for event in events:
        etype = event.get("type")
        if etype == "error":
            error = event.get("error")
            error_dict: dict[str, pydantic.JsonValue] = (
                error if isinstance(error, dict) else {}
            )
            status = _ANTHROPIC_ERROR_STATUS.get(str(error_dict.get("type")), 500)
            raise _StreamAssemblyError(status, {"type": "error", "error": error_dict})
        if etype == "message_stop":
            saw_message_stop = True
            continue
        try:
            # The SDK types ``event`` as one of its own pydantic event models; it accepts a
            # raw dict at runtime too (``construct_type_unchecked`` on a non-``BaseModel``
            # input), which lets the relay hand it parsed wire JSON directly.
            snapshot = accumulate_event(
                event=event,  # pyright: ignore[reportArgumentType]  # the SDK accepts a raw event dict at runtime
                current_snapshot=snapshot,
                json_bufs=json_bufs,
            )
        except Exception as exc:
            raise _stream_error(f"generate_anthropic: {exc}") from exc
    if snapshot is None or not saw_message_stop:
        raise _stream_error(
            "generate_anthropic: stream ended without a message_stop event"
        )
    message = _JSON_VALUE.validate_python(snapshot.model_dump(mode="json"))
    if not isinstance(message, dict):
        raise _stream_error("generate_anthropic: assembled message was not an object")
    for block in _json_dicts(message.get("content")):
        # ``parsed_output`` is the SDK's own structured-output bookkeeping, never part of
        # the wire response; the relay never requests structured parsing.
        block.pop("parsed_output", None)
    # Newer SDK releases add these client-side defaults when serialising their stream
    # accumulator; neither exists on the provider wire response.
    message.pop("diagnostics", None)
    usage = message.get("usage")
    if isinstance(usage, dict):
        usage.pop("speed", None)
    return message


_OPENAI_ERROR_STATUS: Final[dict[str, int]] = {
    "invalid_request_error": 400,
    "rate_limit_exceeded": 429,
    "insufficient_quota": 429,
    "context_length_exceeded": 400,
    "server_error": 500,
}


def _assemble_completions_stream(
    events: list[dict[str, pydantic.JsonValue]],
) -> dict[str, pydantic.JsonValue]:
    """The complete Chat Completion a stream of ``chat.completion.chunk`` events assembles to.

    Delegates the merge to the SDK's own ``ChatCompletionStreamState``, which merges every
    delta field generically (``reasoning_content``/``reasoning``, ``annotations``,
    ``audio`` and multi-chunk ``logprobs`` all survive without this module knowing their
    shape). A mid-stream ``error`` chunk is intercepted before it reaches the state machine
    because its shape is not a valid ``ChatCompletionChunk``. ``index``, ``parsed`` and
    ``parsed_arguments`` are the SDK's streaming-snapshot and structured-output
    bookkeeping, never part of the wire response, and are dropped. ``obfuscation`` is a
    per-chunk anti-fingerprinting field some deployments add that does not belong on the
    assembled completion.
    """
    if not events:
        raise _stream_error("generate_completions: stream carried no events")
    try:
        from openai._models import construct_type
        from openai.lib.streaming.chat._completions import ChatCompletionStreamState
        from openai.types.chat import ChatCompletionChunk
    except ModuleNotFoundError as missing:
        raise _missing_sdk("openai") from missing

    state = ChatCompletionStreamState()
    seen_indices: set[int] = set()
    finished_indices: set[int] = set()
    for event in events:
        error = event.get("error")
        if isinstance(error, dict):
            status = _OPENAI_ERROR_STATUS.get(str(error.get("type")), 500)
            raise _StreamAssemblyError(status, {"error": error})
        try:
            # OpenAI's own loose, no-validation constructor: a mid-stream chunk legitimately
            # omits fields ``ChatCompletionChunk`` otherwise requires (``id``/``model`` on
            # every chunk after the first).
            chunk = construct_type(type_=ChatCompletionChunk, value=event)
            state.handle_chunk(chunk)  # pyright: ignore[reportArgumentType]  # construct_type returns object
        except Exception as exc:
            raise _stream_error(f"generate_completions: {exc}") from exc
        for choice in _json_dicts(event.get("choices")):
            index = choice.get("index")
            index = index if isinstance(index, int) else 0
            seen_indices.add(index)
            if isinstance(choice.get("finish_reason"), str):
                finished_indices.add(index)
    if not seen_indices or finished_indices != seen_indices:
        raise _stream_error(
            "generate_completions: stream ended before every choice reached a finish_reason"
        )
    response = _JSON_VALUE.validate_python(
        state.current_completion_snapshot.model_dump(mode="json")
    )
    if not isinstance(response, dict):
        raise _stream_error(
            "generate_completions: assembled completion was not an object"
        )
    response.pop("obfuscation", None)
    response.setdefault("metadata", None)
    for choice in _json_dicts(response.get("choices")):
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        message.pop("parsed", None)
        for tool_call in _json_dicts(message.get("tool_calls")):
            tool_call.pop("index", None)
            function = tool_call.get("function")
            if isinstance(function, dict):
                function.pop("parsed_arguments", None)
    return response


def _missing_sdk(package: str) -> RuntimeError:
    return RuntimeError(
        f"The {package} SDK is not installed in the Harbor runner's environment; install "
        + "the package's providers extra."
    )


_RESPONSES_TERMINAL_TYPES: Final = frozenset(
    {"response.completed", "response.incomplete", "response.failed"}
)

_RESPONSES_ERROR_STATUS: Final[dict[str, int]] = {
    "rate_limit_exceeded": 429,
    "server_error": 500,
}


def _assemble_responses_stream(
    events: list[dict[str, pydantic.JsonValue]],
) -> dict[str, pydantic.JsonValue]:
    """The complete ``Response`` object a Responses-API event stream assembles to.

    Hand-written: no SDK accumulator exists for a Responses terminal snapshot (the SDK's
    streaming helpers are one-shot context managers over a live request). Every Responses
    stream event carries a progressively-filled ``response`` snapshot; the terminal one
    (``response.completed``/``.incomplete``/``.failed``) carries the exact object the
    non-streaming endpoint returns, the same guarantee Inspect's own OpenAI Responses
    streaming provider relies on. A bare ``error`` event (no response object was ever
    created) is mapped to the status its ``code`` implies, carrying ``code`` in the body.
    """
    terminal: dict[str, pydantic.JsonValue] | None = None
    for event in events:
        etype = event.get("type")
        if etype in _RESPONSES_TERMINAL_TYPES:
            response = event.get("response")
            if isinstance(response, dict):
                terminal = response
        elif etype == "error":
            message = event.get("message")
            code = event.get("code")
            status = _RESPONSES_ERROR_STATUS.get(str(code), 400)
            error_body: dict[str, pydantic.JsonValue] = {
                "message": message
                if isinstance(message, str)
                else "generate_responses: stream reported an error event"
            }
            if code is not None:
                error_body["code"] = code
            raise _StreamAssemblyError(status, {"error": error_body})
    if terminal is None:
        raise _stream_error("generate_responses: stream ended without a terminal event")
    return terminal


def _assemble_google_stream(
    events: list[dict[str, pydantic.JsonValue]],
) -> dict[str, pydantic.JsonValue]:
    """The complete ``GenerateContentResponse`` a Gemini SSE stream assembles to.

    Hand-written: google-genai ships no response-merging helper for a streamed call. Each
    ``:streamGenerateContent`` chunk is itself a ``GenerateContentResponse`` shape, not a
    flat delta: text (and thinking) parts are concatenated per candidate across chunks,
    every other field (``usageMetadata``, ``finishReason``, ``modelVersion``, ...) is taken
    from whichever chunk carries it last, and a response that never carries a
    ``candidates`` key (a prompt-level safety block) assembles without one, matching the
    non-streaming shape. A top-level ``error`` key -- Google's own mid-stream error,
    whether it arrived as a ``data:`` event or as a raw JSON line -- is mapped from
    ``error.code`` and raised. A stream that never reaches a ``finishReason`` on every
    candidate it opened, and carries no blocked ``promptFeedback``, is treated as a
    truncated response.
    """
    if not events:
        raise _stream_error("generate_google: stream carried no events")
    response: dict[str, pydantic.JsonValue] = {}
    candidates: dict[int, dict[str, pydantic.JsonValue]] = {}
    saw_candidates = False
    seen_indices: set[int] = set()
    finished_indices: set[int] = set()
    blocked = False
    for event in events:
        error = event.get("error")
        if isinstance(error, dict):
            code = error.get("code")
            status = code if isinstance(code, int) and 400 <= code < 600 else 500
            raise _StreamAssemblyError(status, {"error": error})
        prompt_feedback = event.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and isinstance(
            prompt_feedback.get("blockReason"), str
        ):
            blocked = True
        for key, value in event.items():
            if key != "candidates":
                response[key] = value
                continue
            saw_candidates = True
            for candidate in _json_dicts(value):
                index = candidate.get("index")
                index = index if isinstance(index, int) else 0
                seen_indices.add(index)
                if isinstance(candidate.get("finishReason"), str):
                    finished_indices.add(index)
                _merge_google_candidate(
                    candidates.setdefault(index, {"index": index}), candidate
                )
    if saw_candidates:
        ordered_candidates: list[pydantic.JsonValue] = [
            candidates[i] for i in sorted(candidates)
        ]
        response["candidates"] = ordered_candidates
    if not blocked and (not seen_indices or finished_indices != seen_indices):
        raise _stream_error(
            "generate_google: stream ended before every candidate reached a finishReason"
        )
    return response


def _merge_google_candidate(
    merged: dict[str, pydantic.JsonValue], candidate: dict[str, pydantic.JsonValue]
) -> None:
    for key, value in candidate.items():
        if key != "content":
            merged[key] = value
            continue
        content = value if isinstance(value, dict) else {}
        merged_content = merged.setdefault(
            "content", {"role": content.get("role", "model"), "parts": []}
        )
        if not isinstance(merged_content, dict):
            continue
        if isinstance(content.get("role"), str):
            merged_content["role"] = content["role"]
        merged_parts = merged_content.setdefault("parts", [])
        if not isinstance(merged_parts, list):
            continue
        for part in _json_dicts(content.get("parts")):
            last = merged_parts[-1] if merged_parts else None
            text = part.get("text")
            last_text = last.get("text") if isinstance(last, dict) else None
            if (
                isinstance(text, str)
                and isinstance(last, dict)
                and isinstance(last_text, str)
                and {k: v for k, v in last.items() if k != "text"}
                == {k: v for k, v in part.items() if k != "text"}
            ):
                last["text"] = last_text + text
            else:
                merged_parts.append(dict(part))


# ---------------------------------------------------------------------------------------
# Confinement: one rule at every place a request declares tools.


class _ToolKind(enum.Enum):
    """What a declared tool is, for the confinement rule."""

    CLIENT = "client"  # a function or custom tool the client executes
    NAMESPACE = "namespace"  # a Responses client container of function tools
    CLIENT_TOOL_SEARCH = (
        "client-tool-search"  # {"type": "tool_search", "execution": "client"}
    )
    SERVER = "server"  # anything the provider runs


type _Classifier = Callable[
    [dict[str, pydantic.JsonValue]], tuple[_ToolKind, str | None]
]


def _anthropic_tool(
    tool: dict[str, pydantic.JsonValue],
) -> tuple[_ToolKind, str | None]:
    """An Anthropic tool: custom when it has no ``type`` or ``type: "custom"``.

    A server tool (web_search_*, web_fetch_*, code_execution_*, computer_*, bash_*,
    text_editor_*, memory_*, ...) always names its type.
    """
    ttype = tool.get("type")
    if ttype is None or ttype == "custom":
        return _ToolKind.CLIENT, _str_or_none(tool.get("name"))
    return _ToolKind.SERVER, str(ttype)


def _completions_tool(
    tool: dict[str, pydantic.JsonValue],
) -> tuple[_ToolKind, str | None]:
    """A Chat Completions tool: a client ``function`` or ``custom`` tool, else a server tool."""
    ttype = tool.get("type")
    if ttype in ("function", "custom"):
        inner = tool.get(str(ttype))
        name = inner.get("name") if isinstance(inner, dict) else tool.get("name")
        return _ToolKind.CLIENT, _str_or_none(name)
    return _ToolKind.SERVER, str(ttype) if ttype is not None else "untyped"


def _responses_tool(
    tool: dict[str, pydantic.JsonValue],
) -> tuple[_ToolKind, str | None]:
    """A Responses tool: function/custom, a namespace, a client tool_search, else a server tool."""
    ttype = tool.get("type")
    name = _str_or_none(tool.get("name"))
    if ttype in ("function", "custom"):
        return _ToolKind.CLIENT, name
    if ttype == "namespace":
        return _ToolKind.NAMESPACE, name
    if ttype == "tool_search" and tool.get("execution") == "client":
        return _ToolKind.CLIENT_TOOL_SEARCH, "tool_search"
    return _ToolKind.SERVER, str(ttype) if ttype is not None else "untyped"


def _confine_tool_list(
    tools: list[pydantic.JsonValue],
    policy: RelayPolicy,
    classify: _Classifier,
) -> tuple[list[pydantic.JsonValue], list[str]]:
    """The tools of one declaration site that the policy keeps, and what it stripped."""
    stripped: list[str] = []
    kept: list[pydantic.JsonValue] = []
    for tool in tools:
        if not isinstance(tool, dict):
            stripped.append("tool:malformed")
            continue
        kind, name = classify(tool)
        match kind:
            case _ToolKind.SERVER:
                stripped.append(f"server-tool:{name}")
            case _ToolKind.CLIENT_TOOL_SEARCH:
                kept.append(tool)
            case _ToolKind.CLIENT:
                if policy.permits_tool(name):
                    kept.append(tool)
                else:
                    stripped.append(f"tool:{name}")
            case _ToolKind.NAMESPACE:
                namespace, namespace_stripped = _confine_namespace(tool, name, policy)
                stripped += namespace_stripped
                if namespace is not None:
                    kept.append(namespace)
    return kept, stripped


def _confine_namespace(
    namespace: dict[str, pydantic.JsonValue], name: str | None, policy: RelayPolicy
) -> tuple[dict[str, pydantic.JsonValue] | None, list[str]]:
    """A Responses namespace as the policy keeps it, or ``None`` when it is stripped.

    Its nested server tools are always stripped; each inner function or custom tool is
    kept when ``RelayPolicy.permits_namespaced_tool`` admits it, and every other inner
    entry is stripped. A namespace left with no tool is stripped.
    """
    stripped: list[str] = []
    kept: list[pydantic.JsonValue] = []
    inner = namespace.get("tools")
    for tool in inner if isinstance(inner, list) else []:
        if not isinstance(tool, dict):
            stripped.append(f"tool:{name}/malformed")
            continue
        kind, tool_name = _responses_tool(tool)
        if kind is _ToolKind.SERVER:
            stripped.append(f"server-tool:{tool_name}")
        elif kind is _ToolKind.CLIENT and policy.permits_namespaced_tool(
            name, tool_name
        ):
            kept.append(tool)
        else:
            stripped.append(f"tool:{name}/{tool_name}")
    if not kept:
        return None, [*stripped, f"namespace:{name}"]
    return {**namespace, "tools": kept}, stripped


def _confine_body_tools(
    body: dict[str, pydantic.JsonValue], policy: RelayPolicy, classify: _Classifier
) -> list[str]:
    """Confine ``body['tools']`` in place; an emptied list is removed."""
    tools = body.get("tools")
    if not isinstance(tools, list):
        return []
    kept, stripped = _confine_tool_list(tools, policy, classify)
    if kept:
        body["tools"] = kept
    else:
        body.pop("tools", None)
    return stripped


def _drop_keys(body: dict[str, pydantic.JsonValue], keys: tuple[str, ...]) -> list[str]:
    dropped: list[str] = []
    for key in keys:
        if key in body:
            del body[key]
            dropped.append(key)
    return dropped


def _references_account_file(block: dict[str, pydantic.JsonValue]) -> bool:
    """Whether a content block references a file in the provider account.

    Anthropic ``{"source": {"type": "file", "file_id": ...}}`` (documents, images, a
    container upload's ``file_id``), Chat Completions ``{"type": "file", "file":
    {"file_id": ...}}``, Responses ``input_file``/``input_image`` with a ``file_id``, and
    Gemini ``fileData`` parts.
    """
    if "file_id" in block or "fileData" in block or "file_data" in block:
        return True
    for key in ("source", "file", "image_url"):
        inner = block.get(key)
        if isinstance(inner, dict) and (
            inner.get("type") == "file" or "file_id" in inner
        ):
            return True
    return False


def _block_label(block: dict[str, pydantic.JsonValue]) -> str:
    kind = block.get("type")
    if isinstance(kind, str):
        return kind
    return "fileData" if ("fileData" in block or "file_data" in block) else "untyped"


def _strip_file_blocks(
    content: pydantic.JsonValue,
) -> tuple[pydantic.JsonValue, list[str]]:
    """``content`` without the blocks that reference an account file, and their labels.

    Descends into nested ``content`` lists (an Anthropic ``tool_result``'s) and a
    Responses ``function_call_output``'s ``output`` list; a block's own fields (a tool
    call's arguments) are never read, so a tool argument named ``file_id`` is untouched.
    """
    if not isinstance(content, list):
        return content, []
    stripped: list[str] = []
    kept: list[pydantic.JsonValue] = []
    for block in content:
        if not isinstance(block, dict):
            kept.append(block)
            continue
        if _references_account_file(block):
            stripped.append(f"content:{_block_label(block)}")
            continue
        for key in ("content", "output"):
            if isinstance(block.get(key), list):
                inner, inner_stripped = _strip_file_blocks(block[key])
                if inner_stripped:
                    block = {**block, key: inner}
                    stripped += inner_stripped
        kept.append(block)
    return kept, stripped


def _strip_message_files(
    body: dict[str, pydantic.JsonValue], messages_key: str, content_key: str
) -> list[str]:
    """Strip account-file blocks from each message's content list, in place."""
    messages = body.get(messages_key)
    if not isinstance(messages, list):
        return []
    stripped: list[str] = []
    rewritten: list[pydantic.JsonValue] = []
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get(content_key), list):
            content, message_stripped = _strip_file_blocks(message[content_key])
            if message_stripped:
                message = {**message, content_key: content}
                stripped += message_stripped
        rewritten.append(message)
    if stripped:
        body[messages_key] = rewritten
    return stripped


def _confine_anthropic(
    body: dict[str, pydantic.JsonValue], policy: RelayPolicy
) -> list[str]:
    """Apply the confinement rule to an Anthropic Messages request in place."""
    stripped = _confine_body_tools(body, policy, _anthropic_tool)
    stripped += _drop_keys(body, ("mcp_servers", "container"))
    stripped += _strip_message_files(body, "messages", "content")
    return stripped


def _confine_openai_completions(
    body: dict[str, pydantic.JsonValue], policy: RelayPolicy
) -> list[str]:
    """Apply the confinement rule to a Chat Completions request in place."""
    stripped = _confine_body_tools(body, policy, _completions_tool)
    stripped += _drop_keys(body, ("tool_resources", "mcp_servers", "container"))
    stripped += _strip_message_files(body, "messages", "content")
    return stripped


def _confine_openai_responses(
    body: dict[str, pydantic.JsonValue], policy: RelayPolicy
) -> list[str]:
    """Apply the confinement rule to a Responses request in place.

    Codex 0.144 and later declares its tools in ``additional_tools`` input items, and a
    client ``tool_search``'s results declare more in ``tool_search_output`` items: the
    rule applies to every such item's ``tools`` as it does to the top-level list. Those
    items stay in place with their kept tools (a ``tool_search_output`` answers a call by
    its id, so removing it would orphan the call).
    """
    stripped = _confine_body_tools(body, policy, _responses_tool)
    stripped += _drop_keys(body, ("tool_resources", "mcp_servers", "container"))
    items = body.get("input")
    if isinstance(items, list):
        rewritten: list[pydantic.JsonValue] = []
        for item in items:
            confined, item_stripped = _confine_responses_item(item, policy)
            rewritten.append(confined)
            stripped += item_stripped
        body["input"] = rewritten
    return stripped


def _confine_responses_item(
    item: pydantic.JsonValue, policy: RelayPolicy
) -> tuple[pydantic.JsonValue, list[str]]:
    """One Responses input item as the confinement rule keeps it, and what it stripped."""
    if not isinstance(item, dict):
        return item, []
    if item.get("type") in ("additional_tools", "tool_search_output"):
        declared = item.get("tools")
        if not isinstance(declared, list):
            return item, []
        kept, stripped = _confine_tool_list(declared, policy, _responses_tool)
        confined: dict[str, pydantic.JsonValue] = {**item, "tools": kept}
        return confined, stripped
    item_stripped: list[str] = []
    rewritten: dict[str, pydantic.JsonValue] = dict(item)
    for key in ("content", "output"):
        value = rewritten.get(key)
        if isinstance(value, list):
            content, key_stripped = _strip_file_blocks(value)
            if key_stripped:
                rewritten[key] = content
                item_stripped += key_stripped
    return (rewritten if item_stripped else item), item_stripped


def _confine_google(
    body: dict[str, pydantic.JsonValue], policy: RelayPolicy
) -> list[str]:
    """Apply the confinement rule to a Gemini request in place.

    A Gemini tool entry's ``functionDeclarations`` are client tools; every other key of the
    entry (``googleSearch``, ``codeExecution``, ``urlContext``, ...) is a server tool.
    """
    stripped: list[str] = []
    tools = body.get("tools")
    if isinstance(tools, list):
        kept_tools: list[pydantic.JsonValue] = []
        for tool in tools:
            if not isinstance(tool, dict):
                stripped.append("tool:malformed")
                continue
            stripped += [
                f"server-tool:{key}" for key in tool if key != "functionDeclarations"
            ]
            declarations = tool.get("functionDeclarations")
            if not isinstance(declarations, list):
                continue
            kept, declaration_stripped = _confine_tool_list(
                declarations,
                policy,
                lambda declaration: (
                    _ToolKind.CLIENT,
                    _str_or_none(declaration.get("name")),
                ),
            )
            stripped += declaration_stripped
            if kept:
                kept_tools.append({"functionDeclarations": kept})
        if kept_tools:
            body["tools"] = kept_tools
        else:
            body.pop("tools", None)
    stripped += _strip_message_files(body, "contents", "parts")
    return stripped


def _str_or_none(value: pydantic.JsonValue) -> str | None:
    return value if isinstance(value, str) else None


# ---------------------------------------------------------------------------------------
# Upstream headers and responses.


def _upstream_headers(
    provider: _Provider,
    target_headers: Mapping[str, str],
    incoming: Mapping[str, str] | None,
    policy: RelayPolicy,
) -> tuple[dict[str, str], list[str]]:
    """Build a safe upstream header set from host credentials and admitted client metadata."""
    headers = dict(target_headers)
    if provider is not _Provider.ANTHROPIC:
        return headers, []
    version = _header_value(incoming, "anthropic-version") or DEFAULT_ANTHROPIC_VERSION
    _require_ascii("anthropic-version", version)
    headers["anthropic-version"] = version
    betas, dropped = _forwarded_betas(incoming, policy)
    if betas:
        _require_ascii("anthropic-beta", betas)
        headers["anthropic-beta"] = betas
    return headers, dropped


def _forwarded_betas(
    incoming: Mapping[str, str] | None, policy: RelayPolicy
) -> tuple[str, list[str]]:
    """The ``anthropic-beta`` header to forward and the values dropped.

    With no allowlist the client's header is forwarded unchanged; with one, only its
    listed values pass, comma-joined, and each other value is recorded as dropped.
    """
    raw = _header_value(incoming, "anthropic-beta")
    if raw is None:
        return "", []
    if policy.allowed_betas is None:
        return raw, []
    kept: list[str] = []
    dropped: list[str] = []
    for value in (part.strip() for part in raw.split(",")):
        if not value:
            continue
        if value in policy.allowed_betas:
            kept.append(value)
        else:
            dropped.append(f"anthropic-beta:{value}")
    return ",".join(kept), dropped


def _require_ascii(name: str, value: str) -> None:
    if not value.isascii() or not value.isprintable():
        raise _RejectedRequest(f"{name} header is not printable ASCII")


def _header_value(incoming: Mapping[str, str] | None, name: str) -> str | None:
    if not incoming:
        return None
    for key, value in incoming.items():
        if key.lower() == name:
            return value
    return None


def _response_body(response: httpx.Response) -> pydantic.JsonValue:
    # A body that is not JSON (pydantic's ValidationError is a ValueError) is kept as text.
    try:
        return _JSON_VALUE.validate_python(response.json())
    except ValueError:
        return response.text


def _recorded_response_headers(
    headers: httpx.Headers, names: frozenset[str]
) -> dict[str, str]:
    """The answer's headers that ``names`` name (case-insensitively), keyed by lowercase
    name; a header the answer sent more than once keeps its values comma-joined."""
    return {
        name: headers[name]
        for name in sorted({name.lower() for name in names})
        if name in headers
    }


def _upstream_message(method: str, status: int | None, body: pydantic.JsonValue) -> str:
    """The gateway's own ``error.message`` when it gave one, else a status summary."""
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return f"{method}: gateway error (HTTP {status}): {message}"
    return f"{method}: gateway returned HTTP {status}"


def _error_payload(
    status: int | None, message: str, body: pydantic.JsonValue | None
) -> dict[str, pydantic.JsonValue]:
    payload: dict[str, pydantic.JsonValue] = {"status": status, "message": message}
    if body is not None:
        payload["body"] = body
    return payload
