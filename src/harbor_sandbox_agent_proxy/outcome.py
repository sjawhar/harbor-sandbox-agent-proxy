"""Portable relay records and the default redacted JSON event sink."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import inspect_ai.event

if TYPE_CHECKING:
    from inspect_ai.model import ChatMessage

    from .relay import RecordedByteCapReceipt, RelayCall


@dataclasses.dataclass(frozen=True)
class TrialIdentity:
    """The trial identity known to package event sinks."""

    name: str
    directory: Path


@dataclasses.dataclass(frozen=True)
class RelayOutcome:
    """The complete result of one relay or runner-loop lifecycle.

    Relay mode owns the recorded sandbox proxy calls and selected conversation. A
    runner-loop agent has no sandbox proxy; its host-side trajectory is retained
    separately, before Harbor synchronizes the trial directory.

    ``counts`` holds ``agent_calls`` and ``verifier_calls`` (the recorded calls of each
    phase), ``refused_calls`` (a refused caller, which has no event),
    ``unconverted_calls`` (a call whose caller got the gateway's answer, but whose request
    or response does not convert), ``failed_calls`` (every other call with an errored
    event) and ``unanswered_calls`` (a call the relay forwarded that the gateway had not
    answered when the trial ended, which has no call record). ``answered_agent_calls``
    counts the answered agent calls whose event converted, so it leaves out each
    unconverted call; in full recording, these are the calls the conversation selector
    saw.
    """

    mode: Literal["relay", "runner-loop"]
    calls: list[RelayCall]
    events: list[inspect_ai.event.Event]
    conversation: list[ChatMessage] | None
    answered_agent_calls: int
    counts: Mapping[str, int]
    dropped_betas: frozenset[str]
    refusal_reason: str | None
    proxy_exit: Mapping[str, object] | None
    runner_atif: Path | None
    runner_atif_sha256: str | None
    record_error: str | None
    terminal_receipts: tuple[RecordedByteCapReceipt, ...] = ()


class EventSink(Protocol):
    """Receive the Inspect events and completed outcome for one trial.

    ``started`` receives a pending event (``pending`` true) when the work it stands for
    begins: a model call the relay is about to forward, a tool call an answered agent
    call proposed or a bridged tool the agent runs, a sandbox command or file transfer
    Harbor makes. ``record`` receives each completed event; one that completes a pending
    event has the same ``uuid`` and replaces it, and every pending event is completed by
    the time ``close`` is called. A later ``record`` with the same ``uuid`` supersedes an
    earlier completed one: the end of the agent's turn completes what it left running as
    an error, and a call or tool that finishes after all completes it again. An event
    that had no pending one reaches ``record`` alone. ``close`` receives the outcome
    once; its ``events`` hold each event's last revision, where its first one was.

    A sink must not call back into the relay (``TrialRelay.record``, ``close`` or
    ``end_agent_phase``) from these methods: the relay writes the errors a turn or the
    trial ends with while it holds a lock that those wait for, so such a call would
    never return.
    """

    async def started(self, event: inspect_ai.event.Event) -> None: ...

    async def record(self, event: inspect_ai.event.Event) -> None: ...

    async def close(self, outcome: RelayOutcome) -> None: ...


@dataclasses.dataclass
class JsonOutcomeSink:
    """Write a redacted, self-contained package outcome beneath a trial directory."""

    trial: TrialIdentity
    protected: Callable[[], Collection[str]]

    async def started(self, event: inspect_ai.event.Event) -> None:
        """Accept a pending event; the outcome holds only completed events."""
        del event

    async def record(self, event: inspect_ai.event.Event) -> None:
        """Accept a live event; the completed outcome supplies the persisted event list."""
        del event

    async def close(self, outcome: RelayOutcome) -> None:
        destination = self.trial.directory / "sandbox-agent-proxy" / "outcome.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "trial": self.trial.name,
            "mode": outcome.mode,
            "calls": [call.model_dump(mode="json") for call in outcome.calls],
            "terminal_receipts": [
                dataclasses.asdict(receipt) for receipt in outcome.terminal_receipts
            ],
            "events": [event.model_dump(mode="json") for event in outcome.events],
            "counts": dict(outcome.counts),
            "conversation": (
                None
                if outcome.conversation is None
                else [
                    message.model_dump(mode="json") for message in outcome.conversation
                ]
            ),
            "answered_agent_calls": outcome.answered_agent_calls,
            "dropped_betas": sorted(outcome.dropped_betas),
            "refusal_reason": outcome.refusal_reason,
            "proxy_exit": outcome.proxy_exit,
            "runner_atif": (
                None if outcome.runner_atif is None else str(outcome.runner_atif)
            ),
            "runner_atif_sha256": outcome.runner_atif_sha256,
            "record_error": outcome.record_error,
        }
        destination.write_text(
            json.dumps(redact(payload, self.protected()), sort_keys=True),
            encoding="utf-8",
        )


def redact(value: object, secrets: Collection[str]) -> object:
    """``value`` with each of ``secrets`` replaced by ``[REDACTED]`` in every string it
    holds, in lists and dict values at any depth; dict keys are kept as they are."""
    if isinstance(value, str):
        result = value
        for secret in secrets:
            if secret:
                result = result.replace(secret, "[REDACTED]")
        return result
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {key: redact(item, secrets) for key, item in value.items()}
    return value
