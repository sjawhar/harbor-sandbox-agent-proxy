from __future__ import annotations

import dataclasses
import datetime
import json
from pathlib import Path
from typing import Literal

import inspect_ai.event
import inspect_ai.model

from harbor_sandbox_agent_proxy.outcome import (
    JsonOutcomeSink,
    RelayOutcome,
    TrialIdentity,
)
from harbor_sandbox_agent_proxy.relay import RecordedByteCapReceipt


def _outcome(
    *,
    mode: Literal["relay", "runner-loop"],
    runner_atif: Path | None,
    sha256: str | None,
) -> RelayOutcome:
    return RelayOutcome(
        mode=mode,
        calls=[],
        events=[],
        conversation=None,
        answered_agent_calls=0,
        counts={
            "agent_calls": 0,
            "verifier_calls": 0,
            "failed_calls": 0,
            "refused_calls": 0,
            "unconverted_calls": 0,
            "unanswered_calls": 0,
        },
        dropped_betas=frozenset({"experimental"}) if mode == "relay" else frozenset(),
        refusal_reason=(
            "the agent made no answered model call through the relay"
            if mode == "relay"
            else None
        ),
        proxy_exit=None,
        runner_atif=runner_atif,
        runner_atif_sha256=sha256,
        record_error=None,
    )


def test_relay_outcome_keeps_relay_and_runner_loop_results_distinct() -> None:
    relay = _outcome(mode="relay", runner_atif=None, sha256=None)
    runner_loop = _outcome(
        mode="runner-loop",
        runner_atif=Path("/tmp/runner/trajectory.json"),
        sha256="a" * 64,
    )

    assert relay.mode == "relay"
    assert relay.refusal_reason is not None
    assert runner_loop.mode == "runner-loop"
    assert runner_loop.runner_atif == Path("/tmp/runner/trajectory.json")
    assert runner_loop.runner_atif_sha256 == "a" * 64
    assert relay.terminal_receipts == ()
    assert runner_loop.terminal_receipts == ()


async def test_json_outcome_sink_writes_redacted_inspect_events(
    tmp_path: Path,
) -> None:
    secret = "host-key-not-for-sandbox"
    trial = TrialIdentity(name="trial-1", directory=tmp_path)
    sink = JsonOutcomeSink(trial, protected=lambda: frozenset({secret}))
    now = datetime.datetime.now(datetime.UTC)
    event = inspect_ai.event.ModelEvent(
        model="anthropic/claude-test",
        input=[],
        tools=[],
        tool_choice="none",
        config=inspect_ai.model.GenerateConfig(),
        output=inspect_ai.model.ModelOutput(model="claude-test", choices=[]),
        metadata={"host_key": secret},
        timestamp=now,
        completed=now,
    )
    await sink.record(event)

    outcome = _outcome(mode="relay", runner_atif=None, sha256=None)
    await sink.close(
        RelayOutcome(
            **{
                **outcome.__dict__,
                "events": [event],
            }
        )
    )

    written = json.loads(
        (tmp_path / "sandbox-agent-proxy" / "outcome.json").read_text(encoding="utf-8")
    )
    assert written["trial"] == "trial-1"
    assert written["mode"] == "relay"
    assert written["events"][0]["model"] == "anthropic/claude-test"
    assert written["events"][0]["metadata"] == {"host_key": "[REDACTED]"}


async def test_json_outcome_sink_writes_nothing_for_a_pending_event(
    tmp_path: Path,
) -> None:
    """The default sink is an outcome file, written whole on close from the completed
    events, so a pending event leaves no file behind."""
    sink = JsonOutcomeSink(
        TrialIdentity(name="trial-1", directory=tmp_path), protected=frozenset
    )
    event = inspect_ai.event.ModelEvent(
        model="anthropic/claude-test",
        input=[],
        tools=[],
        tool_choice="none",
        config=inspect_ai.model.GenerateConfig(),
        output=inspect_ai.model.ModelOutput(model="claude-test", choices=[]),
        pending=True,
    )

    await sink.started(event)

    assert list(tmp_path.iterdir()) == []


async def test_json_outcome_sink_serializes_only_the_five_receipt_scalars(
    tmp_path: Path,
) -> None:
    sink = JsonOutcomeSink(
        TrialIdentity(name="trial-1", directory=tmp_path), protected=lambda: ()
    )
    outcome = dataclasses.replace(
        _outcome(mode="relay", runner_atif=None, sha256=None),
        terminal_receipts=(
            RecordedByteCapReceipt(
                phase="agent", time=123.5, recorded_bytes=2048, cap=1024
            ),
            RecordedByteCapReceipt(
                phase="verifier", time=124.5, recorded_bytes=3072, cap=1024
            ),
        ),
    )

    await sink.close(outcome)

    written = json.loads(
        (tmp_path / "sandbox-agent-proxy" / "outcome.json").read_text(encoding="utf-8")
    )
    assert written["terminal_receipts"] == [
        {
            "kind": "relay_recorded_cap",
            "phase": "agent",
            "time": 123.5,
            "recorded_bytes": 2048,
            "cap": 1024,
        },
        {
            "kind": "relay_recorded_cap",
            "phase": "verifier",
            "time": 124.5,
            "recorded_bytes": 3072,
            "cap": 1024,
        },
    ]
