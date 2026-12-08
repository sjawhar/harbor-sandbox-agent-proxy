"""Cancellation-safe budget and trial relay close, and measured empty-prefix credit."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import pytest

from harbor_sandbox_agent_proxy import budget as mod
from harbor_sandbox_agent_proxy.config import RelayConfig
from harbor_sandbox_agent_proxy.outcome import TrialIdentity
from harbor_sandbox_agent_proxy.routing import Route
from harbor_sandbox_agent_proxy.trial_relay import TrialRelay
from tests.budget_replay import replay
from tests.test_budget import body, budget, measured, settings
from tests.test_trial_relay import _CONNECTION, _Sink


async def _offline_route(call: object) -> Route:
    del call
    return Route("https://offline.test", {}, "m")


async def _hold(stop: asyncio.Event) -> None:
    await stop.wait()


def _budgeted_relay(
    tmp_path: Path, grace: float
) -> tuple[TrialRelay, mod.TrialBudget, asyncio.Event, asyncio.Task[None]]:
    """A usage-mode trial relay with a budget and a stand-in proxy task to stop."""
    relay = TrialRelay(
        TrialIdentity("trusted-trial", tmp_path),
        RelayConfig(
            declared_models=("m",),
            record="usage",
            token_budget=settings(close_grace_seconds=grace),
        ),
        _offline_route,
        _Sink(),
        _CONNECTION,
    )
    assert relay.budget is not None
    proxy_stop = asyncio.Event()
    proxy_task = asyncio.create_task(_hold(proxy_stop))
    relay._proxy_stop, relay._proxy_task = proxy_stop, proxy_task
    return relay, relay.budget, proxy_stop, proxy_task


def _observe_close_begin(b: mod.TrialBudget) -> asyncio.Event:
    """An event set once the budget journals ``close_begin``."""
    closing = asyncio.Event()
    append = b._append

    def observe(kind: str, **fields: Any) -> None:
        append(kind, **fields)
        if kind == "close_begin":
            closing.set()

    b._append = observe
    return closing


async def _close_while_admitted(
    b: mod.TrialBudget,
    close: Callable[[], Coroutine[Any, Any, Any]],
    mode: str,
    release: asyncio.Event,
) -> tuple[Any, BaseException | None]:
    """Close twice while one handler holds an admission, cancel the first closer (and,
    for ``cancel_all_then_retry``, the second, then close again); return the close
    result and how the handler ended."""
    ready = asyncio.Event()
    closing = _observe_close_begin(b)

    async def handler() -> None:
        a = await b.admit(b.prepare("anthropic", "m", body()), "handler")
        ready.set()
        try:
            await release.wait()
        finally:
            b.settle(a, measured(10, 1))

    worker = asyncio.create_task(handler())
    first = other = None
    try:
        await ready.wait()
        first = asyncio.create_task(close())
        await closing.wait()
        other = asyncio.create_task(close())
        await asyncio.sleep(0)
        first.cancel()
        if mode == "cancel_all_then_retry":
            other.cancel()
        cancelled = await asyncio.gather(first, return_exceptions=True)
        assert isinstance(cancelled[0], asyncio.CancelledError)
        if mode != "forced_after_first_cancel":
            release.set()
        if mode == "cancel_all_then_retry":
            await asyncio.gather(other, return_exceptions=True)
            result = await close()
        else:
            result = await other
        return result, (await asyncio.gather(worker, return_exceptions=True))[0]
    finally:
        release.set()
        await asyncio.gather(worker, return_exceptions=True)
        for task in (first, other):
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("layer", ["budget", "relay"])
@pytest.mark.parametrize(
    "mode", ["cancel_first", "cancel_all_then_retry", "forced_after_first_cancel"]
)
async def test_caller_cancellation_cannot_own_shutdown_lifetime(tmp_path, layer, mode):
    grace = 0.02 if mode.startswith("forced") else 1
    proxy: tuple[asyncio.Event, asyncio.Task[None]] | None = None
    close: Callable[[], Coroutine[Any, Any, Any]]
    if layer == "relay":
        r, b, proxy_stop, proxy_task = _budgeted_relay(tmp_path, grace)
        close, proxy = r.close, (proxy_stop, proxy_task)
    else:
        b = budget(tmp_path, close_grace_seconds=grace)
        close = b.close_out
    release = asyncio.Event()
    try:
        result, handler_result = await _close_while_admitted(b, close, mode, release)
        if mode == "forced_after_first_cancel":
            assert isinstance(handler_result, asyncio.CancelledError)
        else:
            assert handler_result is None
        record = result.budget if layer == "relay" else result
        assert record["complete"] and b._lock.closed and b.lifecycle == "closed"
        assert await close() is result
        assert mod.read_budget(tmp_path)["complete"]
        kinds = [
            json.loads(line)["kind"] for line in b.journal_path.read_text().splitlines()
        ]
        assert kinds.count("close_begin") == kinds.count("close") == 1
        if proxy is not None:
            assert proxy[0].is_set() and proxy[1].done()
    finally:
        if proxy is not None:
            proxy[0].set()
            await proxy[1]
        b.release_writer()


@pytest.mark.asyncio
async def test_real_close_failure_is_shared_without_restarting_journal(tmp_path):
    b = budget(tmp_path)
    append = b._append
    failure = OSError("injected close write failure")

    def fail(kind, **fields):
        if kind == "close":
            raise failure
        append(kind, **fields)

    b._append = fail
    results = await asyncio.gather(b.close_out(), b.close_out(), return_exceptions=True)
    assert results[0] is results[1] is failure
    with pytest.raises(OSError) as later:
        await b.close_out()
    assert later.value is failure and b._lock.closed
    kinds = [
        json.loads(line)["kind"] for line in b.journal_path.read_text().splitlines()
    ]
    assert kinds.count("close_begin") == 1 and "close" not in kinds
    assert not mod.read_budget(tmp_path)["complete"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credit,expected", [("eligible", [101, 1, 11]), ("none", [101, 101, 111])]
)
async def test_root_only_reroll_and_first_message_match_the_replay(
    tmp_path, credit, expected
):
    cfg = settings()
    cfg.profiles["m"].credit = credit
    b = mod.TrialBudget(cfg, tmp_path, "trusted-trial")
    rows, charges = [], []
    first_message = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "question"}],
    }
    for i, messages in enumerate(([], [], [first_message])):
        request = {
            "model": "m",
            "instructions": "system " + "x" * 200,
            "input": messages,
            "max_output_tokens": 10,
        }
        plan = b.prepare("openai-responses", "m", request)
        # Admission still reserves the entire final body, independent of prefix credit.
        assert plan.r_in == len(plan.wire) and plan.r_out == 10
        a = await b.admit(plan, str(i))
        n = 110 if messages else 100
        facts = b.settle(a, measured(n, 1))
        charges.append(facts["charge"])
        rows.append(
            dict(
                admit_seq=i + 1,
                model="m",
                dialect="openai-responses",
                profile=cfg.profiles["m"].id,
                credit=credit,
                root={"model": "m", "instructions": request["instructions"]},
                messages=messages,
                n=n,
                o=1,
                committed_charge=facts["charge"],
            )
        )
    await b.close_out()
    assert charges == expected
    result = replay(rows)
    assert result["passed"] and result["charges"] == expected
    assert b.record()["forks"] == 0


@pytest.mark.asyncio
async def test_empty_prefix_credit_never_crosses_roots(tmp_path):
    b = budget(tmp_path)
    charges = []
    for i, instructions in enumerate(("a" * 200, "b" * 200)):
        request = {
            "model": "m",
            "instructions": instructions,
            "input": [],
            "max_output_tokens": 10,
        }
        a = await b.admit(b.prepare("openai-responses", "m", request), str(i))
        charges.append(b.settle(a, measured(100, 1))["charge"])
    assert charges == [101, 101]
    await b.close_out()


@pytest.mark.asyncio
async def test_budget_close_survives_a_cancelled_owner_and_forced_cleanup(
    tmp_path,
):
    b = budget(tmp_path, close_grace_seconds=0.1)
    admitted, release = asyncio.Event(), asyncio.Event()

    async def handler():
        a = await b.admit(b.prepare("anthropic", "m", body()), "handler")
        admitted.set()
        try:
            await release.wait()
        finally:
            b.settle(a, measured(10, 1))

    worker = asyncio.create_task(handler())
    await admitted.wait()
    owner = asyncio.create_task(b.close_out())
    await asyncio.sleep(0)
    waiter = asyncio.create_task(b.close_out())
    await asyncio.sleep(0)
    owner.cancel()
    owner_result, waiter_result = await asyncio.gather(
        owner, waiter, return_exceptions=True
    )
    release.set()
    worker_result = (await asyncio.gather(worker, return_exceptions=True))[0]
    assert worker_result is None or isinstance(worker_result, asyncio.CancelledError)
    retry = await b.close_out()
    recovered = mod.read_budget(tmp_path)
    assert isinstance(owner_result, asyncio.CancelledError)
    assert isinstance(waiter_result, dict) and waiter_result["complete"]
    assert retry is waiter_result and recovered["complete"]
    assert b._lock.closed and b.lifecycle == "closed"


@pytest.mark.asyncio
async def test_trial_close_survives_a_cancelled_owner_and_stops_the_proxy(tmp_path):
    r, b, proxy_stop, proxy_task = _budgeted_relay(tmp_path, 0.1)
    admitted, release = asyncio.Event(), asyncio.Event()

    async def handler():
        a = await b.admit(b.prepare("anthropic", "m", body()), "handler")
        admitted.set()
        await release.wait()
        b.settle(a, measured(10, 1))

    worker = asyncio.create_task(handler())
    await admitted.wait()
    owner = asyncio.create_task(r.close())
    await asyncio.sleep(0)
    other = asyncio.create_task(r.close())
    await asyncio.sleep(0)
    owner.cancel()
    results = await asyncio.gather(owner, other, return_exceptions=True)
    release.set()
    worker_result = (await asyncio.gather(worker, return_exceptions=True))[0]
    assert worker_result is None or isinstance(worker_result, asyncio.CancelledError)
    retry = await r.close()
    assert isinstance(results[0], asyncio.CancelledError)
    outcome = results[1]
    assert not isinstance(outcome, BaseException)
    assert outcome.budget is not None and outcome.budget["complete"]
    assert retry is outcome
    assert proxy_stop.is_set() and proxy_task.done()
    assert b._lock.closed and b.lifecycle == "closed"
    assert mod.read_budget(tmp_path)["complete"]
