"""A token budget that only observes: ``token_budget`` with ``enforce: false``.

A shadow runs the budget's accounting beside the baseline forwarding path and never
refuses, delays or changes a call. Every call the enforcing budget would have refused,
and every accounting or storage failure, becomes a ``would_refuse`` event in
``sandbox-agent-proxy/budget-shadow.jsonl``, beside a ``usage`` event per attempt.

One daemon thread, owned by the host, opens and writes every shadow file behind a
queue of at most 256 operations. Request handlers only enqueue: when the queue is full
an observation is dropped and counted, never a model call. After the proxy stops,
``close`` waits at most one second for the writer to drain; a final
``observation_status`` event reports drops, errors and a close timeout. Every failure
inside the shadow is caught and recorded, because a shadow never fails a call.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
import queue
import threading
from collections.abc import Callable, Collection
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pydantic

from .budget import (
    Attempt,
    BudgetRefused,
    Plan,
    ShadowBudgetProposal,
    TokenBudgetConfig,
    TrialBudget,
    serialize,
)
from .budget_usage import Measurement, UsageMeter
from .outcome import redact

logger = logging.getLogger(__name__)
_QUEUE_CAPACITY = 256
_CLOSE_TIMEOUT = 1.0


def _nothing() -> Collection[str]:
    return ()


@dataclasses.dataclass
class ShadowObservation:
    """One attempt the shadow admitted, filled in by the writer."""

    plan: Plan
    call_id: str
    attempt: int
    item: Attempt | None = None


class ShadowMeter(UsageMeter):
    """A meter whose failure to read an answer is recorded, never raised."""

    def __init__(
        self,
        observer: ShadowBudget,
        dialect: str,
        branches: int,
        streaming: bool,
        call_id: str,
        attempt: int,
    ) -> None:
        super().__init__(dialect, branches, streaming)
        self.observer: ShadowBudget = observer
        self.call_id: str = call_id
        self.attempt: int = attempt

    def observe(self, body: object) -> None:
        try:
            super().observe(body)
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.observer.failure("meter", error, self.call_id, self.attempt)

    def feed(self, event: dict[str, Any]) -> None:
        try:
            super().feed(event)
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.observer.failure("meter", error, self.call_id, self.attempt)

    def measurement(self) -> Measurement:
        try:
            return super().measurement()
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.observer.failure("meter", error, self.call_id, self.attempt)
            return Measurement()


class ShadowBudget:
    """Observe a trial's agent calls as a token budget would, without gating any."""

    def __init__(
        self,
        config: TokenBudgetConfig | ShadowBudgetProposal,
        directory: Path,
        trial: str,
        *,
        ledger: TrialBudget | None = None,
        protected: Callable[[], Collection[str]] = _nothing,
    ) -> None:
        self.config: TokenBudgetConfig | ShadowBudgetProposal = config.model_copy(
            deep=True, update={"enforce": False}
        )
        self.trial: str = trial
        self.path: Path = Path(directory) / "budget-shadow.jsonl"
        self.protected: Callable[[], Collection[str]] = protected
        self.last_event: dict[str, Any] | None = None
        self.last_refusal: dict[str, Any] | None = None
        self.log_error: str | None = None
        self.ledger: TrialBudget | None = ledger
        self.configuration_error: bool = False
        self.dropped_observations: int = 0
        self.observation_errors: int = 0
        self.close_timed_out: bool = False
        self._queue: queue.Queue[tuple[str, tuple[Any, ...], dict[str, Any]]] = (
            queue.Queue(maxsize=_QUEUE_CAPACITY)
        )
        self._ready: Future[None] = Future()
        self._done: Future[None] = Future()
        self._writer: threading.Thread = threading.Thread(
            target=self._run, name="budget-shadow-writer", daemon=True
        )
        self._check_policy()
        if ledger is not None and isinstance(self.config, TokenBudgetConfig):
            # The writer owns this ledger now: its failures are observations.
            ledger.on_error = None
            ledger.config = self.config
        try:
            self._writer.start()
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.observation_errors += 1
            self.log_error = type(error).__name__
            self._queue.shutdown(immediate=True)
            self._ready.set_result(None)
            self._done.set_result(None)

    def _check_policy(self) -> None:
        """Validate the proposal as the budget it would be if it enforced; an invalid
        one is recorded, and the shadow then only reports that it would refuse."""
        try:
            self.config = TokenBudgetConfig.model_validate(
                self.config.model_dump(mode="json")
            )
            TokenBudgetConfig.model_validate(
                {**self.config.model_dump(mode="json"), "enforce": True}
            )
        except pydantic.ValidationError as error:
            self.configuration_error = True
            self.log(
                "would_refuse",
                "configuration",
                reason="invalid_budget_config",
                error_type=type(error).__name__,
            )

    def _policy(self) -> TokenBudgetConfig | None:
        """The valid budget the shadow observes as, or ``None`` for an invalid one."""
        if self.configuration_error or not isinstance(self.config, TokenBudgetConfig):
            return None
        return self.config

    def _enqueue(self, operation: str, *args: Any, **kwargs: Any) -> bool:
        try:
            self._queue.put_nowait((operation, args, kwargs))
            return True
        except (queue.Full, queue.ShutDown):
            # No logging, filesystem access or wait on the request path.
            self.dropped_observations += 1
            return False

    def observation_status(self) -> dict[str, Any]:
        """In-memory coverage; a pending writer is not a durable complete record."""
        return dict(
            complete=self._done.done() and not self._lost(),
            dropped_observations=self.dropped_observations,
            observation_errors=self.observation_errors,
            log_error=self.log_error,
            writer_pending=not self._done.done(),
            close_timed_out=self.close_timed_out,
        )

    def _lost(self) -> bool:
        return bool(
            self.configuration_error
            or self.dropped_observations
            or self.observation_errors
            or self.log_error
            or self.close_timed_out
        )

    def _run(self) -> None:
        try:
            with asyncio.Runner() as runner:
                policy = self._policy()
                if self.ledger is None and policy is not None:
                    try:
                        self.ledger = TrialBudget(policy, self.path.parent, self.trial)
                    except Exception as error:  # noqa: BLE001 - a shadow never fails a call
                        self.failure("open", error)
                self._ready.set_result(None)
                self._serve(runner)
                runner.run(self._close_ledger())
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("writer", error)
        finally:
            self._queue.shutdown(immediate=True)
            if not self._ready.done():
                self._ready.set_result(None)
            status = self.observation_status()
            status.update(writer_pending=False, complete=not self._lost())
            self.log("observation_status", "close", **status)
            self._done.set_result(None)

    def _serve(self, runner: asyncio.Runner) -> None:
        """Run queued operations in order until the queue shuts down."""
        while True:
            try:
                operation, args, kwargs = self._queue.get()
            except queue.ShutDown:
                return
            try:
                if operation == "admit":
                    runner.run(self._admit(*args))
                elif operation == "settle":
                    self._settle(*args, **kwargs)
                else:
                    self._write_log(*args)
            except Exception as error:  # noqa: BLE001 - a shadow never fails a call
                self.failure(operation, error)

    def log(
        self,
        kind: str,
        stage: str,
        call_id: str | None = None,
        attempt: int | None = None,
        **fields: Any,
    ) -> None:
        """Write one shadow event, from the writer, or queue it from anywhere else."""
        event = dict(
            version=1,
            kind=kind,
            stage=stage,
            trial=self.trial,
            call_id=call_id,
            attempt=attempt,
            **fields,
        )
        self.last_event = event
        if kind == "would_refuse":
            self.last_refusal = event
        if threading.current_thread() is self._writer:
            self._write_log(event)
        else:
            self._enqueue("log", event)

    def _write_log(self, event: dict[str, Any]) -> None:
        try:
            safe = redact(event, self.protected())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as stream:
                stream.write(serialize(safe) + b"\n")
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            # Host logging also stays on the writer: a slow handler is storage too.
            self.log_error = type(error).__name__
            try:
                logger.warning(
                    "Shadow budget log unavailable: stage=%s reason=%s error_type=%s",
                    event["stage"],
                    event.get("reason", event["kind"]),
                    self.log_error,
                )
            except Exception:  # noqa: BLE001 - a broken host log handler is ignored
                pass

    def failure(
        self,
        stage: str,
        error: BaseException,
        call_id: str | None = None,
        attempt: int | None = None,
    ) -> None:
        """Record ``error`` as a call the enforcing budget would have refused."""
        self.observation_errors += 1
        if isinstance(error, BudgetRefused):
            reason = error.code
        elif isinstance(error, OSError) or stage in (
            "open",
            "admit",
            "settle",
            "close",
        ):
            reason = "persistence_failed"
        else:
            reason = "shadow_error"
        self.log(
            "would_refuse",
            stage,
            call_id,
            attempt,
            reason=reason,
            error_type=type(error).__name__,
        )

    def surface(self, dialect: str, body: dict[str, Any], call_id: str) -> bool:
        """Whether the budget could bound ``body``'s shape; record it when not."""
        policy = self._policy()
        if policy is None:
            self.log(
                "would_refuse", "configuration", call_id, reason="invalid_budget_config"
            )
            return False
        try:
            from .budget_surface import validate_surface

            validate_surface(dialect, body, policy.max_schema_bytes)
            return True
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("surface", error, call_id)
            return False

    def prepare(
        self,
        dialect: str,
        model: str,
        body: dict[str, Any],
        call_id: str,
        *,
        profile_model: str | None = None,
    ) -> Plan | None:
        """The plan an enforcing budget would reserve for ``body``, as forwarded.

        The budget's output-limit and usage normalization apply only to a copy; the
        plan's ``wire`` and input reservation are those of the body actually sent.
        """
        policy = self._policy()
        if policy is None:
            self.log("would_refuse", "prepare", call_id, reason="invalid_budget_config")
            return None
        try:
            from .budget_surface import prepare

            plan = prepare(
                policy,
                dialect,
                model,
                copy.deepcopy(body),
                profile_model=profile_model,
            )
            wire = serialize(body)
            profile = policy.profiles[plan.model]
            r_in = (
                max(len(wire), profile.effective_input_tokens_max or 0)
                + profile.route_injected_tokens_max
            )
            return dataclasses.replace(plan, wire=wire, r_in=r_in)
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("prepare", error, call_id)
            return None

    def _would_refuse(self, ledger: TrialBudget, plan: Plan) -> tuple[str, str] | None:
        policy = self._policy()
        assert policy is not None  # the ledger only opens for a valid policy
        if ledger.lifecycle != "open":
            return "budget_closed", "closed"
        cause = ledger.latch_cause or ledger.admission_fence
        if cause:
            return "token_budget", cause
        if ledger.spent + ledger.held + plan.reserved <= policy.limit:
            return None
        if (
            policy.overshoot == "one_call"
            and ledger.held == 0
            and ledger.spent < policy.limit
        ):
            return None
        if ledger.held:
            return "token_budget_wait", "in_flight_reservations"
        return "token_budget_insufficient", "insufficient"

    def admit(
        self, plan: Plan | None, call_id: str, attempt: int
    ) -> ShadowObservation | None:
        """Queue one attempt's admission; never waits."""
        if plan is None:
            return None
        observation = ShadowObservation(plan, call_id, attempt)
        return observation if self._enqueue("admit", observation) else None

    async def _admit(self, observation: ShadowObservation) -> None:
        plan, call_id, attempt = (
            observation.plan,
            observation.call_id,
            observation.attempt,
        )
        ledger = self.ledger
        if ledger is None:
            self.log(
                "would_refuse",
                "admit",
                call_id,
                attempt,
                reason="persistence_failed",
                cause="ledger_unavailable",
            )
            return
        try:
            refusal = self._would_refuse(ledger, plan)
            if refusal is not None:
                self.log(
                    "would_refuse",
                    "admit",
                    call_id,
                    attempt,
                    reason=refusal[0],
                    cause=refusal[1],
                    spent=ledger.spent,
                    held=ledger.held,
                    limit=ledger.config.limit,
                    reserved=plan.reserved,
                )
                if refusal[0] == "budget_closed":
                    return
            observation.item = await ledger.admit(plan, call_id, attempt)
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("admit", error, call_id, attempt)
        finally:
            # The writer, never a request handler, owns its bookkeeping tasks.
            for pending in ledger.pending_attempts():
                if pending.call_id == call_id and pending.attempt == attempt:
                    pending.task = None

    def meter(
        self, dialect: str, branches: int, streaming: bool, call_id: str, attempt: int
    ) -> ShadowMeter | None:
        """A meter for one attempt, or ``None`` when even that fails."""
        try:
            return ShadowMeter(self, dialect, branches, streaming, call_id, attempt)
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("meter", error, call_id, attempt)
            return None

    def settle(
        self,
        observation: ShadowObservation | None,
        usage: Measurement,
        **fields: Any,
    ) -> None:
        """Queue one ended attempt's settlement; never waits."""
        self._enqueue("settle", observation, usage, **fields)

    def _settle(
        self,
        observation: ShadowObservation | None,
        usage: Measurement,
        *,
        plan: Plan | None,
        call_id: str,
        attempt: int,
        status: int | None,
        response_status: int | None,
        connect_failed: bool,
        terminal_error: bool,
    ) -> None:
        try:
            item = observation.item if observation is not None else None
            if item is not None and self.ledger is not None:
                try:
                    self.ledger.settle(
                        item,
                        usage,
                        sent=True,
                        status=status,
                        connect_failed=connect_failed,
                        terminal_error=terminal_error,
                    )
                except Exception as error:  # noqa: BLE001 - a shadow never fails a call
                    self.failure("settle", error, call_id, attempt)
                if item.unsafe is not None:
                    self.log(
                        "would_refuse", "settle", call_id, attempt, reason=item.unsafe
                    )
            self.log(
                "usage",
                "settle",
                call_id,
                attempt,
                n=usage.n,
                o=usage.o,
                w=usage.w,
                terminal=usage.terminal,
                successful=response_status is not None and 200 <= response_status < 300,
                upstream_status=status,
                response_status=response_status,
                forwarded_bytes=None if plan is None else len(plan.wire),
                r_in=None if plan is None else plan.r_in,
                r_out=None if plan is None else plan.r_out,
                profile=None if plan is None else plan.profile,
                model=None if plan is None else plan.model,
                root_id=None if plan is None else plan.root_id,
            )
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("settle", error, call_id, attempt)

    async def close(self) -> None:
        """Let the writer drain after the proxy stopped, for at most one second.

        A writer stuck on storage may outlive the trial on its daemon thread; it
        cannot hold the trial open, and its coverage is then reported incomplete.
        """
        self._queue.shutdown()
        try:
            await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(self._done)), _CLOSE_TIMEOUT
            )
        except TimeoutError:
            self.close_timed_out = True

    async def _close_ledger(self) -> None:
        ledger = self.ledger
        if ledger is None:
            return
        try:
            for item in ledger.pending_attempts():
                item.task = None
                if not item.settled:
                    try:
                        ledger.settle(item, Measurement(), forced=True)
                    except Exception as error:  # noqa: BLE001 - a shadow never fails a call
                        self.failure("close", error, item.call_id, item.attempt)
            await ledger.close_out()
        except Exception as error:  # noqa: BLE001 - a shadow never fails a call
            self.failure("close", error)
        finally:
            try:
                ledger.release_writer()
            except Exception as error:  # noqa: BLE001 - a shadow never fails a call
                self.failure("close", error)
