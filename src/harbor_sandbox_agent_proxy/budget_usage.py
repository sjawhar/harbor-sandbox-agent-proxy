"""Raw provider usage, independent of Inspect's cache-adjusted ModelUsage.

A ``UsageMeter`` reads one attempt's answer, whole or as stream events, and reports a
``Measurement``: the prompt tokens ``n`` (cache reads and writes included), the output
tokens ``o`` (thinking included), the iteration work ``w`` a server-side loop did after
its first prompt, and whether the answer reached its terminal marker. A count the
provider did not report as a non-negative integer is ``None``, never 0.
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class Measurement:
    """What one attempt's answer reported about its usage."""

    n: int | None = None
    o: int | None = None
    w: int = 0
    terminal: bool = False
    seen: bool = False
    outside_contract: bool = False

    @property
    def complete(self) -> bool:
        return self.terminal and self.n is not None and self.o is not None


def count(data: dict[str, Any], key: str, optional: bool = False) -> int | None:
    """``data[key]`` when it is a non-negative plain int; an absent optional key is 0."""
    value = data.get(key, 0 if optional else None)
    return value if type(value) is int and value >= 0 else None


def total(*values: int | None) -> int | None:
    """The sum of ``values``, or ``None`` when any of them is unknown."""
    known = [value for value in values if value is not None]
    return None if len(known) != len(values) else sum(known)


def dialect_name(value: object) -> str:
    """The budget's name for a request dialect, from a ``RequestDialect`` or a string."""
    name = str(getattr(value, "value", value))
    return {
        "messages": "anthropic",
        "chat-completions": "openai",
        "chat_completions": "openai",
        "responses": "openai-responses",
        "gemini": "google",
    }.get(name, name)


def _valid_details(value: object) -> bool:
    return isinstance(value, dict) and all(
        _valid_details(v) if isinstance(v, dict) else type(v) is int and v >= 0
        for v in value.values()
    )


def _prompt_total(usage: dict[str, Any]) -> int | None:
    return total(
        count(usage, "input_tokens"),
        count(usage, "cache_read_input_tokens", True),
        count(usage, "cache_creation_input_tokens", True),
    )


class UsageMeter:
    """Measure one attempt's raw usage as its answer is read."""

    def __init__(
        self, dialect: str, branches: int = 1, streaming: bool = False
    ) -> None:
        self.dialect: str = dialect_name(dialect)
        self.branches: int = branches
        self.streaming: bool = streaming
        self.n: int | None = None
        self.o: int | None = None
        self.w: int = 0
        self.seen: bool = False
        self.terminal: bool = False
        self.outside_contract: bool = False
        self._start: bool = False
        self._delta: bool = False
        self._finished: set[object] = set()
        # The status the upstream's response opened with, once it opened.
        self.http_status: int | None = None

    def _anthropic(self, usage: dict[str, Any]) -> None:
        self.seen = True
        iterations = usage.get("iterations")
        if (
            isinstance(iterations, list)
            and iterations
            and not any(
                x.get("type") == "fallback_message"
                for x in iterations
                if isinstance(x, dict)
            )
        ):
            # Server-side iterations are outside every enabled bound contract.
            self.outside_contract = True
            first = iterations[0]
            self.n = _prompt_total(first) if isinstance(first, dict) else None
            work = [_prompt_total(x) for x in iterations[1:] if isinstance(x, dict)]
            self.w = total(*work) or 0
            self.o = total(
                *(count(x, "output_tokens") for x in iterations if isinstance(x, dict))
            )
        else:
            self.n = _prompt_total(usage)
            self.o = count(usage, "output_tokens")
        if "output_tokens_details" in usage and not _valid_details(
            usage["output_tokens_details"]
        ):
            self.o = None

    def _openai(self, usage: dict[str, Any]) -> None:
        self.seen = True
        chat = self.dialect == "openai"
        prompt, output = (
            ("prompt_tokens", "completion_tokens")
            if chat
            else ("input_tokens", "output_tokens")
        )
        self.n, self.o = count(usage, prompt), count(usage, output)
        prompt_details = "prompt_tokens_details" if chat else "input_tokens_details"
        output_details = (
            "completion_tokens_details" if chat else "output_tokens_details"
        )
        if prompt_details in usage and not _valid_details(usage[prompt_details]):
            self.n = None
        if output_details in usage and not _valid_details(usage[output_details]):
            self.o = None
        self.terminal = True

    def _google(self, body: dict[str, Any]) -> None:
        candidates = body.get("candidates", [])
        if isinstance(candidates, list):
            for index, candidate in enumerate(candidates):
                if isinstance(candidate, dict) and candidate.get("finishReason"):
                    self._finished.add(candidate.get("index", index))
        usage = body.get("usageMetadata")
        if not isinstance(usage, dict):
            return
        self.seen = True
        self.n = total(
            count(usage, "promptTokenCount"),
            count(usage, "toolUsePromptTokenCount", True),
        )
        if (
            "cachedContentTokenCount" in usage
            and count(usage, "cachedContentTokenCount") is None
        ):
            self.n = None
        feedback = body.get("promptFeedback")
        blocked = (
            isinstance(feedback, dict)
            and bool(feedback.get("blockReason"))
            and not candidates
        )
        self.o = total(
            count(usage, "candidatesTokenCount", blocked),
            count(usage, "thoughtsTokenCount", True),
        )
        reported = count(usage, "totalTokenCount", True)
        if "totalTokenCount" in usage and reported is None:
            self.o = None
        elif self.n is not None and self.o is not None and reported is not None:
            self.o += max(0, reported - self.n - self.o)
        self.terminal = blocked or len(self._finished) >= self.branches

    def observe(self, body: object) -> None:
        """Read a whole answer body, or one stream event that carries one."""
        if not isinstance(body, dict):
            return
        if self.dialect == "anthropic":
            usage = body.get("usage")
            if isinstance(usage, dict):
                self._anthropic(usage)
                self.terminal = True
        elif self.dialect in ("openai", "openai-responses"):
            usage = body.get("usage")
            if isinstance(usage, dict):
                self._openai(usage)
        elif self.dialect == "google":
            self._google(body)

    def feed(self, event: dict[str, Any]) -> None:
        """Read one stream event as it arrives."""
        kind = event.get("type")
        if self.dialect == "anthropic":
            if kind == "message_start":
                self.observe(event.get("message"))
                self.terminal = False
                self._start = self.seen
                self.o = None
            elif kind == "message_delta" and isinstance(event.get("usage"), dict):
                self.seen = True
                self.o = count(event["usage"], "output_tokens")
                self._delta = True
            elif kind == "message_stop":
                self.terminal = self._start and self._delta
        elif self.dialect == "openai-responses":
            if kind in ("response.completed", "response.incomplete", "response.failed"):
                self.observe(event.get("response"))
        else:
            self.observe(event)

    def measurement(self) -> Measurement:
        """The attempt's usage so far: an output count is final only once terminal."""
        return Measurement(
            self.n,
            self.o if self.terminal else None,
            self.w,
            self.terminal,
            self.seen,
            self.outside_contract,
        )
