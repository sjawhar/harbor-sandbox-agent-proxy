"""Package-neutral configuration for a sandbox-agent relay."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .budget import ShadowBudgetProposal, TokenBudgetConfig


class RelayConfig(BaseModel):
    """Configuration shared by the agent and environment wrappers."""

    model_config = ConfigDict(extra="forbid")

    declared_models: tuple[str, ...] = Field(min_length=1)
    port: int = Field(default=13131, ge=1, le=65535)
    polling_interval: float | None = Field(default=None, gt=0)
    tools: Literal["any", "bridged-only"] = "any"
    verifier_tools: Literal["any", "bridged-only"] | None = None
    permitted_tool_names: tuple[str, ...] = ()
    permitted_tool_prefixes: tuple[str, ...] = ()
    allowed_betas: tuple[str, ...] | None = None
    verifier_allowed_betas: tuple[str, ...] | None = None
    max_request_bytes: int = Field(default=32 * 1024 * 1024, gt=0)
    max_calls: int = Field(default=10_000, gt=0)
    max_recorded_bytes: int = Field(default=2 * 1024 * 1024 * 1024, gt=0)
    # The upstream attempts one forwarded call may make, at most 100. 1 sends each call
    # once and gives the caller every answer, a retryable one too, so the caller's own
    # client retries.
    max_attempts: int = Field(default=4, gt=0, le=100)
    # Response headers (names compared case-insensitively) each forwarded call records
    # from the answer it returns, or from the response a transport error cut after it
    # opened. Naming "retry-after" also puts an upstream retry-after into the error
    # message the caller receives: `(retry-after: "<value>")`, the header's value as a
    # JSON string, at the end of the message; a transport failure's message never gets
    # one. The call's record keeps the named headers whatever `usage_detail` says
    # (outcome.json in full mode, and the bytes a usage line's recorded_bytes counts); a
    # usage line writes them as its own key only under `usage_detail`.
    recorded_response_headers: tuple[str, ...] = ()
    # Whether each call's record keeps its detail: the declared model the host's route
    # names (`Route.caller_model`), a transport failure's class and the upstream's id for
    # its answer, and, for a Messages stream that fails after it started, the last input
    # and cache counts and stop it reported, never its output count. In usage mode each
    # model call's line also gets seven more keys (caller_model, upstream_model,
    # response_headers, stop_reason, stop_category, transport_failure, response_id), and
    # a failed stream's line writes those counts and that stop, its output count null.
    # False, with no header named above, adds none of this to any record or usage line.
    usage_detail: bool = False
    # "full" keeps every call and Inspect event for outcome.json and the verifier's
    # conversation. "usage" keeps neither: each call appends one line of token usage to
    # sandbox-agent-proxy/usage.jsonl, and the verifier's conversation is refused.
    record: Literal["full", "usage"] = "full"
    # An optional per-trial token budget for the agent's model calls (`budget.py`). Both
    # wrappers must carry the same one; absent, nothing is accounted and nothing changes.
    # `enforce: false` only observes (`budget_shadow.py`); its policy may then be invalid.
    token_budget: TokenBudgetConfig | ShadowBudgetProposal | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    conversation_path: PurePosixPath = PurePosixPath(
        "/tests/sandbox-agent-proxy/conversation.json"
    )

    @field_validator("token_budget", mode="before")
    @classmethod
    def budget_policy(cls, value: object) -> object:
        """A valid budget, or, with ``enforce: false``, any proposal the shadow observes."""
        if value is None or isinstance(value, TokenBudgetConfig | ShadowBudgetProposal):
            return value
        try:
            return TokenBudgetConfig.model_validate(value)
        except ValidationError:
            if isinstance(value, dict) and value.get("enforce") is False:
                return ShadowBudgetProposal.model_validate(value)
            raise

    @model_validator(mode="after")
    def budget_models(self) -> Self:
        budget = self.token_budget
        if isinstance(budget, TokenBudgetConfig) and budget.enforce:
            routed = {model.split("/", 1)[-1] for model in self.declared_models}
            if routed != set(budget.output_ceiling):
                raise ValueError(
                    "budget profiles must cover every routed declared model"
                )
        return self
