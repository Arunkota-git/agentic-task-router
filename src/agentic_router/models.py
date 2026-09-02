"""Contracts.

Two rules hold across this package:
  * Anything a model produces is parsed into a Pydantic model before it is
    trusted. A dict from an LLM is untyped input, not a value.
  * Anything that changes state is a *proposal* until the policy engine
    authorises it. See `policy.py`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Intent(StrEnum):
    REFUND = "refund"
    PAYMENT_STATUS = "payment_status"
    POLICY_QUESTION = "policy_question"
    UNKNOWN = "unknown"


class Decision(StrEnum):
    RESOLVED = "resolved"
    NEEDS_HUMAN = "needs_human"
    REJECTED = "rejected"
    ABORTED_BUDGET = "aborted_budget"


class TaskRequest(BaseModel):
    ticket_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=3, max_length=2000)
    requester_role: Literal["customer", "agent", "supervisor"] = "agent"


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    tool: str
    ok: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    attempts: int = 1
    cost_cents: float = 0.0
    latency_ms: float = 0.0


class PlannerDecision(BaseModel):
    """The only shape a planner may return. Anything else is a parse failure."""

    action: Literal["call_tool", "finish"]
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class ProposedAction(BaseModel):
    """A state-changing action the agent wants to take. Not yet authorised."""

    kind: Literal["refund", "none"] = "none"
    payment_id: str | None = None
    amount_pence: int | None = None


class PolicyVerdict(BaseModel):
    allowed: bool
    requires_human: bool = False
    reasons: list[str] = Field(default_factory=list)
    rule_id: str | None = None


class TraceStep(BaseModel):
    index: int
    node: str
    detail: str
    cost_cents: float = 0.0


class TaskOutcome(BaseModel):
    """The structured output. Callers never parse prose."""

    ticket_id: str
    intent: Intent
    decision: Decision
    summary: str
    proposed_action: ProposedAction = Field(default_factory=ProposedAction)
    policy: PolicyVerdict | None = None
    citations: list[str] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    cost_cents: float = 0.0
    steps_used: int = 0
