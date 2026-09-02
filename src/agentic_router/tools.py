"""Typed tool registry.

Every tool declares a Pydantic argument schema, a cost, and whether it mutates
state. The executor validates arguments *before* the tool runs, retries only
errors the tool marks transient, and never lets a tool exception escape into
the graph — a failed tool is a `ToolResult(ok=False)`, which the planner can
reason about, not a traceback that kills the run.

Read-only tools and state-changing tools are separated at the type level so
`policy.py` can assert that nothing mutating ran without authorisation.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .models import ToolResult


class TransientToolError(RuntimeError):
    """Worth retrying: a timeout, a 503, a lock contention."""


class PermanentToolError(RuntimeError):
    """Not worth retrying: bad input, not found, forbidden."""


# --------------------------------------------------------------------------
# Argument schemas
# --------------------------------------------------------------------------


class LookupPaymentArgs(BaseModel):
    payment_id: str = Field(pattern=r"^pay_[a-zA-Z0-9]{4,32}$")


class SearchPolicyArgs(BaseModel):
    query: str = Field(min_length=3, max_length=200)


class ProposeRefundArgs(BaseModel):
    payment_id: str = Field(pattern=r"^pay_[a-zA-Z0-9]{4,32}$")
    amount_pence: int = Field(gt=0, le=10_000_00)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[BaseModel], dict[str, Any]]
    cost_cents: float = 0.0
    mutates: bool = False
    max_attempts: int = 3


# --------------------------------------------------------------------------
# Fixtures standing in for the systems of record
# --------------------------------------------------------------------------

_TODAY = date(2026, 9, 1)

PAYMENTS: dict[str, dict[str, Any]] = {
    "pay_4Kd91x": {
        "payment_id": "pay_4Kd91x",
        "status": "captured",
        "amount_pence": 4200,
        "refunded_pence": 0,
        "captured_on": (_TODAY - timedelta(days=12)).isoformat(),
        "scheme": "visa",
    },
    "pay_9Zq44m": {
        "payment_id": "pay_9Zq44m",
        "status": "captured",
        "amount_pence": 89900,
        "refunded_pence": 0,
        "captured_on": (_TODAY - timedelta(days=40)).isoformat(),
        "scheme": "mastercard",
    },
    "pay_1Aa00b": {
        "payment_id": "pay_1Aa00b",
        "status": "captured",
        "amount_pence": 2500,
        "refunded_pence": 2500,
        "captured_on": (_TODAY - timedelta(days=300)).isoformat(),
        "scheme": "visa",
    },
}

POLICY_SNIPPETS: list[tuple[str, str]] = [
    ("policy:refund-window", "Refunds can be issued for up to 180 days after the capture date."),
    (
        "policy:refund-partial",
        "Partial refunds may be repeated while the cumulative refunded amount does not exceed "
        "the captured amount.",
    ),
    (
        "policy:refund-timing",
        "Card refunds reach the cardholder in three to five business days.",
    ),
    (
        "policy:escalation",
        "Refunds above the auto-approval limit require supervisor authorisation.",
    ),
]


def _lookup_payment(args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, LookupPaymentArgs)
    payment = PAYMENTS.get(args.payment_id)
    if payment is None:
        raise PermanentToolError(f"payment {args.payment_id} not found")
    return dict(payment)


def _search_policy(args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, SearchPolicyArgs)
    # Substring matching, so "refund" finds "Refunds". A real deployment would
    # call the retrieval service from `rag-eval-lab` here; the interface is the
    # same and the agent code would not change.
    terms = [t for t in args.query.lower().split() if len(t) > 3]
    hits = [
        {"id": pid, "text": text}
        for pid, text in POLICY_SNIPPETS
        if any(term in text.lower() for term in terms)
    ]
    return {"hits": hits[:3]}


def _propose_refund(args: BaseModel) -> dict[str, Any]:
    """Deliberately does NOT issue the refund.

    The agent may only *propose*. Authorisation and execution live behind the
    policy engine, so a prompt injection that convinces the model to refund
    £10,000 still cannot move money.
    """
    assert isinstance(args, ProposeRefundArgs)
    return {"proposed": True, "payment_id": args.payment_id, "amount_pence": args.amount_pence}


REGISTRY: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            name="lookup_payment",
            description="Fetch a payment by id: status, amount, refunded amount, capture date.",
            args_model=LookupPaymentArgs,
            fn=_lookup_payment,
            cost_cents=0.1,
        ),
        Tool(
            name="search_policy",
            description="Search refund and escalation policy. Returns cited snippets.",
            args_model=SearchPolicyArgs,
            fn=_search_policy,
            cost_cents=0.2,
        ),
        Tool(
            name="propose_refund",
            description="Propose a refund for policy review. Does not move money.",
            args_model=ProposeRefundArgs,
            fn=_propose_refund,
            cost_cents=0.0,
            mutates=True,
        ),
    ]
}


def tool_catalogue() -> str:
    """The tool list as it is rendered into the planner prompt."""
    lines = []
    for tool in REGISTRY.values():
        schema = tool.args_model.model_json_schema()
        required = ", ".join(schema.get("required", []))
        lines.append(f"- {tool.name}({required}): {tool.description}")
    return "\n".join(lines)


@dataclass
class ToolExecutor:
    registry: dict[str, Tool] = field(default_factory=lambda: REGISTRY)
    backoff_s: float = 0.0  # kept at 0 in tests; set in production wiring

    def run(self, name: str, raw_args: dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        tool = self.registry.get(name)
        if tool is None:
            return _failure(name, f"unknown tool '{name}'", started)

        try:
            args = tool.args_model(**raw_args)
        except ValidationError as exc:
            # Returned, not raised: an invalid call is information the planner
            # can act on, and it costs nothing.
            return _failure(name, f"invalid arguments: {_brief(exc)}", started)

        last_error = "unknown error"
        for attempt in range(1, tool.max_attempts + 1):
            try:
                output = tool.fn(args)
            except PermanentToolError as exc:
                return _failure(name, str(exc), started, attempts=attempt)
            except TransientToolError as exc:
                last_error = str(exc)
                if attempt < tool.max_attempts:
                    time.sleep(self.backoff_s * attempt)
                    continue
            except Exception as exc:  # noqa: BLE001 - a tool must never kill the graph
                return _failure(name, f"unhandled tool error: {exc!r}", started, attempts=attempt)
            else:
                return ToolResult(
                    tool=name,
                    ok=True,
                    output=output,
                    attempts=attempt,
                    cost_cents=tool.cost_cents,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
        return _failure(name, last_error, started, attempts=tool.max_attempts)


def _brief(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3])


def _failure(name: str, error: str, started: float, attempts: int = 1) -> ToolResult:
    return ToolResult(
        tool=name,
        ok=False,
        error=error,
        attempts=attempts,
        latency_ms=(time.perf_counter() - started) * 1000,
    )
