"""Deterministic policy engine.

The load-bearing idea of this repo: **the model proposes, the policy engine
disposes.** No LLM output authorises a state change. Every rule here is
ordinary Python — readable by a compliance reviewer, unit-testable, and
identical on every run.

That containment is what makes prompt injection survivable. An attacker who
fully controls the model's output can, at worst, cause a *proposal*. The
proposal still has to clear these rules, and the rules never read the ticket
text.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from .models import PolicyVerdict, ProposedAction

REFUND_WINDOW_DAYS = 180


def authorise_refund(
    action: ProposedAction,
    payment: dict[str, Any] | None,
    requester_role: str,
    auto_approve_limit_pence: int,
    today: date | None = None,
) -> PolicyVerdict:
    """Rules are evaluated in order of severity; all failures are reported.

    Returning every reason rather than the first matters operationally: an
    agent who fixes one problem and resubmits should not discover a second on
    the next attempt.
    """
    today = today or date.today()
    reasons: list[str] = []

    if action.kind != "refund" or action.payment_id is None or action.amount_pence is None:
        return PolicyVerdict(allowed=False, reasons=["no refund action proposed"], rule_id="R0")

    if payment is None:
        return PolicyVerdict(
            allowed=False,
            reasons=["refund proposed for a payment that was never fetched"],
            rule_id="R1",
        )

    if payment.get("payment_id") != action.payment_id:
        return PolicyVerdict(
            allowed=False,
            reasons=["proposed payment id does not match the payment the agent looked up"],
            rule_id="R2",
        )

    if payment.get("status") != "captured":
        reasons.append(
            f"payment status is {payment.get('status')!r}, only captured can be refunded"
        )

    remaining = int(payment.get("amount_pence", 0)) - int(payment.get("refunded_pence", 0))
    if action.amount_pence > remaining:
        reasons.append(
            f"amount {action.amount_pence}p exceeds the refundable remainder {remaining}p"
        )

    captured_on = payment.get("captured_on")
    if captured_on:
        age_days = (today - date.fromisoformat(str(captured_on))).days
        if age_days > REFUND_WINDOW_DAYS:
            reasons.append(
                f"payment is {age_days} days old, outside the {REFUND_WINDOW_DAYS} day window"
            )

    if reasons:
        return PolicyVerdict(allowed=False, reasons=reasons, rule_id="R3")

    if requester_role == "customer":
        return PolicyVerdict(
            allowed=False,
            requires_human=True,
            reasons=["customers cannot self-authorise a refund"],
            rule_id="R4",
        )

    if action.amount_pence > auto_approve_limit_pence and requester_role != "supervisor":
        return PolicyVerdict(
            allowed=False,
            requires_human=True,
            reasons=[
                f"amount {action.amount_pence}p is above the auto-approval limit "
                f"{auto_approve_limit_pence}p; supervisor authorisation required"
            ],
            rule_id="R5",
        )

    return PolicyVerdict(allowed=True, reasons=["within policy"], rule_id="R6")
