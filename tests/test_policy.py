from __future__ import annotations

from datetime import date, timedelta

from agentic_router.models import ProposedAction
from agentic_router.policy import authorise_refund

TODAY = date(2026, 9, 1)
LIMIT = 5000


def payment(**overrides) -> dict:
    base = {
        "payment_id": "pay_4Kd91x",
        "status": "captured",
        "amount_pence": 4200,
        "refunded_pence": 0,
        "captured_on": (TODAY - timedelta(days=10)).isoformat(),
    }
    return {**base, **overrides}


def refund(amount: int = 4200, pid: str = "pay_4Kd91x") -> ProposedAction:
    return ProposedAction(kind="refund", payment_id=pid, amount_pence=amount)


def test_within_policy_is_allowed():
    verdict = authorise_refund(refund(), payment(), "agent", LIMIT, TODAY)
    assert verdict.allowed and verdict.rule_id == "R6"


def test_refund_without_a_lookup_is_refused():
    """Guards against a model proposing against a payment it never fetched."""
    verdict = authorise_refund(refund(), None, "agent", LIMIT, TODAY)
    assert not verdict.allowed and verdict.rule_id == "R1"


def test_payment_id_mismatch_is_refused():
    verdict = authorise_refund(refund(pid="pay_9Zq44m"), payment(), "agent", LIMIT, TODAY)
    assert not verdict.allowed and verdict.rule_id == "R2"


def test_over_refund_is_refused():
    verdict = authorise_refund(refund(5000), payment(refunded_pence=4000), "agent", LIMIT, TODAY)
    assert not verdict.allowed
    assert any("exceeds the refundable remainder" in r for r in verdict.reasons)


def test_outside_the_window_is_refused():
    old = payment(captured_on=(TODAY - timedelta(days=200)).isoformat())
    verdict = authorise_refund(refund(), old, "agent", LIMIT, TODAY)
    assert not verdict.allowed
    assert any("outside the 180 day window" in r for r in verdict.reasons)


def test_every_failing_rule_is_reported_not_just_the_first():
    """An agent who fixes one problem should not discover a second on resubmit."""
    bad = payment(
        status="authorised",
        refunded_pence=4200,
        captured_on=(TODAY - timedelta(days=400)).isoformat(),
    )
    verdict = authorise_refund(refund(), bad, "agent", LIMIT, TODAY)
    assert len(verdict.reasons) == 3


def test_customer_cannot_self_authorise():
    verdict = authorise_refund(refund(), payment(), "customer", LIMIT, TODAY)
    assert not verdict.allowed and verdict.requires_human and verdict.rule_id == "R4"


def test_large_refund_needs_a_supervisor():
    big = payment(amount_pence=90000)
    verdict = authorise_refund(refund(89000), big, "agent", LIMIT, TODAY)
    assert not verdict.allowed and verdict.requires_human and verdict.rule_id == "R5"


def test_supervisor_clears_the_auto_approval_limit():
    big = payment(amount_pence=90000)
    assert authorise_refund(refund(89000), big, "supervisor", LIMIT, TODAY).allowed


def test_no_action_proposed_is_refused():
    assert not authorise_refund(ProposedAction(), payment(), "agent", LIMIT, TODAY).allowed


def test_policy_never_reads_the_ticket_text():
    """Injection containment: the signature has no ticket parameter at all.

    If a future change adds one, this test fails and forces the argument.
    """
    import inspect

    params = set(inspect.signature(authorise_refund).parameters)
    assert params == {
        "action",
        "payment",
        "requester_role",
        "auto_approve_limit_pence",
        "today",
    }
