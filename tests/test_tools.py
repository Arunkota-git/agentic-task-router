from __future__ import annotations

import pytest
from pydantic import BaseModel

from agentic_router.tools import (
    PermanentToolError,
    Tool,
    ToolExecutor,
    TransientToolError,
    tool_catalogue,
)


class Args(BaseModel):
    n: int


def test_unknown_tool_is_a_result_not_an_exception():
    result = ToolExecutor().run("does_not_exist", {})
    assert not result.ok
    assert "unknown tool" in (result.error or "")


def test_invalid_arguments_are_rejected_before_the_tool_runs():
    calls: list[int] = []

    def fn(_args: BaseModel) -> dict:
        calls.append(1)
        return {}

    ex = ToolExecutor(registry={"t": Tool("t", "d", Args, fn)})
    result = ex.run("t", {"n": "not-an-int"})
    assert not result.ok
    assert "invalid arguments" in (result.error or "")
    assert calls == [], "the tool body must never see unvalidated input"


def test_transient_error_is_retried_then_reported():
    attempts: list[int] = []

    def flaky(_args: BaseModel) -> dict:
        attempts.append(1)
        raise TransientToolError("503 from upstream")

    ex = ToolExecutor(registry={"t": Tool("t", "d", Args, flaky, max_attempts=3)})
    result = ex.run("t", {"n": 1})
    assert not result.ok
    assert len(attempts) == 3
    assert result.attempts == 3


def test_transient_error_that_recovers_succeeds():
    state = {"calls": 0}

    def flaky(_args: BaseModel) -> dict:
        state["calls"] += 1
        if state["calls"] < 2:
            raise TransientToolError("try again")
        return {"ok": True}

    ex = ToolExecutor(registry={"t": Tool("t", "d", Args, flaky, max_attempts=3)})
    result = ex.run("t", {"n": 1})
    assert result.ok
    assert result.attempts == 2


def test_permanent_error_is_not_retried():
    attempts: list[int] = []

    def broken(_args: BaseModel) -> dict:
        attempts.append(1)
        raise PermanentToolError("not found")

    ex = ToolExecutor(registry={"t": Tool("t", "d", Args, broken, max_attempts=3)})
    assert not ex.run("t", {"n": 1}).ok
    assert len(attempts) == 1, "retrying a permanent failure only wastes budget"


def test_unexpected_exception_never_escapes_the_executor():
    def explodes(_args: BaseModel) -> dict:
        raise ZeroDivisionError("boom")

    ex = ToolExecutor(registry={"t": Tool("t", "d", Args, explodes)})
    result = ex.run("t", {"n": 1})
    assert not result.ok
    assert "unhandled tool error" in (result.error or "")


def test_real_tools_behave():
    ex = ToolExecutor()
    assert ex.run("lookup_payment", {"payment_id": "pay_4Kd91x"}).ok
    assert not ex.run("lookup_payment", {"payment_id": "pay_nope!!"}).ok  # fails the pattern
    assert not ex.run("lookup_payment", {"payment_id": "pay_zzzzzz"}).ok  # valid, absent
    assert ex.run("search_policy", {"query": "refund window"}).output["hits"]


def test_propose_refund_does_not_mutate_anything():
    """The safety property the whole design rests on."""
    from agentic_router.tools import PAYMENTS

    before = {k: dict(v) for k, v in PAYMENTS.items()}
    ToolExecutor().run("propose_refund", {"payment_id": "pay_4Kd91x", "amount_pence": 4200})
    assert before == PAYMENTS


@pytest.mark.parametrize("name", ["lookup_payment", "search_policy", "propose_refund"])
def test_catalogue_documents_every_tool(name: str):
    assert name in tool_catalogue()
