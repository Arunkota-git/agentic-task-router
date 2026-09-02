"""`python -m agentic_router.cli "Refund £42.00 on pay_4Kd91x"` — prints the trace."""

from __future__ import annotations

import argparse
import json
import sys

from .config import get_settings
from .graph import Agent
from .models import TaskRequest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-task-router")
    parser.add_argument("message")
    parser.add_argument("--ticket-id", default="T-0001")
    parser.add_argument("--role", default="agent", choices=["customer", "agent", "supervisor"])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    outcome = Agent(get_settings()).run(
        TaskRequest(ticket_id=args.ticket_id, message=args.message, requester_role=args.role)
    )

    if args.json:
        print(json.dumps(outcome.model_dump(mode="json"), indent=2))
        return 0

    print(f"intent    {outcome.intent}")
    print(f"decision  {outcome.decision}")
    print(f"summary   {outcome.summary}")
    print(f"cost      {outcome.cost_cents}c over {outcome.steps_used} steps")
    if outcome.citations:
        print(f"cites     {', '.join(outcome.citations)}")
    print("\ntrace")
    for step in outcome.trace:
        print(f"  {step.index:>2}  {step.node:<10} {step.detail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
