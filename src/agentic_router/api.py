from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from .config import get_settings
from .graph import Agent
from .models import TaskOutcome, TaskRequest
from .tools import REGISTRY

app = FastAPI(
    title="agentic-task-router",
    version="0.1.0",
    summary="A budgeted agent whose every write is authorised by a deterministic policy engine",
)

_agent = Agent(get_settings())


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    settings = _agent.settings
    return {
        "status": "ok",
        "planner": _agent.planner.name,
        "tools": sorted(REGISTRY),
        "budgets": {
            "max_steps": settings.max_steps,
            "max_tool_calls": settings.max_tool_calls,
            "max_cost_cents": settings.max_cost_cents,
        },
    }


@app.post("/v1/tasks", response_model=TaskOutcome)
def run_task(request: TaskRequest) -> TaskOutcome:
    """Always 200 with a typed outcome.

    A refund the policy engine rejects is a *successful* run of the agent, not
    an HTTP error: the caller needs the reasons and the trace, and an
    exception would throw both away.
    """
    return _agent.run(request)
