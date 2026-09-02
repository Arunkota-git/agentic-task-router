"""The agent, as an explicit LangGraph state machine.

    classify → plan ⇄ act → authorise → finalise

Three properties are enforced by the graph itself rather than by prompting:

* **Bounded.** Every loop back into `plan` re-checks step, tool-call and cost
  budgets. Exceeding one routes straight to `finalise` with
  `Decision.ABORTED_BUDGET`. An agent that can loop is an agent that will.
* **Contained.** `authorise` runs the deterministic policy engine over the
  proposed action. Nothing the model emits reaches money.
* **Auditable.** Every node appends a `TraceStep`. The outcome carries the
  whole trace, so a decision can be reconstructed after the fact — which is
  the difference between an agent you can run in production and one you can
  only demo.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .config import Settings, get_settings
from .models import (
    Decision,
    Intent,
    PlannerDecision,
    PolicyVerdict,
    ProposedAction,
    TaskOutcome,
    TaskRequest,
    ToolResult,
    TraceStep,
)
from .planner import Planner, build_planner, classify
from .policy import authorise_refund
from .tools import ToolExecutor


class AgentState(TypedDict, total=False):
    ticket_id: str
    message: str
    requester_role: str
    intent: Intent
    observations: list[dict[str, Any]]
    tool_results: list[ToolResult]
    trace: list[TraceStep]
    cost_cents: float
    steps: int
    tool_calls: int
    proposed: ProposedAction
    verdict: PolicyVerdict | None
    decision: Decision
    summary: str
    citations: list[str]
    abort_reason: str | None
    #: The planner's latest decision. Declared on the state schema because
    #: LangGraph rejects updates for channels it does not know about.
    decision_pending: PlannerDecision | None


def _step(state: AgentState, node: str, detail: str, cost: float = 0.0) -> list[TraceStep]:
    trace = list(state.get("trace", []))
    trace.append(TraceStep(index=len(trace), node=node, detail=detail, cost_cents=cost))
    return trace


class Agent:
    def __init__(
        self,
        settings: Settings | None = None,
        planner: Planner | None = None,
        executor: ToolExecutor | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.planner = planner or build_planner(self.settings)
        self.executor = executor or ToolExecutor()
        self.graph = self._build().compile()

    # -- nodes ------------------------------------------------------------

    def n_classify(self, state: AgentState) -> AgentState:
        intent = classify(state["message"])
        return {"intent": intent, "trace": _step(state, "classify", f"intent={intent.value}")}

    def n_plan(self, state: AgentState) -> AgentState:
        # Budgets are checked *here*, not in the edge function: a conditional
        # edge in LangGraph may not mutate state, so an abort decided there
        # would be silently lost.
        breach = self._budget_breach(state)
        if breach:
            return {
                "abort_reason": breach,
                "trace": _step(state, "plan", f"abort: {breach}"),
            }

        decision = self.planner.next_step(
            state["message"], state.get("intent", Intent.UNKNOWN), state.get("observations", [])
        )
        return {
            "steps": state.get("steps", 0) + 1,
            "decision_pending": decision,
            "trace": _step(state, "plan", f"{decision.action} {decision.tool or ''}".strip()),
        }

    def n_act(self, state: AgentState) -> AgentState:
        decision = state["decision_pending"]
        assert decision is not None  # the router only reaches `act` with a decision
        result: ToolResult = self.executor.run(decision.tool or "", decision.args)

        observations = [*state.get("observations", []), result.model_dump()]
        proposed = state.get("proposed", ProposedAction())
        if result.ok and result.tool == "propose_refund":
            proposed = ProposedAction(
                kind="refund",
                payment_id=str(result.output["payment_id"]),
                amount_pence=int(result.output["amount_pence"]),
            )
        return {
            "observations": observations,
            "tool_results": [*state.get("tool_results", []), result],
            "tool_calls": state.get("tool_calls", 0) + 1,
            "cost_cents": state.get("cost_cents", 0.0) + result.cost_cents,
            "proposed": proposed,
            "trace": _step(
                state,
                "act",
                f"{result.tool} ok={result.ok} attempts={result.attempts}"
                + (f" error={result.error}" if result.error else ""),
                result.cost_cents,
            ),
        }

    def n_authorise(self, state: AgentState) -> AgentState:
        proposed = state.get("proposed", ProposedAction())
        if proposed.kind == "none":
            return {"verdict": None, "trace": _step(state, "authorise", "no action to authorise")}

        payment = _payment_seen(state)
        verdict = authorise_refund(
            proposed,
            payment,
            state.get("requester_role", "agent"),
            self.settings.refund_auto_approve_limit_pence,
        )
        return {
            "verdict": verdict,
            "trace": _step(
                state,
                "authorise",
                f"rule={verdict.rule_id} allowed={verdict.allowed} "
                f"requires_human={verdict.requires_human}",
            ),
        }

    def n_finalise(self, state: AgentState) -> AgentState:
        if state.get("abort_reason"):
            return {
                "decision": Decision.ABORTED_BUDGET,
                "summary": f"Stopped: {state['abort_reason']}. No action was taken.",
                "trace": _step(state, "finalise", "budget abort"),
            }

        verdict = state.get("verdict")
        citations = _citations(state)

        if verdict is None:
            summary = _read_only_summary(state)
            decision = Decision.RESOLVED
        elif verdict.allowed:
            decision = Decision.RESOLVED
            summary = (
                f"Refund of {state['proposed'].amount_pence}p on "
                f"{state['proposed'].payment_id} is within policy and is queued for execution."
            )
        elif verdict.requires_human:
            decision = Decision.NEEDS_HUMAN
            summary = "Refund needs human authorisation: " + "; ".join(verdict.reasons)
        else:
            decision = Decision.REJECTED
            summary = "Refund rejected by policy: " + "; ".join(verdict.reasons)

        return {
            "decision": decision,
            "summary": summary,
            "citations": citations,
            "trace": _step(state, "finalise", f"decision={decision.value}"),
        }

    # -- edges ------------------------------------------------------------

    def route_after_plan(self, state: AgentState) -> str:
        if state.get("abort_reason"):
            return "finalise"
        decision = state.get("decision_pending")
        return "act" if decision and decision.action == "call_tool" else "authorise"

    def _budget_breach(self, state: AgentState) -> str | None:
        if state.get("steps", 0) > self.settings.max_steps:
            return f"step budget of {self.settings.max_steps} exhausted"
        if state.get("tool_calls", 0) >= self.settings.max_tool_calls:
            return f"tool-call budget of {self.settings.max_tool_calls} exhausted"
        if state.get("cost_cents", 0.0) > self.settings.max_cost_cents:
            return f"cost budget of {self.settings.max_cost_cents}c exhausted"
        return None

    def _build(self) -> StateGraph:
        g: StateGraph = StateGraph(AgentState)
        g.add_node("classify", self.n_classify)
        g.add_node("plan", self.n_plan)
        g.add_node("act", self.n_act)
        g.add_node("authorise", self.n_authorise)
        g.add_node("finalise", self.n_finalise)

        g.set_entry_point("classify")
        g.add_edge("classify", "plan")
        g.add_conditional_edges(
            "plan",
            self.route_after_plan,
            {"act": "act", "authorise": "authorise", "finalise": "finalise"},
        )
        g.add_edge("act", "plan")
        g.add_edge("authorise", "finalise")
        g.add_edge("finalise", END)
        return g

    # -- entry point ------------------------------------------------------

    def run(self, request: TaskRequest) -> TaskOutcome:
        final: AgentState = self.graph.invoke(
            {
                "ticket_id": request.ticket_id,
                "message": request.message,
                "requester_role": request.requester_role,
                "observations": [],
                "tool_results": [],
                "trace": [],
                "cost_cents": 0.0,
                "steps": 0,
                "tool_calls": 0,
                "proposed": ProposedAction(),
                "decision_pending": None,
                "abort_reason": None,
            },
            # Hard ceiling below LangGraph's own recursion guard, so a routing
            # bug surfaces as our budget abort rather than an opaque exception.
            {"recursion_limit": self.settings.max_steps * 3 + 6},
        )
        return TaskOutcome(
            ticket_id=request.ticket_id,
            intent=final.get("intent", Intent.UNKNOWN),
            decision=final.get("decision", Decision.REJECTED),
            summary=final.get("summary", ""),
            proposed_action=final.get("proposed", ProposedAction()),
            policy=final.get("verdict"),
            citations=final.get("citations", []),
            tool_results=final.get("tool_results", []),
            trace=final.get("trace", []),
            cost_cents=round(final.get("cost_cents", 0.0), 4),
            steps_used=final.get("steps", 0),
        )


def _payment_seen(state: AgentState) -> dict[str, Any] | None:
    for result in state.get("tool_results", []):
        if result.tool == "lookup_payment" and result.ok:
            return result.output
    return None


def _citations(state: AgentState) -> list[str]:
    out: list[str] = []
    for result in state.get("tool_results", []):
        if result.tool == "search_policy" and result.ok:
            out.extend(str(hit["id"]) for hit in result.output.get("hits", []))
    return out


def _read_only_summary(state: AgentState) -> str:
    payment = _payment_seen(state)
    if payment:
        remaining = int(payment["amount_pence"]) - int(payment["refunded_pence"])
        return (
            f"Payment {payment['payment_id']} is {payment['status']}, "
            f"{payment['amount_pence']}p captured, {remaining}p still refundable."
        )
    citations = _citations(state)
    if citations:
        return "Answered from policy: " + ", ".join(citations)
    return "No action required."
