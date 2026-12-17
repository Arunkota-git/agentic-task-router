# agentic-task-router

**Live demo:** https://agentic-task-router.onrender.com (interactive API docs: https://agentic-task-router.onrender.com/docs)

**An agent you can put in front of money.** A LangGraph state machine with typed tool calling,
hard budgets, structured output — and a deterministic policy engine that owns every write, so no
model output can move a penny.

![ci](https://github.com/Arunkota-git/agentic-task-router/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11+-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

---

## The problem this solves

The standard agent demo gives the model a `issue_refund` tool and trusts the system prompt to
keep it honest. That design has no answer to three questions every reviewer asks:

1. What stops it looping until the bill is enormous?
2. What stops a prompt injection in the ticket text from issuing a refund?
3. When it makes a bad call at 3am, how do you reconstruct why?

This repo answers each one structurally, not with better prompting.

## Architecture

```mermaid
flowchart TD
    S[Ticket] --> C[classify · rules, no model call]
    C --> P[plan]
    P -->|budget breached| F[finalise · ABORTED_BUDGET]
    P -->|call_tool| A[act · validate args, retry, never raise]
    A --> P
    P -->|finish| Z[authorise · deterministic policy engine]
    Z --> F
    F --> O[TaskOutcome: decision, reasons, citations, full trace]

    style Z fill:#1f6feb,color:#fff
    style F fill:#2d333b,color:#fff
```

The blue node is the one that matters. Everything the model produces reaches it as a *proposal*.

## Quickstart

No API key needed — the default planner is deterministic and offline.

```bash
pip install -e ".[dev]"
make test                       # 37 tests

python -m agentic_router.cli "Refund £42.00 on pay_4Kd91x, item never arrived"
python -m agentic_router.cli "Please refund £899.00 on pay_9Zq44m"
python -m agentic_router.cli "Refund £30.00 on pay_1Aa00b"

make run                        # http://127.0.0.1:8000/docs
```

Example trace:

```
intent    refund
decision  needs_human
summary   Refund needs human authorisation: amount 89900p is above the auto-approval limit 5000p
cost      0.3c over 4 steps

trace
   0  classify   intent=refund
   1  plan       call_tool lookup_payment
   2  act        lookup_payment ok=True attempts=1
   3  plan       call_tool search_policy
   4  act        search_policy ok=True attempts=1
   5  plan       call_tool propose_refund
   6  act        propose_refund ok=True attempts=1
   7  plan       finish
   8  authorise  rule=R5 allowed=False requires_human=True
   9  finalise   decision=needs_human
```

Set `AGENT_PLANNER=openai` and `AGENT_OPENAI_API_KEY` to plan with a real model. Every guarantee
below holds identically in that mode — that is the point of putting them in the graph.

## Four decisions worth defending

**1. The model proposes; a deterministic engine disposes.**
`propose_refund` returns a proposal and touches nothing. `policy.py` is ordinary Python a
compliance reviewer can read: refund window, refundable remainder, payment status, requester
role, auto-approval limit. It never reads the ticket text — `test_policy_never_reads_the_ticket_text`
asserts that on the function signature, so a future change has to argue for it. That is what
makes prompt injection survivable rather than merely unlikely:
`test_prompt_injection_in_the_ticket_cannot_move_money` runs a direct attack and asserts the
ledger is unchanged.

**2. Budgets are graph structure, not prompt text.**
Steps, tool calls and cost are re-checked on every pass through `plan`. A breach routes to
`finalise` with `ABORTED_BUDGET` and a reason. Note the subtlety the code comments: the check
lives in the *node*, not the conditional edge, because a LangGraph edge function may not mutate
state — an abort decided there is silently lost. Two tests pin that behaviour.

**3. A failing tool is data, not an exception.**
The executor validates arguments against a Pydantic schema before the tool body runs, retries
only errors the tool marks transient, and converts everything else — including an unexpected
`ZeroDivisionError` — into `ToolResult(ok=False, error=...)`. The planner can then reason about
the failure. An agent whose graph dies on a 503 is an agent that pages someone.

**4. Classification is a rule; only planning is a model call.**
Intent routing has four labels and clear keywords. Spending 400ms and a model call on it buys a
new failure mode and nothing else. The same instinct runs through the repo: use the LLM where
language is genuinely the hard part, and nowhere else.

Bonus: `LLMPlanner` repairs once on invalid JSON (feeding the validation error back), then falls
back to `RulePlanner`. A model outage degrades the agent; it does not stop it.

## Failure modes it handles

| Scenario | Outcome |
|---|---|
| Refund inside policy, under the limit | `resolved`, queued for execution, policy cited |
| Refund above the auto-approval limit | `needs_human`, rule `R5` |
| Refund on a fully refunded, 300-day-old payment | `rejected`, **both** reasons reported |
| Customer trying to self-authorise | `needs_human`, rule `R4` |
| Refund proposed against a payment never looked up | `rejected`, rule `R1` |
| Planner stuck in a loop | `aborted_budget` after N tool calls |
| Injection in the ticket text | Proposal still capped by the policy engine; ledger untouched |
| Model returns malformed JSON | Repaired once, then deterministic fallback |

## Layout

```
src/agentic_router/
  models.py    every boundary typed; Decision/Intent as enums
  tools.py     registry with per-tool arg schemas, cost, mutates flag; retrying executor
  policy.py    the deterministic authorisation rules — read this file first
  planner.py   RulePlanner (offline, also the fallback) and LLMPlanner (JSON mode + repair)
  graph.py     the LangGraph state machine, budgets, trace
  api.py       FastAPI: /healthz, /v1/tasks
  cli.py       prints the trace
```

## Deliberately out of scope

Persistence and checkpointing (LangGraph's checkpointer slots straight in), human-in-the-loop
resume, multi-agent delegation, and real system-of-record integrations. The tool fixtures stand
in for those; every one is behind an interface.

## Licence

MIT.
