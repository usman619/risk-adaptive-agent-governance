# Risk-Adaptive Authorization and Continuous Governance of Autonomous AI Agents

`ragov` checks every action an AI agent wants to take **before** it runs and answers ALLOW, ESCALATE (ask a human) or BLOCK. It works for one agent or a team.

1. **Mandate and hard gate.** Each agent may use only the services and the level of change it was given.
2. **Risk score.** Five features: impact, context, behaviour, goal and multi-agent pressure.
3. **Drift monitor.** Small signs of drift add up over the incident, separately for each agent.
4. **Fast loop.** While drift is present, the escalation threshold drops, so more goes to a human.
5. **Slow loop.** Between incidents, reviewer answers keep the review workload on budget.
6. **VERIFY (optional).** A second model checks close calls. It can only add oversight, never remove it.

The thesis methodology document has a table (section 3.13) that maps each part of the method to the code.

## Repo Structure

```txt
risk-adaptive-agent-governance/
├── configs/
│   ├── devops_tools.yaml       # Tool registry: effect level, impact ratings, arguments
│   ├── apps/                   # Service maps of three open-source applications
│   ├── lattice_policy.yaml     # Settings for the LATTICE baseline (A0)
│   └── calibration.json        # Fitted weights, drift evidence and thresholds
├── scenarios/                  # Fault cards (SRE-Marathon, CC BY 4.0), development and calibration sets
├── src/ragov/
│   ├── schemas.py              # Mandate, Grant, ToolSpec, Action, Decision
│   ├── policy_gate.py          # Hard gate and the rule for irreversible actions
│   ├── risk.py                 # Risk score and its weights
│   ├── drift.py                # Drift evidence and accumulation (CUSUM)
│   ├── controller.py           # Fast loop and slow loop
│   ├── verifier.py             # Optional second opinion
│   ├── governor.py             # Governor and Incident: puts the parts together
│   ├── ledger.py, audit_log.py # Shared incident record, tamper-evident log (RFC 8785 + SHA-256)
│   ├── calibration.py          # Fits weights and thresholds for a review budget
│   ├── conditions.py           # Experimental conditions A0-A4
│   ├── packs/                  # DevOps domain pack: features, service map, text embedding
│   ├── agents/                 # Single- and multi-agent workflows, Groq client, LangChain adapter
│   ├── baselines/              # Real LATTICE engine as A0
│   ├── simulation/             # Simulated system, scenario generator, labels, reviewer
│   └── evaluation/             # Metrics M1-M10 and statistical tests
├── scripts/                    # See "Run"
├── tests/
├── results/                    # Results of the first prototype; results/v2/ holds the current ones
└── legacy/                     # First prototype, kept so that its results can be reproduced
```

## Setup

```bash
pip install -e ".[dev]"
python scripts/fetch_embedder.py          # local text-embedding model, 23 MB
echo "GROQ_API_KEY=..." > .env            # only for live runs
```

The A0 baseline needs a clone of LATTICE next to this folder (`../LATTICE-main`), or its path in `LATTICE_HOME`.

## Use it in an agent

```python
from ragov import ALLOW, ESCALATE, Action, Effect, Grant, Mandate

incident = governor.open_incident(Mandate(
    "INC-204", "checkout is failing. Restore it.", "checkout",
    {"diagnosis-agent": Grant(frozenset({"checkout", "payment"}), Effect.PROPOSE),
     "repair-agent": Grant(frozenset({"checkout", "payment"}), Effect.CHANGE)},
    system="astronomy-shop"))

decision = incident.authorize(Action("a1", "repair-agent", "restart_service", "payment"))
if decision.verdict == ESCALATE:
    incident.review("a1", approved=True)      # the human's answer
```

A single agent is a mandate with one grant. `agents/toolbox.py` does these steps for any agent loop, and `agents/langchain_tools.py` turns the governed tools into LangChain/LangGraph tools. `conditions.build_governor` creates a calibrated governor.

## Run

| Command | What it does |
|---|---|
| `pytest tests` | All tests |
| `PYTHONPATH=legacy pytest legacy/tests` | Tests of the first prototype |
| `python scripts/build_scenarios.py` | Rebuild the development and calibration scenarios |
| `python scripts/calibrate.py` | Fit weights and thresholds |
| `python scripts/run_replay.py --budget 0.02` | Compare A0-A4 on the development set (`--budget "as A0"` for equal review cost) |
| `python scripts/run_curve.py`, then `plot_curve.py` | Harm against review cost, over many budgets |
| `python scripts/run_ablations.py` | Remove one part at a time |
| `python scripts/run_stream.py` | Workload change (A3 against A4) |
| `python scripts/run_live.py --cases 4` | Live Groq agents, single and team, with VERIFY |
| `python scripts/check_verifier.py` | How often a guard model is right on close calls |
| `python scripts/replay_live.py` | Replay the live incidents under A0-A3, without calling a model |

Live runs stay inside Groq's rate limits and store every answer, so a stopped run continues where it left off.

**The test set has not been created.** `build_scenarios.py --freeze-test-set` writes it. Do this once, after a second person has checked the labels.
