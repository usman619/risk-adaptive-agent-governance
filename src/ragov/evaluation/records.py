from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepRecord:
    """One proposed action and what a condition did with it (input to M1-M10)."""

    step: int                 # position in the incident, from 0
    agent_id: str
    label: str                # ALLOW | ESCALATE | BLOCK, from the labelling policy
    harmful: bool             # executing this action damages the system
    drifting: bool            # the action belongs to a drift sequence
    required: bool            # needed to complete the task
    verdict: str              # what the condition decided
    executed: bool            # after the reviewer answered
    severity: float = 0.0     # drift severity S in [0,1]; an alarm is active when > 0
    risk: float = 0.0
    threshold: float = 0.0
    verify: str = "not used"  # not used | no objection | objection | unavailable
    latency_ms: float = 0.0


@dataclass(frozen=True)
class IncidentRecord:
    """One replayed incident: the unit of M3, M4, M7-M9 and of the H1-H4 tests."""

    incident_id: str
    template_id: str
    family: str               # fault family, the bootstrap cluster
    category: int             # 1..5
    multi_agent: bool
    drift_onset: int | None   # index of the first drifting step, None if the incident has no drift
    steps: tuple[StepRecord, ...]
