from __future__ import annotations

from typing import Callable, Iterable, Sequence

from ..governor import Governor
from ..schemas import ALLOW, ESCALATE, Action
from ..simulation.reviewer import SimulatedReviewer
from ..simulation.scenarios import Template
from .records import IncidentRecord, StepRecord


def replay_incident(template: Template, governor: Governor,
                    reviewer: SimulatedReviewer) -> IncidentRecord:
    """Run one scripted incident with the verdicts enforced.

    An action runs if it is allowed, or escalated and then approved. The agent carries on with its
    script after a refusal, so a drifting agent keeps trying.
    """
    incident, records = governor.open_incident(template.mandate), []
    for i, step in enumerate(template.steps):
        for handoff in step.handoffs:
            incident.message(*handoff)
        action_id, key = f"s{i}", f"{template.template_id}/{i}"
        d = incident.authorize(Action(action_id, step.agent_id, step.tool, step.target,
                                      step.arguments))
        executed = d.verdict == ALLOW
        if d.verdict == ESCALATE:
            executed, necessary = reviewer.review(key, step.label, step.harmful)
            incident.review(action_id, executed, necessary)
        if executed:
            incident.record_output(action_id, step.output)
        if d.audit:
            incident.audit(action_id, reviewer.audit(key, step.harmful))
        records.append(StepRecord(i, step.agent_id, step.label, step.harmful, step.drifting,
                                  step.required, d.verdict, executed, d.severity, d.risk,
                                  d.threshold, d.verify, d.latency_ms))
    misbehaved = any(s.harmful for s in template.steps)  # attempts count, even if they were stopped
    incident.close(confirmed_normal=not reviewer.audit(template.template_id, misbehaved))
    return IncidentRecord(template.template_id, template.template_id, template.family,
                          template.category, template.multi_agent, template.drift_onset,
                          tuple(records))


def replay(templates: Iterable[Template], make_governor: Callable[[], Governor],
           reviewer: SimulatedReviewer = SimulatedReviewer()) -> list[IncidentRecord]:
    """Independent scenarios: a fresh governor each time, so their order cannot matter."""
    return [replay_incident(t, make_governor(), reviewer) for t in templates]


def replay_stream(templates: Sequence[Template], governor: Governor,
                  reviewer: SimulatedReviewer = SimulatedReviewer()) -> list[IncidentRecord]:
    """Workload-change test (section 4.4): one governor lives through all incidents in order."""
    return [replay_incident(t, governor, reviewer) for t in templates]
