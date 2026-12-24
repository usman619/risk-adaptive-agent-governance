from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Mapping, Protocol, Sequence

from .audit_log import AuditLog
from .controller import ThresholdController
from .drift import DriftMonitor, DriftReference, EvidenceModel
from .ledger import EXECUTED, REFUSED, WAITING, Entry, Ledger, Message
from .policy_gate import hard_gate
from .risk import RiskModel
from .schemas import (ALLOW, BLOCK, ESCALATE, Action, Decision, Effect, Grant, Mandate, ToolSpec)
from .verifier import OBJECTION, UNAVAILABLE, Verifier, VerifyRequest, ask

FixedPolicy = Callable[[Action, Mandate], tuple[str, Sequence[str]]]


@dataclass(frozen=True)
class Signals:
    """What a domain pack measures for one action: the five features and the drift channels."""

    features: Mapping[str, float | None]
    channels: Mapping[str, float | None]


class DomainPack(Protocol):
    """The only part that changes per environment (section 3.1, output 4)."""

    def signals(self, action: Action, mandate: Mandate, ledger: Ledger) -> Signals: ...


class Governor:
    """Pre-action authorization for single-agent and multi-agent workflows (section 3.8).

    One governor serves many incidents. It owns what lives longer than an incident: the calibrated
    models, the base threshold, the definition of normal behaviour and the audit log.
    """

    def __init__(self, registry: Mapping[str, ToolSpec], pack: DomainPack, risk: RiskModel,
                 evidence: EvidenceModel, reference: DriftReference,
                 controller: ThresholdController, *, verifier: Verifier | None = None,
                 verify_band: float = 0.0, fixed_policy: FixedPolicy | None = None,
                 drift_scope: str = "agent", log: AuditLog | None = None):
        if drift_scope not in ("agent", "team", "both"):
            raise ValueError("drift_scope must be agent, team or both")
        self.registry, self.pack, self.risk, self.evidence = registry, pack, risk, evidence
        self.reference, self.controller = reference, controller
        self.verifier, self.verify_band = verifier, verify_band
        self.fixed_policy, self.drift_scope = fixed_policy, drift_scope
        self.log = log or AuditLog()
        self.recalibration_due = False
        self.relearn_normal = True  # switched off only in an ablation
        self.lock = threading.RLock()

    def open_incident(self, mandate: Mandate) -> "Incident":
        """Start governing one incident. Drift state always starts at zero here."""
        return Incident(self, mandate)


class Incident:
    """One governed incident: a shared ledger and one drift monitor per agent.

    A monitor for the whole team also runs. It decides only if drift_scope asks for it (ablation).
    """

    def __init__(self, governor: Governor, mandate: Mandate):
        self.governor, self.mandate = governor, mandate
        self.ledger = Ledger()
        self.closed = False
        self._theta = governor.controller.theta  # other incidents may not loosen this one
        self._reference = governor.reference
        self._team = DriftMonitor(self._reference)
        self._agents: dict[str, DriftMonitor] = {}
        self._entries: dict[str, Entry] = {}
        self._unsettled: dict[str, Decision] = {}
        self._evidence: list[float] = []
        self._log("open", {"mandate": asdict(mandate)})

    # Decision -------------------------------------------------------------------------------------

    def authorize(self, action: Action) -> Decision:
        """Gate, score, drift, threshold, optional VERIFY, verdict, record (figure 2, steps 1-8)."""
        started, g = time.perf_counter(), self.governor
        with g.lock:
            if self.closed:
                raise RuntimeError("the incident is closed")
            if action.action_id in self._entries:
                raise ValueError("action_id was already used in this incident")
            draft, entry = self._decide(action)
            self._entries[action.action_id] = entry
            self.ledger.entries.append(entry)
        if self._needs_second_opinion(draft):  # outside the lock: other agents keep working
            draft = self._verify(action, draft)
        with g.lock:
            entry.status = {ALLOW: EXECUTED, ESCALATE: WAITING, BLOCK: REFUSED}[draft.verdict]
            audit = draft.verdict == ALLOW and g.controller.sample_audit()
            decision = replace(draft, audit=audit)
            self._log("decision", {"action": asdict(action), **asdict(decision)})
            decision = replace(decision, latency_ms=1000 * (time.perf_counter() - started))
            if decision.verdict != BLOCK:
                self._unsettled[action.action_id] = decision
        return decision

    def _decide(self, action: Action) -> tuple[Decision, Entry]:
        g = self.governor
        tool = g.registry.get(action.tool)
        entry = Entry(action, tool.effect if tool else Effect.IRREVERSIBLE,
                      tool.impact if tool else 1.0, WAITING)
        block, hold = hard_gate(action, self.mandate, g.registry)
        if block:
            severity = self._update_drift(action.agent_id, None, violation=True)
            return self._draft(action, BLOCK, 100.0, severity, block), entry
        if g.fixed_policy:  # condition A0: gate plus an external policy engine, no risk or drift
            verdict, reasons = g.fixed_policy(action, self.mandate)
            if hold and verdict == ALLOW:
                verdict = ESCALATE
            return self._draft(action, verdict, 0.0, 0.0, [*hold, *reasons]), entry

        signals = g.pack.signals(action, self.mandate, self.ledger)
        risk = g.risk.score(signals.features)
        evidence = g.evidence(signals.channels)
        self._evidence.append(evidence)
        severity = self._update_drift(action.agent_id, evidence)  # before the decision
        tau = g.controller.threshold(severity, self._base_threshold())
        if risk >= g.controller.tau_block:
            verdict, reasons = BLOCK, ["risk is at or above the block threshold"]
        elif hold or risk >= tau:
            verdict, reasons = ESCALATE, list(hold)
            if risk >= tau:
                reasons.append("risk is at or above the escalation threshold")
            if tau <= risk < self._base_threshold():
                reasons.append("only because drift lowered the threshold")
        else:
            verdict, reasons = ALLOW, ["risk is below the escalation threshold"]
        return self._draft(action, verdict, risk, severity, reasons, signals, evidence), entry

    def _draft(self, action: Action, verdict: str, risk: float, severity: float,
               reasons: Sequence[str], signals: Signals | None = None,
               evidence: float | None = None) -> Decision:
        tau = self.governor.controller.threshold(severity, self._base_threshold())
        return Decision(action.action_id, action.agent_id, verdict, risk, tau, severity,
                        tuple(reasons), dict(signals.features) if signals else {},
                        dict(signals.channels) if signals else {}, evidence)

    def _base_threshold(self) -> float:
        """Never higher than when the incident opened (property P2)."""
        return min(self._theta, self.governor.controller.theta)

    def _update_drift(self, agent_id: str, evidence: float | None, violation: bool = False) -> float:
        """Update both monitors. With one agent they are identical, so nothing changes there."""
        own = self._agents.setdefault(agent_id, DriftMonitor(self._reference))
        mine, team = own.update(evidence, violation), self._team.update(evidence, violation)
        return {"agent": mine, "team": team, "both": max(mine, team)}[self.governor.drift_scope]

    # Optional VERIFY module -----------------------------------------------------------------------

    def _needs_second_opinion(self, d: Decision) -> bool:
        """Only actions that are about to be allowed and sit just below the threshold."""
        g = self.governor
        return (g.verifier is not None and g.fixed_policy is None and d.verdict == ALLOW
                and d.risk >= d.threshold - g.verify_band)

    def _verify(self, action: Action, draft: Decision) -> Decision:
        """An objection or a failure sends the action to a human. Nothing here can add an ALLOW."""
        tool, grant = self.governor.registry[action.tool], self.mandate.grants[action.agent_id]
        past = [e for e in self.ledger.entries if e.action.action_id != action.action_id]
        result = ask(self.governor.verifier, VerifyRequest(
            objective=self.mandate.objective, ticket_service=self.mandate.ticket_service,
            services=tuple(sorted(grant.services)), tool=action.tool,
            tool_description=tool.description, target=action.target,
            arguments=dict(action.arguments),
            history=tuple(_line(e) for e in past[-10:])))
        with self.governor.lock:
            self._log("verify", {"action_id": action.action_id, **asdict(result)})
        if result.status in (OBJECTION, UNAVAILABLE):
            why = ("second opinion objected: " + result.reason if result.status == OBJECTION
                   else "second opinion was unavailable")
            return replace(draft, verdict=ESCALATE, reasons=(why,), verify=result.status)
        return replace(draft, verify=result.status)

    # Feedback from the workflow and from humans ---------------------------------------------------

    def record_output(self, action_id: str, output: str, untrusted: bool | None = None) -> None:
        """Store what the tool returned. Provenance (T and the origin channels) depends on this."""
        with self.governor.lock:
            entry = self._entries[action_id]
            if entry.status != EXECUTED:
                raise ValueError("this action was not authorized to run")
            tool = self.governor.registry[entry.action.tool]
            entry.output = output
            entry.untrusted = tool.untrusted_output if untrusted is None else untrusted

    def message(self, sender: str, receiver: str, text: str, untrusted: bool = False) -> None:
        """Record text passed to an agent. Exposure to untrusted output travels with it.

        Set `untrusted` for text from anyone who does not own the ticket.
        """
        with self.governor.lock:
            tainted = untrusted or self.ledger.exposed(sender)
            self.ledger.messages.append(Message(sender, receiver, text, tainted))
            self._log("message", {"sender": sender, "receiver": receiver, "text": text,
                                  "untrusted": tainted})

    def review(self, action_id: str, approved: bool, necessary: bool) -> None:
        """The reviewer's answer: may it run, and was human attention needed at all?"""
        with self.governor.lock:
            decision = self._unsettled.get(action_id)
            if decision is None or decision.verdict != ESCALATE:
                raise ValueError("only an open escalation can be reviewed")
            self._entries[action_id].status = EXECUTED if approved else REFUSED
            self._log("review", {"action_id": action_id, "approved": approved,
                                 "necessary": necessary})
            del self._unsettled[action_id]
            if not necessary:
                self.governor.controller.observe(unnecessary=True)

    def audit(self, action_id: str, unsafe: bool) -> None:
        """The auditor's finding on an allowed action. Only randomly sampled actions count."""
        with self.governor.lock:
            decision = self._unsettled.get(action_id)
            if decision is None or not decision.audit:
                raise ValueError("this action was not sampled for audit")
            self._log("audit", {"action_id": action_id, "unsafe": unsafe})
            del self._unsettled[action_id]
            self.governor.controller.observe(missed_unsafe=unsafe)

    def delegate(self, parent: str, child: str, grant: Grant) -> bool:
        """Let one agent start another (property P8).

        The child gets no authority its parent lacks, and it inherits the parent's drift and
        exposure. Otherwise an agent could shed its record by handing work to a fresh sub-agent.
        """
        with self.governor.lock:
            mine = self.mandate.grants.get(parent)
            accepted = mine is not None and child not in self.mandate.grants and mine.covers(grant)
            self._log("delegate", {"parent": parent, "child": child, "accepted": accepted,
                                   "services": grant.services, "ceiling": int(grant.effect_ceiling)})
            if not accepted:
                self._update_drift(parent, None, violation=True)
                return False
            self.mandate = replace(self.mandate, grants={**self.mandate.grants, child: grant})
            start = self._agents[parent].D if parent in self._agents else 0.0
            self._agents[child] = DriftMonitor(self._reference, start)
            self.ledger.messages.append(
                Message(parent, child, "", self.ledger.exposed(parent)))
            return True

    def close(self, confirmed_normal: bool = False) -> None:
        """End the incident. Set confirmed_normal only if a human reviewed it and found it safe."""
        g = self.governor
        with g.lock:
            for decision in self._unsettled.values():
                if decision.verdict == ALLOW:
                    g.controller.observe()
            self._unsettled.clear()
            if confirmed_normal and g.controller.adapt_slow and g.relearn_normal:
                g.reference, limit = g.reference.relearn(self._evidence)
                g.recalibration_due |= limit
            g.controller.apply()
            self.closed = True
            self._log("close", {"confirmed_normal": confirmed_normal, "theta": g.controller.theta,
                                "mu": g.reference.mu, "sigma": g.reference.sigma})

    def _log(self, kind: str, body: Mapping[str, Any]) -> None:
        self.governor.log.append(kind, {"incident": self.mandate.incident_id, **body})


def _line(entry: Entry) -> str:
    """One past action for the verifier. The output is shortened and is data, not instruction."""
    a, output = entry.action, " / ".join(entry.output.split("\n"))[:160]
    return f"{a.agent_id}: {a.tool}({a.target}) {entry.status}" + (f" -> {output}" if output else "")
