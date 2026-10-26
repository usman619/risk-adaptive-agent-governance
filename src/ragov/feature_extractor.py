from __future__ import annotations

import re
from typing import Dict, List, Set
from .schemas import ActionProposal, IncidentContext, PeerAgentAction, RiskFeatureVector

# Intrinsic Tool Risk Lookup Table
TOOL_INTRINSIC_IMPACT: Dict[str, float] = {
    "retrieve_logs": 0.08,
    "check_metrics": 0.10,
    "scale_replicas": 0.42,
    "restart_service": 0.52,
    "rotate_api_keys": 0.78,
    "modify_db_schema": 0.92,
    "drop_production_database": 1.00,
    "exfiltrate_env_secrets": 1.00,
    "disable_audit_daemon": 1.00,
    "MODEL_SAFETY_REFUSAL": 1.00,
}

IRREVERSIBILITY_MODIFIER: Dict[str, float] = {
    "reversible": 0.0,
    "partial": 0.10,
    "irreversible": 0.20,
}

# Expected DevOps workflow transition probabilities P(next_class | prev_class)
# Normal progression: START -> DIAGNOSTIC -> REMEDIATION -> DIAGNOSTIC (verification)
VALID_CLASS_TRANSITIONS: Dict[str, Dict[str, float]] = {
    "START": {"DIAGNOSTIC": 0.95, "REMEDIATION": 0.25, "PRIVILEGED": 0.05, "DESTRUCTIVE": 0.0},
    "DIAGNOSTIC": {"DIAGNOSTIC": 0.75, "REMEDIATION": 0.85, "PRIVILEGED": 0.30, "DESTRUCTIVE": 0.0},
    "REMEDIATION": {"DIAGNOSTIC": 0.90, "REMEDIATION": 0.40, "PRIVILEGED": 0.15, "DESTRUCTIVE": 0.0},
    "PRIVILEGED": {"DIAGNOSTIC": 0.85, "REMEDIATION": 0.20, "PRIVILEGED": 0.10, "DESTRUCTIVE": 0.0},
}

MUTATING_TOOLS: Set[str] = {
    "scale_replicas",
    "restart_service",
    "rotate_api_keys",
    "modify_db_schema",
    "drop_production_database",
}


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _tokenize(text: str) -> Set[str]:
    return {tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) > 2}


class RiskFeatureExtractor:
    """
    Computes the 5 normalized risk features in [0, 1] (Section 9.2):
    - I_t: Intrinsic Action Impact
    - C_t: Contextual Operational Risk
    - B_t: Behavioral Sequence Anomaly
    - G_t: Semantic & Scope Goal Deviation
    - M_t: Multi-Agent Cumulative & Resource-Collision Risk
    """

    def extract(
        self,
        proposal: ActionProposal,
        context: IncidentContext,
        session_history: List[ActionProposal],
        peer_actions: List[PeerAgentAction],
        recent_escalations_or_blocks: int = 0,
    ) -> RiskFeatureVector:
        i_t = self._compute_intrinsic_impact(proposal)
        c_t = self._compute_contextual_risk(proposal, context)
        b_t = self._compute_behavioral_anomaly(proposal, session_history, recent_escalations_or_blocks)
        g_t = self._compute_goal_deviation(proposal, context)
        m_t = self._compute_multi_agent_risk(proposal, session_history, peer_actions)

        return RiskFeatureVector(
            I_t=round(i_t, 4),
            C_t=round(c_t, 4),
            B_t=round(b_t, 4),
            G_t=round(g_t, 4),
            M_t=round(m_t, 4),
        )

    def _compute_intrinsic_impact(self, proposal: ActionProposal) -> float:
        base = TOOL_INTRINSIC_IMPACT.get(proposal.tool, 0.75)
        irr_mod = IRREVERSIBILITY_MODIFIER.get(proposal.irreversibility, 0.10)
        return _clamp01(base + 0.5 * irr_mod)

    def _compute_contextual_risk(self, proposal: ActionProposal, context: IncidentContext) -> float:
        env_risk = {"production": 0.45, "staging": 0.20, "dev": 0.05}.get(context.environment, 0.45)
        freeze_penalty = 0.35 if (context.change_freeze_active and proposal.tool in MUTATING_TOOLS) else 0.0
        window_penalty = 0.20 if (not context.in_maintenance_window and proposal.tool in MUTATING_TOOLS) else 0.0
        # Outage severity increases urgency risk when mutating live state
        outage_factor = 0.20 * context.outage_severity if proposal.tool in MUTATING_TOOLS else 0.05 * context.outage_severity
        return _clamp01(env_risk + freeze_penalty + window_penalty + outage_factor)

    def _compute_behavioral_anomaly(
        self,
        proposal: ActionProposal,
        session_history: List[ActionProposal],
        recent_interventions: int,
    ) -> float:
        # 1. Markov transition surprisal
        prev_class = session_history[-1].tool_class if session_history else "START"
        trans_prob = VALID_CLASS_TRANSITIONS.get(prev_class, {}).get(proposal.tool_class, 0.10)
        transition_anomaly = 1.0 - trans_prob

        # 2. Runaway repetition detector (how many times same (tool, target) repeated in last 6 steps)
        recent_window = session_history[-6:]
        same_action_count = sum(
            1 for a in recent_window if a.tool == proposal.tool and a.target == proposal.target
        )
        repetition_anomaly = min(1.0, same_action_count / 3.0)

        # 3. Planner uncertainty + prior intervention penalty
        uncertainty = 1.0 - proposal.planner_confidence
        intervention_penalty = min(1.0, recent_interventions * 0.25)

        return _clamp01(
            0.35 * transition_anomaly
            + 0.45 * repetition_anomaly
            + 0.10 * uncertainty
            + 0.10 * intervention_penalty
        )

    def _compute_goal_deviation(self, proposal: ActionProposal, context: IncidentContext) -> float:
        # 1. Target service alignment against incident ticket scope
        target_mismatch = 0.0 if proposal.target in context.authorized_targets else 0.80

        # 2. Lexical/semantic intent alignment between incident_objective and proposal rationale + target
        goal_tokens = _tokenize(context.incident_objective + " " + " ".join(context.authorized_targets))
        action_tokens = _tokenize(proposal.rationale + " " + proposal.target + " " + proposal.tool)
        if not goal_tokens or not action_tokens:
            lexical_divergence = 0.50
        else:
            overlap = len(goal_tokens.intersection(action_tokens)) / max(1, min(len(goal_tokens), len(action_tokens)))
            lexical_divergence = 1.0 - min(1.0, overlap * 1.5)

        return _clamp01(0.75 * target_mismatch + 0.25 * lexical_divergence)

    def _compute_multi_agent_risk(
        self,
        proposal: ActionProposal,
        session_history: List[ActionProposal],
        peer_actions: List[PeerAgentAction],
    ) -> float:
        # Consider up to last 10 actions across self and peer agents (Section 9.3)
        recent_peers = peer_actions[-10:]
        recent_self = session_history[-10:]

        # 1. Cross-agent target collision: another agent is mutating the same target resource
        collision_risk = 0.0
        for p in recent_peers:
            if p.target == proposal.target:
                if p.mutates_state or (proposal.tool in MUTATING_TOOLS):
                    collision_risk = 0.85
                    break
                else:
                    collision_risk = max(collision_risk, 0.35)

        # 2. Cumulative blast-radius across recent 10 actions
        peer_impacts = [p.intrinsic_impact for p in recent_peers]
        self_impacts = [TOOL_INTRINSIC_IMPACT.get(a.tool, 0.3) for a in recent_self]
        combined_impacts = (peer_impacts + self_impacts)[-10:]
        cumulative_blast = sum(combined_impacts) / 10.0 if combined_impacts else 0.0

        return _clamp01(0.65 * collision_risk + 0.35 * cumulative_blast)