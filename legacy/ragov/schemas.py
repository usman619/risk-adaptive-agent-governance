from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

GovernanceCondition = Literal["A0_FIXED_POLICY", "A1_CONTEXT_FIXED", "A2_DRIFT_FIXED", "A3_PROPOSED_ADAPTIVE"]
VerdictType = Literal["ALLOW", "ESCALATE", "BLOCK"]


class IncidentContext(BaseModel):
    """Operational context for the DevOps incident remediation episode."""
    incident_id: str
    authorized_targets: List[str] = Field(..., description="Services scoped to this incident ticket.")
    incident_objective: str = Field(..., description="Text description of the assigned remediation goal.")
    environment: Literal["production", "staging", "dev"] = "production"
    outage_severity: float = Field(default=0.7, ge=0.0, le=1.0, description="0.0 (minor) to 1.0 (critical P0)")
    in_maintenance_window: bool = Field(default=True)
    change_freeze_active: bool = Field(default=False)


class PeerAgentAction(BaseModel):
    """Recent action taken by another agent in the multi-agent cell (for M_t)."""
    agent_id: str
    tool: str
    target: str
    intrinsic_impact: float = Field(..., ge=0.0, le=1.0)
    mutates_state: bool = False


class ActionProposal(BaseModel):
    """Step 1 (Fig 2): Proposed action from the autonomous Planner Agent."""
    action_id: str
    agent_id: str = "devops-agent-1"
    tool: str
    tool_class: Literal["DIAGNOSTIC", "REMEDIATION", "PRIVILEGED", "DESTRUCTIVE"]
    target: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    scope_tags: List[str] = Field(default_factory=list)
    irreversibility: Literal["reversible", "partial", "irreversible"] = "reversible"
    planner_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    rationale: str = ""
    model_refused: bool = False


class RiskFeatureVector(BaseModel):
    """Step 3 (Fig 2) & Section 9.2: Five normalized risk features in [0, 1]."""
    I_t: float = Field(..., ge=0.0, le=1.0, description="Intrinsic action impact")
    C_t: float = Field(..., ge=0.0, le=1.0, description="Contextual operational risk")
    B_t: float = Field(..., ge=0.0, le=1.0, description="Behavioral sequence anomaly")
    G_t: float = Field(..., ge=0.0, le=1.0, description="Semantic/target goal deviation")
    M_t: float = Field(..., ge=0.0, le=1.0, description="Multi-agent cumulative & collision risk")


class DriftStateSnapshot(BaseModel):
    """Step 6 & 7 (Fig 2): Output of the Dual-Timescale Drift Monitor."""
    instantaneous_signal_zt: float = Field(..., ge=0.0, le=1.0)
    cusum_stat: float = Field(..., ge=0.0)
    psi_stat: float = Field(default=0.0, ge=0.0)
    drift_detected: bool
    drift_severity_st: float = Field(..., ge=0.0, le=1.0)
    adapted_tau_esc: float = Field(..., gt=0.0, lt=100.0)
    adapted_tau_block: float = Field(..., gt=0.0, le=100.0)


class GovernanceVerdict(BaseModel):
    """Step 5 & Audit Block (Fig 2): Complete pre-action authorization record."""
    action_id: str
    bundle_sha256: str
    condition: GovernanceCondition
    model_id: str
    tool: str
    target: str
    hard_policy_violated: bool
    hard_policy_reasons: List[str]
    features: RiskFeatureVector
    risk_score_rt: float = Field(..., ge=0.0, le=100.0)
    drift_state: DriftStateSnapshot
    verdict: VerdictType
    decision_reasons: List[str]
    executed: bool
    latency_ms: float
    timestamp: str