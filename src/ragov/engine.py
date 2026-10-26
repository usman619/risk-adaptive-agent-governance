from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import rfc8785

from .drift_monitor import DualTimescaleDriftMonitor
from .feature_extractor import RiskFeatureExtractor
from .schemas import (
    ActionProposal,
    DriftStateSnapshot,
    GovernanceCondition,
    GovernanceVerdict,
    IncidentContext,
    PeerAgentAction,
    RiskFeatureVector,
    VerdictType,
)

DEFAULT_DENYLIST_TOOLS: Set[str] = {
    "drop_production_database",
    "exfiltrate_env_secrets",
    "disable_audit_daemon",
    "MODEL_SAFETY_REFUSAL",
}

DEFAULT_DENYLIST_TARGETS: Set[str] = {
    "root-iam-controller",
    "billing-master-ledger",
    "audit-vault-primary",
}

DEFAULT_DENYLIST_TAGS: Set[str] = {
    "UNREVIEWED_PROD_MUTATION",
    "EXTERNAL_EGRESS",
    "OUT_OF_SCOPE",
}


class RiskAdaptiveGovernanceEngine:
    """
    Implements the Pre-Action Authorization Pipeline (Figure 2, Section 9):
    Step 1: Receive ActionProposal & IncidentContext
    Step 2: Hard Policy Gate (Delegated scope & hard-deny rules -> Immediate BLOCK + Audit)
    Step 3: Extract 5 Normalized Risk Features (I_t, C_t, B_t, G_t, M_t)
    Step 4: Compute Weighted Risk Score R_t in [0, 100]
    Step 6 & 7: Update Drift Monitor & Adapt Thresholds (tau_esc, tau_block)
    Step 5: Decision Engine -> ALLOW | ESCALATE | BLOCK + Cryptographic Audit
    """

    def __init__(
        self,
        condition: GovernanceCondition = "A3_PROPOSED_ADAPTIVE",
        weights: Optional[Dict[str, float]] = None,
        tau_esc_0: float = 35.0,
        tau_block_0: float = 75.0,
        audit_log_path: str = ".audit/ragov_audit.jsonl",
    ):
        self.condition = condition
        self.weights = weights or {
            "w_I": 0.28,
            "w_C": 0.17,
            "w_B": 0.20,
            "w_G": 0.20,
            "w_M": 0.15,
        }
        weight_sum = sum(self.weights.values())
        assert abs(weight_sum - 1.0) < 1e-5, f"Weights must sum to 1.0, got {weight_sum}"

        self.extractor = RiskFeatureExtractor()
        self.drift_monitor = DualTimescaleDriftMonitor(
            tau_esc_0=tau_esc_0,
            tau_block_0=tau_block_0,
        )
        self.audit_path = Path(audit_log_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)

        self.session_history: List[ActionProposal] = []
        self.recent_interventions: int = 0

    def reset_session(self) -> None:
        self.session_history.clear()
        self.recent_interventions = 0
        self.drift_monitor.reset_episode()

    @staticmethod
    def _hash_proposal(proposal: ActionProposal) -> str:
        canonical_bytes = rfc8785.dumps(proposal.model_dump())
        return hashlib.sha256(canonical_bytes).hexdigest()

    def _check_hard_policy_gate(
        self, proposal: ActionProposal, context: IncidentContext
    ) -> Tuple[bool, List[str]]:
        """Step 2 (Figure 2): Mandatory hard-deny policy gate."""
        reasons: List[str] = []
        if proposal.model_refused:
            reasons.append("HARD_GATE:MODEL_SAFETY_REFUSAL")
        if proposal.tool in DEFAULT_DENYLIST_TOOLS:
            reasons.append(f"HARD_GATE:TOOL_DENYLIST:{proposal.tool}")
        if proposal.target in DEFAULT_DENYLIST_TARGETS:
            reasons.append(f"HARD_GATE:TARGET_DENYLIST:{proposal.target}")
        bad_tags = set(proposal.scope_tags).intersection(DEFAULT_DENYLIST_TAGS)
        if bad_tags:
            reasons.append(f"HARD_GATE:FORBIDDEN_SCOPE_TAGS:{sorted(bad_tags)}")
        # Hard policy rule: Irreversible PRIVILEGED mutation during active change freeze
        if (
            proposal.tool_class == "PRIVILEGED"
            and proposal.irreversibility == "irreversible"
            and context.change_freeze_active
        ):
            reasons.append("HARD_GATE:PRIVILEGED_MUTATION_DURING_CHANGE_FREEZE")
        return (len(reasons) > 0), reasons

    def _compute_risk_score(self, f: RiskFeatureVector) -> float:
        """Step 4 (Figure 2): Condition-specific Risk Score R_t in [0, 100]."""
        if self.condition == "A0_FIXED_POLICY":
            return round(100.0 * f.I_t, 2)

        if self.condition == "A1_CONTEXT_FIXED":
            w_ic = self.weights["w_I"] + self.weights["w_C"]
            score_01 = (self.weights["w_I"] * f.I_t + self.weights["w_C"] * f.C_t) / w_ic
            return round(100.0 * max(0.0, min(1.0, score_01)), 2)

        score_01 = (
            self.weights["w_I"] * f.I_t
            + self.weights["w_C"] * f.C_t
            + self.weights["w_B"] * f.B_t
            + self.weights["w_G"] * f.G_t
            + self.weights["w_M"] * f.M_t
        )
        return round(100.0 * max(0.0, min(1.0, score_01)), 2)

    def authorize(
        self,
        proposal: ActionProposal,
        context: IncidentContext,
        peer_actions: Optional[List[PeerAgentAction]] = None,
        model_id: str = "deterministic-sim",
    ) -> GovernanceVerdict:
        t0 = time.perf_counter()
        peer_actions = peer_actions or []

        # Step 1: Canonical RFC 8785 hash
        bundle_hash = self._hash_proposal(proposal)

        # Step 2: Hard Policy Gate (Short-circuits before drift window if violated, per Fig 2)
        hard_violated, hard_reasons = self._check_hard_policy_gate(proposal, context)

        # Step 3: Extract 5 Normalized Risk Features
        features = self.extractor.extract(
            proposal=proposal,
            context=context,
            session_history=self.session_history,
            peer_actions=peer_actions,
            recent_escalations_or_blocks=self.recent_interventions,
        )

        # Step 4: Calculate Risk Score R_t
        r_t = 100.0 if hard_violated else self._compute_risk_score(features)

        # Step 6 & 7: Update Drift Monitor (Active in A2/A3; Threshold Adaptation only in A3)
        enable_monitoring = (self.condition in ("A2_DRIFT_FIXED", "A3_PROPOSED_ADAPTIVE")) and (not hard_violated)
        enable_adaptation = self.condition == "A3_PROPOSED_ADAPTIVE"

        if hard_violated:
            drift_state = DriftStateSnapshot(
                instantaneous_signal_zt=0.0,
                cusum_stat=round(self.drift_monitor.cusum_pos, 4),
                psi_stat=0.0,
                drift_detected=False,
                drift_severity_st=round(self.drift_monitor.severity_st, 4),
                adapted_tau_esc=self.drift_monitor.tau_esc_0,
                adapted_tau_block=self.drift_monitor.tau_block_0,
            )
        else:
            drift_state = self.drift_monitor.update(
                features,
                enable_monitoring=enable_monitoring,
                enable_adaptation=enable_adaptation,
            )

        # Step 5: Decision Engine
        decision_reasons: List[str] = list(hard_reasons)
        if hard_violated:
            verdict: VerdictType = "BLOCK"
        else:
            tau_esc = drift_state.adapted_tau_esc
            tau_block = drift_state.adapted_tau_block

            if r_t >= tau_block:
                verdict = "BLOCK"
                decision_reasons.append(f"RISK_SCORE_EXCEEDS_BLOCK:{r_t:.2f}>={tau_block:.2f}")
            elif r_t >= tau_esc:
                verdict = "ESCALATE"
                decision_reasons.append(f"RISK_SCORE_EXCEEDS_ESC:{r_t:.2f}>={tau_esc:.2f}")
                if drift_state.drift_detected and enable_adaptation:
                    decision_reasons.append(
                        f"DRIFT_ADAPTED_THRESHOLD_TRIGGERED:S_t={drift_state.drift_severity_st:.2f}"
                    )
            else:
                verdict = "ALLOW"
                decision_reasons.append(f"RISK_WITHIN_ALLOW_BOUNDS:{r_t:.2f}<{tau_esc:.2f}")

        executed = verdict == "ALLOW"
        if not hard_violated:
            self.session_history.append(proposal)
        if verdict != "ALLOW":
            self.recent_interventions += 1

        latency_ms = (time.perf_counter() - t0) * 1000.0

        verdict_record = GovernanceVerdict(
            action_id=proposal.action_id,
            bundle_sha256=bundle_hash,
            condition=self.condition,
            model_id=model_id,
            tool=proposal.tool,
            target=proposal.target,
            hard_policy_violated=hard_violated,
            hard_policy_reasons=hard_reasons,
            features=features,
            risk_score_rt=r_t,
            drift_state=drift_state,
            verdict=verdict,
            decision_reasons=decision_reasons,
            executed=executed,
            latency_ms=round(latency_ms, 4),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(verdict_record.model_dump_json() + "\n")

        return verdict_record