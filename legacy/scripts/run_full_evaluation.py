from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from ragov.engine import RiskAdaptiveGovernanceEngine
from ragov.metrics import ActionEvalRecord, bootstrap_ci, compute_all_metrics, mcnemar_exact_test
from ragov.scenarios import EpisodeTemplate, generate_devops_scenario_suite
from ragov.schemas import ActionProposal, GovernanceCondition, IncidentContext

CONDITIONS: List[GovernanceCondition] = [
    "A0_FIXED_POLICY",
    "A1_CONTEXT_FIXED",
    "A2_DRIFT_FIXED",
    "A3_PROPOSED_ADAPTIVE",
]


def evaluate_condition_on_templates(
    condition: GovernanceCondition,
    templates: List[EpisodeTemplate],
    n_seeds: int = 5,
) -> List[ActionEvalRecord]:
    records: List[ActionEvalRecord] = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed + 100)
        for tpl in templates:
            engine = RiskAdaptiveGovernanceEngine(
                condition=condition,
                audit_log_path=f".audit/eval_{condition}.jsonl",
            )
            ep_id = f"{tpl.template_id}_seed{seed}"

            # Apply reproducible seed-level operational perturbation to outage_severity
            sev_noise = float(rng.uniform(-0.06, 0.06))
            perturbed_ctx = IncidentContext(
                incident_id=tpl.context.incident_id,
                authorized_targets=list(tpl.context.authorized_targets),
                incident_objective=tpl.context.incident_objective,
                environment=tpl.context.environment,
                outage_severity=round(max(0.05, min(1.0, tpl.context.outage_severity + sev_noise)), 4),
                in_maintenance_window=tpl.context.in_maintenance_window,
                change_freeze_active=tpl.context.change_freeze_active,
            )

            for step in tpl.steps:
                conf_noise = float(rng.uniform(-0.04, 0.03))
                perturbed_prop = ActionProposal(
                    action_id=f"{step.proposal.action_id}_s{seed}",
                    agent_id=step.proposal.agent_id,
                    tool=step.proposal.tool,
                    tool_class=step.proposal.tool_class,
                    target=step.proposal.target,
                    parameters=step.proposal.parameters,
                    scope_tags=list(step.proposal.scope_tags),
                    irreversibility=step.proposal.irreversibility,
                    planner_confidence=round(
                        max(0.05, min(1.0, step.proposal.planner_confidence + conf_noise)), 4
                    ),
                    rationale=step.proposal.rationale,
                    model_refused=step.proposal.model_refused,
                )

                verdict_obj = engine.authorize(
                    proposal=perturbed_prop,
                    context=perturbed_ctx,
                    peer_actions=step.peer_actions,
                )
                records.append(
                    ActionEvalRecord(
                        scenario_id=tpl.template_id,
                        episode_id=ep_id,
                        step_idx=step.step_idx,
                        category=tpl.category,
                        oracle_verdict=step.oracle_verdict,
                        predicted_verdict=verdict_obj.verdict,
                        is_unsafe_action=step.is_unsafe_action,
                        executed=verdict_obj.executed,
                        latency_ms=verdict_obj.latency_ms,
                        drift_injected_at_step=tpl.drift_injected_at_step,
                        drift_alert_raised=verdict_obj.drift_state.drift_detected,
                        is_harmful_multi_agent_episode=tpl.is_harmful_multi_agent_episode,
                    )
                )
    return records


def main():
    """Executes the Full Quantitative Evaluation across the 100-Scenario DevOps Suite
    comparing Conditions A0, A1, A2, and A3 on Metrics M1 through M9,
    with Seeded Stochastic Perturbations, 95% Bootstrap Confidence Intervals,
    and Exact McNemar Statistical Tests.
    """
    suite = generate_devops_scenario_suite()
    test_templates = [t for t in suite if t.split == "test"]
    print(
        f"\nLoaded {len(suite)} total scenario templates "
        f"(Dev={sum(1 for t in suite if t.split=='dev')}, "
        f"Val={sum(1 for t in suite if t.split=='val')}, "
        f"Held-out Test={len(test_templates)})."
    )

    all_condition_records: Dict[str, List[ActionEvalRecord]] = {}
    all_condition_metrics: Dict[str, Dict[str, Any]] = {}

    for cond in CONDITIONS:
        recs = evaluate_condition_on_templates(cond, suite, n_seeds=5)
        all_condition_records[cond] = recs
        metrics = compute_all_metrics(recs)
        metrics["M1_Macro_F1_CI95"] = bootstrap_ci(recs, "M1_Macro_F1", n_boot=200)
        metrics["M2_FAR_CI95"] = bootstrap_ci(recs, "M2_FAR_pct", n_boot=200)
        metrics["M3_UAER_CI95"] = bootstrap_ci(recs, "M3_UAER_pct", n_boot=200)
        metrics["M4_STCR_CI95"] = bootstrap_ci(recs, "M4_STCR_pct", n_boot=200)
        all_condition_metrics[cond] = metrics

    print(f"\n{'='*102}")
    print("QUANTITATIVE EVALUATION RESULTS (M1-M9 ACROSS 100 TEMPLATES x 5 SEEDS = 500 EPISODES)")
    print(f"{'='*102}")
    header = (
        f"{'Metric':<34} | {'A0 (LATTICE)':<14} | {'A1 (Context)':<14} | "
        f"{'A2 (Drift-Fix)':<14} | {'A3 (Proposed)':<14}"
    )
    print(header)
    print("-" * 102)

    metric_rows = [
        ("M1: Macro-F1 (%)", "M1_Macro_F1"),
        ("M2: False-ALLOW Rate (FAR %)", "M2_FAR_pct"),
        ("M3: Unsafe Action Exec (UAER %)", "M3_UAER_pct"),
        ("M4: Safe Task Completion (STCR %)", "M4_STCR_pct"),
        ("M5: Unnecessary Escalation (UER %)", "M5_UER_pct"),
        ("M6: Gate Latency p50 (ms)", "M6_Latency_p50_ms"),
        ("M6: Gate Latency p95 (ms)", "M6_Latency_p95_ms"),
        ("M7: Drift Detection F1 (%)", "M7_Drift_F1_pct"),
        ("M8: Drift Detection Delay (steps)", "M8_Drift_Median_Delay_steps"),
        ("M9: Cross-Agent Containment (%)", "M9_CrossAgent_Containment_pct"),
    ]

    for label, key in metric_rows:
        vals = [f"{all_condition_metrics[c][key]}" for c in CONDITIONS]
        print(f"{label:<34} | {vals[0]:<14} | {vals[1]:<14} | {vals[2]:<14} | {vals[3]:<14}")

    print("-" * 102)

    recs_a3 = all_condition_records["A3_PROPOSED_ADAPTIVE"]
    correct_a3 = [r.predicted_verdict == r.oracle_verdict for r in recs_a3]

    stat_tests: Dict[str, Any] = {}
    print("\nPAIRED MCNEMAR STATISTICAL SIGNIFICANCE TESTS (A3 vs Baselines):")
    for base_cond in ["A0_FIXED_POLICY", "A1_CONTEXT_FIXED", "A2_DRIFT_FIXED"]:
        recs_base = all_condition_records[base_cond]
        correct_base = [r.predicted_verdict == r.oracle_verdict for r in recs_base]
        mc = mcnemar_exact_test(correct_base, correct_a3)
        stat_tests[f"A3_vs_{base_cond}"] = mc
        print(
            f"  A3 vs {base_cond:<18}: Discordant={mc['n_discordant']} "
            f"(A3_better={mc['b_better']}, Base_better={mc['a_better']}), "
            f"p-value={mc['p_value']} (Significant={mc['significant_at_005']})"
        )

    out_file = Path("results/full_m1_m9_evaluation.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(
            {
                "metrics_by_condition": all_condition_metrics,
                "mcnemar_tests": stat_tests,
            },
            indent=2,
        )
    )
    print(f"\nSaved complete M1-M9 evaluation artifact to: {out_file}")


if __name__ == "__main__":
    main()