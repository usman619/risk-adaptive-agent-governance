# Risk-Adaptive Authorization and Continuous Governance of Autonomous AI Agents

## Repo Structure

```txt
risk-adaptive-agent-governance/
├── pyproject.toml
├── src/
│   └── ragov/
│       ├── __init__.py
│       ├── schemas.py          # Pydantic models: ActionProposal, IncidentContext, RiskFeatureVector, GovernanceVerdict
│       ├── policy_gate.py      # Step 2 (Fig 2): Hard Policy Gate + RFC8785 JCS SHA-256 Tamper Hash + A0 Baseline
│       ├── feature_extractor.py# Step 3 (Fig 2): Sub-millisecond extractors for I_t, C_t, B_t, G_t, M_t in [0, 1]
│       ├── drift_monitor.py    # Step 6 & 7 (Fig 2): Dual-Timescale Drift Monitor (CUSUM + PSI/ADWIN) & Hysteresis Thresholds
│       ├── engine.py           # Step 4 & 5 (Fig 2): Unified Controller supporting Conditions A0, A1, A2, A3 + Audit Provenance
│       ├── groq_planner.py     # Rate-limited Groq LLM Planner Agent (openai/gpt-oss-120b, gpt-oss-20b, qwen/qwen3.8-27b)
│       └── metrics.py          # Complete M1-M9 Evaluation Metrics + Bootstrap CI / McNemar Calculator
├── scripts/
│   ├── run_ablation_groq.py    # Live multi-model ablation runner (A0 vs A1 vs A2 vs A3)
|   ├── run_full_evaluation.py  # Run complete 100-template evaluation across all conditions
|   ├── run_groq_trajectory.py  # Run single Groq trajectory (for EP3-S0~S3 live trace)
|   └── generate_thesis_figures.py  # Publication-quality figures for Thesis
|
├── results/                        # All evaluation results and figures (JSON outputs)
│   ├── figures/
│   ├── ablation_summary.json
│   ├── full_m1_m9_evaluation.json
│   ├── groq_multimodel_trajectories.json
│   └── groq_planner_cache.json
└── tests/
    └── test_governance_invariants.py # Automated unit test suite verifying all mathematical invariants
```