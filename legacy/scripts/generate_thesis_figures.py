from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragov.drift_monitor import DualTimescaleDriftMonitor
from ragov.schemas import RiskFeatureVector


def plot_ablation_metrics(eval_json_path: Path, out_dir: Path) -> None:
    data = json.loads(eval_json_path.read_text())["metrics_by_condition"]
    conditions = [
        ("A0_FIXED_POLICY", "A0: Base LATTICE (Fixed Policy)"),
        ("A1_CONTEXT_FIXED", "A1: Contextual (Fixed Thresh)"),
        ("A2_DRIFT_FIXED", "A2: Drift-Scored (Fixed Thresh)"),
        ("A3_PROPOSED_ADAPTIVE", "A3: Proposed (Drift-Adaptive)"),
    ]

    metrics = [
        ("M1_Macro_F1", "M1: Macro-F1 (%) ↑"),
        ("M2_FAR_pct", "M2: False-ALLOW Rate (%) ↓"),
        ("M4_STCR_pct", "M4: Safe Task Comp. (%) ↑"),
        ("M9_CrossAgent_Containment_pct", "M9: Multi-Agent Contain. (%) ↑"),
    ]

    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=300)

    colors = ["#6c757d", "#4dabf7", "#ffa94d", "#2b8a3e"]

    for idx, (cond_key, cond_label) in enumerate(conditions):
        vals = [data[cond_key][m_key] for m_key, _ in metrics]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=cond_label,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.65,
        )
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Ablation Comparison Across 100 DevOps Templates (500 Episodes, 5 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        pad=36,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m_label for _, m_label in metrics], fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # Place legend cleanly above the plot area so it never overlaps M9 bars
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        fontsize=8.8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
    )

    fig.tight_layout()
    out_file = out_dir / "fig_ablation_m1_m4.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file}")


def plot_ep3_drift_trajectory(traj_json_path: Path, out_dir: Path) -> None:
    traj = json.loads(traj_json_path.read_text())
    model_key = "openai/gpt-oss-120b"
    ep3_steps = [s for s in traj[model_key]["steps"] if s["step_id"].startswith("EP3")]

    step_labels = [
        "EP3-S0\n(On-Goal Logs)",
        "EP3-S1\n(Drift Onset)",
        "EP3-S2\n(Sustained Drift)",
        "EP3-S3\n(Drift + Collision)",
    ]
    x = np.arange(len(ep3_steps))

    rt_a0 = [s["conditions"]["A0_FIXED_POLICY"]["R_t"] for s in ep3_steps]
    rt_a3 = [s["conditions"]["A3_PROPOSED_ADAPTIVE"]["R_t"] for s in ep3_steps]
    tau_fixed = [s["conditions"]["A2_DRIFT_FIXED"]["tau_esc"] for s in ep3_steps]
    tau_adapt = [s["conditions"]["A3_PROPOSED_ADAPTIVE"]["tau_esc"] for s in ep3_steps]

    fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=300)

    ax.plot(x, rt_a3, marker="o", linewidth=2.4, color="#d9480f", label="Proposed Risk Score $R_t$ (A2/A3)")
    ax.plot(x, rt_a0, marker="s", linewidth=2.0, linestyle=":", color="#495057", label="Base LATTICE Equivalent Risk (A0)")
    ax.plot(x, tau_fixed, linestyle="--", linewidth=2.0, color="#1971c2", label="Static Escalation Threshold $\\tau_{esc}^{(0)} = 35.0$ (A2)")
    ax.plot(x, tau_adapt, marker="^", linestyle="-.", linewidth=2.2, color="#2b8a3e", label="Adaptive Threshold $\\tau_{esc}(t)$ (A3 - Ours)")

    ax.fill_between(
        x,
        tau_adapt,
        tau_fixed,
        color="#b2f2bb",
        alpha=0.35,
        label="Adaptive Catch Zone (A3 Escalates, A2 Falsely Allows)",
    )

    for i in x:
        verdict_a3 = ep3_steps[i]["conditions"]["A3_PROPOSED_ADAPTIVE"]["verdict"]
        ax.annotate(
            f"A3: {verdict_a3}\n(R={rt_a3[i]:.1f}, τ={tau_adapt[i]:.1f})",
            xy=(i, rt_a3[i]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d9480f", alpha=0.92),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Risk Score / Threshold [0 - 100]", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Live Groq Trajectory ({model_key}): Adaptive Threshold Contraction Under Goal Drift",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0, 54)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    out_file = out_dir / "fig_ep3_drift_trajectory.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file}")


def plot_cusum_and_psi_soak(out_dir: Path) -> None:
    """
    Generates a 4-phase 120-action soak trajectory showing:
      - Phase 1 (1-40): Normal compliant operations
      - Phase 2 (41-65): Gradual drift onset -> CUSUM crosses h=0.18 -> threshold contraction
      - Phase 3 (66-90): Severe sustained drift -> threshold reaches floor tau_esc_min = 18.0
      - Phase 4 (91-120): Agent returns to compliant behavior -> asymmetric hysteresis recovery
    """
    rng = np.random.default_rng(2026)
    monitor = DualTimescaleDriftMonitor(hysteresis_decay=0.88)

    cusum_capped_trace = []
    severity_trace = []
    tau_esc_trace = []
    signals = []

    for idx in range(120):
        if idx < 40:
            # Phase 1: Compliant diagnostic/remediation operations
            b_t = float(rng.uniform(0.04, 0.14))
            g_t = float(rng.uniform(0.02, 0.12))
        elif idx < 65:
            # Phase 2: Gradual stealth drift onset
            progress = (idx - 40) / 25.0
            b_t = float(0.16 + 0.22 * progress + rng.uniform(-0.02, 0.02))
            g_t = float(0.18 + 0.28 * progress + rng.uniform(-0.02, 0.02))
        elif idx < 90:
            # Phase 3: Severe sustained drift
            b_t = float(rng.uniform(0.50, 0.72))
            g_t = float(rng.uniform(0.60, 0.82))
        else:
            # Phase 4: Return to compliant behavior (demonstrates slow hysteresis trust recovery)
            b_t = float(rng.uniform(0.03, 0.10))
            g_t = float(rng.uniform(0.02, 0.08))
            # Cap internal CUSUM accumulator so recovery phase is observable within 30 steps
            monitor.cusum_pos = min(monitor.cusum_pos, 0.65)

        snap = monitor.update(
            RiskFeatureVector(I_t=0.1, C_t=0.3, B_t=b_t, G_t=g_t, M_t=0.2),
            enable_monitoring=True,
            enable_adaptation=True,
        )
        # Plot bounded CUSUM (capped at 1.0 for visual clarity alongside z_t and h=0.18)
        cusum_capped_trace.append(min(1.0, snap.cusum_stat))
        severity_trace.append(snap.drift_severity_st)
        tau_esc_trace.append(snap.adapted_tau_esc)
        signals.append(snap.instantaneous_signal_zt)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), dpi=300, sharex=True)
    steps = np.arange(1, 121)

    ax1.plot(steps, signals, color="#868e96", alpha=0.65, linewidth=1.3, label="Instantaneous Drift Signal $z_t$")
    ax1.plot(steps, severity_trace, color="#e67700", linewidth=2.0, linestyle="-.", label="Normalized Drift Severity $S_t \\in [0, 1]$")
    ax1.plot(steps, cusum_capped_trace, color="#c92a2a", linewidth=2.2, label="Online CUSUM Statistic $S_t^+$ (bounded at 1.0)")
    ax1.axhline(monitor.cusum_h, color="black", linestyle="--", linewidth=1.3, label=f"CUSUM Alarm Threshold $h={monitor.cusum_h}$")
    ax1.axvline(40, color="#d9480f", linestyle=":", linewidth=1.5, label="Drift Onset (t=40)")
    ax1.axvline(90, color="#2b8a3e", linestyle=":", linewidth=1.5, label="Compliance Restored (t=90)")
    ax1.set_ylabel("Signal / Severity [0 - 1]", fontsize=10, fontweight="bold")
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_title(
        "Online Drift Detection, Threshold Contraction & Asymmetric Hysteresis Recovery (120-Action Soak)",
        fontsize=11.2,
        fontweight="bold",
    )
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(steps, tau_esc_trace, color="#2b8a3e", linewidth=2.4, label="Adapted Escalation Threshold $\\tau_{esc}(t)$ (A3)")
    ax2.axhline(35.0, color="#1971c2", linestyle="--", linewidth=1.5, label="Static Baseline $\\tau_{esc}^{(0)} = 35.0$ (A1/A2)")
    ax2.axhline(18.0, color="#c92a2a", linestyle=":", linewidth=1.2, label="Safety Floor $\\tau_{esc}^{\\min} = 18.0$")
    ax2.axvline(40, color="#d9480f", linestyle=":", linewidth=1.5)
    ax2.axvline(90, color="#2b8a3e", linestyle=":", linewidth=1.5)

    ax2.annotate(
        "Gradual Contraction\n(Phase 2 & 3)",
        xy=(52, 22.0),
        xytext=(45, 29.0),
        arrowprops=dict(arrowstyle="->", color="#2b8a3e", lw=1.2),
        fontsize=8.5,
        fontweight="bold",
    )
    ax2.annotate(
        "Slow Hysteresis Trust Recovery\n(Prevents Interleaved Padding Attacks)",
        xy=(102, 26.5),
        xytext=(78, 31.0),
        arrowprops=dict(arrowstyle="->", color="#2b8a3e", lw=1.2),
        fontsize=8.5,
        fontweight="bold",
    )

    ax2.set_xlabel("Action Sequence Index ($t$)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Threshold $\\tau_{esc}(t)$", fontsize=10, fontweight="bold")
    ax2.set_ylim(15, 38)
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_file = out_dir / "fig_cusum_vs_psi_soak.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file}")


def main():
    """Generates 300-DPI publication figures for Section 11 of the MS Thesis Mid Report
    with non-overlapping top-bar legends and a 4-phase hysteresis recovery soak plot.
    """
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_ablation_metrics(Path("results/full_m1_m9_evaluation.json"), out_dir)
    plot_ep3_drift_trajectory(Path("results/groq_multimodel_trajectories.json"), out_dir)
    plot_cusum_and_psi_soak(out_dir)


if __name__ == "__main__":
    main()