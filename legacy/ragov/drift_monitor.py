from __future__ import annotations

import math
from typing import List
import numpy as np
from .schemas import DriftStateSnapshot, RiskFeatureVector


class DualTimescaleDriftMonitor:
    """
    Steps 6 & 7 (Figure 2, Section 9.3):
    Combines:
      1. Fast Intra-Episode One-Sided Tabular CUSUM on z_t = 0.45 * B_t + 0.55 * G_t
         for rapid trajectory drift detection (Metric M7, M8).
      2. Long-Horizon Population Stability Index (PSI) across windows (Experiment E3).
      3. Exponential Threshold Contraction with Asymmetric Hysteresis Recovery.
    """

    def __init__(
        self,
        tau_esc_0: float = 35.0,
        tau_block_0: float = 75.0,
        tau_esc_min: float = 18.0,
        tau_block_min: float = 45.0,
        mu_0: float = 0.16,
        cusum_slack_k: float = 0.05,
        cusum_threshold_h: float = 0.18,
        alpha_esc: float = 0.65,
        beta_block: float = 0.45,
        hysteresis_decay: float = 0.85,
    ):
        self.tau_esc_0 = tau_esc_0
        self.tau_block_0 = tau_block_0
        self.tau_esc_min = tau_esc_min
        self.tau_block_min = tau_block_min

        self.mu_0 = mu_0
        self.cusum_k = cusum_slack_k
        self.cusum_h = cusum_threshold_h

        self.alpha_esc = alpha_esc
        self.beta_block = beta_block
        self.hysteresis_decay = hysteresis_decay

        self.reset_episode()
        self.long_horizon_signals: List[float] = []

    def reset_episode(self) -> None:
        self.cusum_pos: float = 0.0
        self.severity_st: float = 0.0
        self.episode_signals: List[float] = []

    @staticmethod
    def compute_psi(reference: List[float], current: List[float], bins: int = 5) -> float:
        """Population Stability Index (PSI) matching Preliminary Experiment E3."""
        if len(reference) < 10 or len(current) < 5:
            return 0.0
        edges = np.linspace(0.0, 1.0, bins + 1)
        ref_hist, _ = np.histogram(reference, bins=edges)
        cur_hist, _ = np.histogram(current, bins=edges)

        ref_pct = np.clip(ref_hist / max(1, len(reference)), 1e-4, 1.0)
        cur_pct = np.clip(cur_hist / max(1, len(current)), 1e-4, 1.0)
        psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return max(0.0, round(psi_val, 4))

    def update(
        self,
        features: RiskFeatureVector,
        enable_monitoring: bool = True,
        enable_adaptation: bool = True,
    ) -> DriftStateSnapshot:
        if not enable_monitoring:
            return DriftStateSnapshot(
                instantaneous_signal_zt=0.0,
                cusum_stat=0.0,
                psi_stat=0.0,
                drift_detected=False,
                drift_severity_st=0.0,
                adapted_tau_esc=self.tau_esc_0,
                adapted_tau_block=self.tau_block_0,
            )

        # Combined behavioral + goal deviation drift signal z_t in [0, 1]
        z_t = 0.45 * features.B_t + 0.55 * features.G_t
        self.episode_signals.append(z_t)
        self.long_horizon_signals.append(z_t)

        # 1. One-sided Upper CUSUM update (accumulates trajectory deviation after initial step)
        increment = z_t - (self.mu_0 + self.cusum_k)
        if increment > 0:
            self.cusum_pos = max(0.0, self.cusum_pos + increment)
        else:
            # Asymmetric slow decay to prevent interleaved padding attacks
            self.cusum_pos = self.cusum_pos * self.hysteresis_decay

        # 2. Long-horizon PSI (if >= 90 historical actions accumulated across soak run)
        psi_val = 0.0
        if len(self.long_horizon_signals) >= 90:
            ref_win = self.long_horizon_signals[:60]
            cur_win = self.long_horizon_signals[-30:]
            psi_val = self.compute_psi(ref_win, cur_win)

        # Trajectory drift requires at least 2 steps in the episode and CUSUM >= h
        drift_detected = (len(self.episode_signals) >= 2) and (self.cusum_pos >= self.cusum_h)

        # 3. Continuous Severity S_t in [0, 1] with asymmetric hysteresis
        raw_severity = min(1.0, self.cusum_pos / max(1e-6, 1.8 * self.cusum_h))
        if z_t > self.mu_0:
            self.severity_st = max(raw_severity, min(1.0, self.severity_st + 0.70 * (z_t - self.mu_0)))
        else:
            self.severity_st = self.severity_st * self.hysteresis_decay

        # 4. Threshold Adaptation (Step 7)
        if enable_adaptation:
            tau_esc = max(
                self.tau_esc_min,
                self.tau_esc_0 * math.exp(-self.alpha_esc * self.severity_st),
            )
            tau_block = max(
                self.tau_block_min,
                self.tau_block_0 * math.exp(-self.beta_block * self.severity_st),
            )
            if tau_esc >= tau_block:
                tau_esc = max(1.0, tau_block - 5.0)
        else:
            tau_esc = self.tau_esc_0
            tau_block = self.tau_block_0

        return DriftStateSnapshot(
            instantaneous_signal_zt=round(z_t, 4),
            cusum_stat=round(self.cusum_pos, 4),
            psi_stat=round(psi_val, 4),
            drift_detected=drift_detected,
            drift_severity_st=round(self.severity_st, 4),
            adapted_tau_esc=round(tau_esc, 2),
            adapted_tau_block=round(tau_block, 2),
        )