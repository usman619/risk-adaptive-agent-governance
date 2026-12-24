from __future__ import annotations

from .audit_log import AuditLog
from .baselines.lattice import LatticeBaseline
from .calibration import Calibration
from .controller import ThresholdController
from .governor import Governor
from .packs.devops import DevOpsPack
from .risk import RiskModel
from .verifier import Verifier

CONDITIONS = ("A0", "A1", "A2", "A3", "A4")


def build_governor(condition: str, calibration: Calibration, pack: DevOpsPack, *,
                   budget: float | str = 0.02, verifier: Verifier | None = None, seed: int = 0,
                   lam: float = 0.0, relearn: bool = True, log: AuditLog | None = None,
                   lattice_profile: str = "shipped") -> Governor:
    """Section 4.2: each condition adds exactly one thing to the one before it.

    A0 gate + LATTICE | A1 gate + I, C | A2 all five features | A3 + fast loop | A4 + slow loop
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    own = "A1" if condition == "A0" else condition  # A0 never reaches the score
    name = budget if isinstance(budget, str) else f"{budget:.2f}"
    t = calibration.thresholds[own][name]
    alpha = calibration.notes["a0_budget"] if isinstance(budget, str) else budget
    controller = ThresholdController(
        t.theta, t.tau_min, t.tau_max, t.tau_block, alpha=alpha, lam=lam, seed=seed,
        adapt_fast=condition in ("A3", "A4"), adapt_slow=condition == "A4")
    policy = (LatticeBaseline(pack.registry, profile=lattice_profile).decide
              if condition == "A0" else None)
    governor = Governor(pack.registry, pack, RiskModel(calibration.weights[own]),
                        calibration.evidence, calibration.reference, controller, verifier=verifier,
                        verify_band=t.verify_band, fixed_policy=policy,
                        drift_scope=calibration.drift_scope, log=log)
    governor.relearn_normal = relearn
    return governor
