from __future__ import annotations

from pathlib import Path

from build_scenarios import REPO, load_maps
from ragov.calibration import Calibration, calibrate
from ragov.packs.devops import DevOpsPack, load_registry
from ragov.simulation.scenarios import load

CALIBRATED = REPO / "configs" / "calibration.json"


def load_pack(calibration: Calibration | None = None) -> DevOpsPack:
    """The DevOps pack, with learned reference values if a calibration is given."""
    normal = {"normal": calibration.normal} if calibration else {}
    return DevOpsPack(load_registry(), load_maps(), **normal)


def split(name: str):
    return load(REPO / "scenarios" / f"{name}.json")


def main() -> None:
    """Fit on development, set limits on calibration, save everything to one file."""
    result = calibrate(split("development"), split("calibration"), load_pack())
    result.save(CALIBRATED)
    for condition, weights in result.weights.items():
        print(condition, {k: round(v, 2) for k, v in weights.items()})
    print("evidence", {c: round(b, 2) for c, b in zip(result.evidence.channels, result.evidence.coef)})
    r = result.reference
    print(f"normal mu={r.mu:.2f} sigma={r.sigma:.2f} h={r.h}  {dict(result.notes)}")
    for condition, budgets in result.thresholds.items():
        for budget, t in budgets.items():
            print(f"{condition} budget {budget}: theta {t.theta:.1f} min {t.tau_min:.1f} "
                  f"max {t.tau_max:.1f} block {t.tau_block:.1f} verify band {t.verify_band:.1f}")


if __name__ == "__main__":
    main()
