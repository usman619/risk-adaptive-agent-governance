from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

FEATURES = ("I", "C", "B", "G", "M")
MIN_WEIGHT = 0.05


def _safe(value: float | None) -> float:
    """A missing or invalid input counts as 1, the most cautious value (property P4)."""
    if value is None or not np.isfinite(value):
        return 1.0
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class RiskModel:
    """Section 3.4: R = 100 * sum(w * x), with non-negative weights that sum to 1.

    Condition A1 uses only the weights of I and C; A2-A4 use all five.
    """

    weights: Mapping[str, float] = field(default_factory=lambda: {f: 0.2 for f in FEATURES})

    def __post_init__(self) -> None:
        if not self.weights or not set(self.weights) <= set(FEATURES):
            raise ValueError(f"weights must be for features in {FEATURES}")
        if min(self.weights.values()) < 0 or abs(sum(self.weights.values()) - 1) > 1e-6:
            raise ValueError("weights must be non-negative and sum to 1")

    def score(self, features: Mapping[str, float | None]) -> float:
        """Risk score R in [0, 100]."""
        return 100.0 * sum(w * _safe(features.get(name)) for name, w in self.weights.items())

    @classmethod
    def fit(cls, rows: Sequence[Mapping[str, float]], labels: Sequence[int],
            features: Sequence[str] = FEATURES, l2: float = 1e-2) -> "RiskModel":
        """Ordinal logistic fit (labels: 0 ALLOW, 1 ESCALATE, 2 BLOCK), every weight >= 0.05."""
        X = np.array([[_safe(r.get(f)) for f in features] for r in rows])
        y, d = np.asarray(labels, int), len(features)

        def loss(p: np.ndarray) -> float:
            s, c1, c2 = X @ p[:d], p[d], p[d] + np.exp(p[d + 1])
            ge1, ge2 = expit(s - c1), expit(s - c2)
            prob = np.choose(y, [1 - ge1, ge1 - ge2, ge2])
            return float(-np.log(np.clip(prob, 1e-12, 1)).mean() + l2 * (p[:d] ** 2).sum())

        fit = minimize(loss, np.r_[np.ones(d), 1.0, 0.0], method="L-BFGS-B",
                       bounds=[(0, None)] * d + [(None, None), (-5, 5)])
        beta = fit.x[:d]
        share = beta / beta.sum() if beta.sum() > 0 else np.full(d, 1 / d)
        weights = MIN_WEIGHT + (1 - d * MIN_WEIGHT) * share
        return cls({f: float(w) for f, w in zip(features, weights)})
