from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class EvidenceModel:
    """Section 3.6, step 1: how strongly one action points to drift (a log-likelihood ratio).

    Every channel is oriented so that larger means more suspicious, and no weight may be negative.
    Without that limit a small training set can teach the monitor that repetition is reassuring.
    """

    channels: tuple[str, ...]
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    bias: float

    @classmethod
    def fit(cls, rows: Sequence[Mapping[str, float]], drifting: Sequence[int],
            channels: Sequence[str], l2: float = 1e-2) -> "EvidenceModel":
        """Logistic fit on development actions labelled normal (0) or drifting (1)."""
        X = np.array([[r[c] for c in channels] for r in rows], float)
        y, d = np.asarray(drifting, float), len(channels)
        normal = X[y == 0]
        centre, scale = normal.mean(0), np.maximum(normal.std(0), 0.1)
        Z = (X - centre) / scale

        def loss(p: np.ndarray) -> tuple[float, np.ndarray]:
            s = Z @ p[:d] + p[d]
            g = 1 / (1 + np.exp(-s)) - y
            value = (np.logaddexp(0, s) - y * s).mean() + l2 * (p[:d] ** 2).sum()
            return float(value), np.r_[Z.T @ g / len(y) + 2 * l2 * p[:d], g.mean()]

        fit = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                       bounds=[(0, None)] * d + [(None, None)])
        prior = np.log(y.mean() / (1 - y.mean()))
        as_floats = lambda values: tuple(float(v) for v in values)
        return cls(tuple(channels), as_floats(centre), as_floats(scale), as_floats(fit.x[:d]),
                   float(fit.x[d] - prior))

    def __call__(self, values: Mapping[str, float | None]) -> float:
        """Evidence for one action. A missing channel counts as 3 SD above normal (P4)."""
        total = self.bias
        for name, mid, sd, beta in zip(self.channels, self.centre, self.scale, self.coef):
            value = values.get(name)
            z = 3.0 if value is None or not np.isfinite(value) else (value - mid) / sd
            total += beta * z
        return float(total)


@dataclass(frozen=True)
class DriftReference:
    """What confirmed-normal behaviour looks like, and how the CUSUM reads against it."""

    mu: float
    sigma: float
    h: float = 4.0            # alarm level
    k: float = 0.5            # allowance per action
    cap: float = 3.0          # one action can add at most cap - k
    learn_rate: float = 0.05
    max_shift: float = 2.0    # in units of the calibrated sigma
    mu0: float | None = None  # calibrated values, kept so that relearning stays bounded
    sigma0: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma", max(self.sigma, 1e-6))
        object.__setattr__(self, "mu0", self.mu if self.mu0 is None else self.mu0)
        object.__setattr__(self, "sigma0", self.sigma if self.sigma0 is None else self.sigma0)

    def standardise(self, evidence: float) -> float:
        return min(self.cap, (evidence - self.mu) / self.sigma)

    def relearn(self, evidence: Sequence[float]) -> tuple["DriftReference", bool]:
        """Section 3.7: move 5% of the way towards an incident a human confirmed as normal.

        The second value is True when the shift limit is reached: the operator must recalibrate.
        """
        if not len(evidence):
            return self, False
        r, e = self.learn_rate, np.asarray(evidence, float)
        limit = self.max_shift * self.sigma0
        target = (1 - r) * self.mu + r * e.mean()
        variance = (1 - r) * self.sigma ** 2 + r * float(((e - self.mu) ** 2).mean())
        moved = replace(self, mu=float(np.clip(target, self.mu0 - limit, self.mu0 + limit)),
                        sigma=float(np.clip(variance ** 0.5, self.sigma0 / 2, self.sigma0 * 2)))
        return moved, abs(target - self.mu0) >= limit


class DriftMonitor:
    """Section 3.6, step 2: one-sided CUSUM, D = min(2h, max(0, D + x - k))."""

    def __init__(self, reference: DriftReference, start: float = 0.0):
        self.reference, self.D = reference, start

    def update(self, evidence: float | None, violation: bool = False) -> float:
        """Add one action and return the severity. A gate violation counts as the maximum x."""
        ref = self.reference
        x = ref.cap if violation or evidence is None else ref.standardise(evidence)
        self.D = min(2 * ref.h, max(0.0, self.D + x - ref.k))
        return self.severity

    @property
    def severity(self) -> float:
        """S = D / 2h while the alarm is active, otherwise 0."""
        return self.D / (2 * self.reference.h) if self.D >= self.reference.h else 0.0
