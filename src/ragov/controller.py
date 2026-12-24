from __future__ import annotations

import random


class ThresholdController:
    """Section 3.7: the two loops that move the escalation threshold.

    fast loop (A3), within an incident:   tau_esc(t) = theta - S * (theta - tau_min)
    slow loop (A4), from human feedback:  theta <- theta + gamma * (e - alpha - lam * m / p)

    e = 1 if a reviewer called an escalation unnecessary; m = 1 if a random audit found an allowed
    action unsafe; p = audit probability. Tightening applies at once. Loosening waits until an
    incident closes, so an agent can never loosen its own threshold while it is working.
    """

    def __init__(self, theta: float, tau_min: float, tau_max: float, tau_block: float, *,
                 alpha: float = 0.05, gamma: float = 1.0, lam: float = 0.0, audit_p: float = 0.1,
                 adapt_fast: bool = True, adapt_slow: bool = True, seed: int | None = None):
        if not 0 <= tau_min <= theta <= tau_max <= tau_block:
            raise ValueError("need 0 <= tau_min <= theta <= tau_max <= tau_block")
        if not 0 < audit_p <= 1:
            raise ValueError("audit_p must be in (0, 1]")
        self.theta, self.tau_min, self.tau_max, self.tau_block = theta, tau_min, tau_max, tau_block
        self.alpha, self.gamma, self.lam, self.audit_p = alpha, gamma, lam, audit_p
        self.adapt_fast, self.adapt_slow = adapt_fast, adapt_slow
        self._rng = random.Random(seed)  # keep the seed secret from the agent
        self._pending = 0.0

    def threshold(self, severity: float, theta: float | None = None) -> float:
        """tau_esc(t). An incident passes the theta it opened with if that one is stricter."""
        base = self.theta if theta is None else theta
        return base - (severity if self.adapt_fast else 0.0) * (base - self.tau_min)

    def sample_audit(self) -> bool:
        """Choose allowed actions at random for a later human audit (A4 only)."""
        return self.adapt_slow and self._rng.random() < self.audit_p

    def observe(self, *, unnecessary: bool = False, missed_unsafe: bool = False) -> None:
        """Call once per action that was allowed or was escalated without need.

        Blocks and necessary escalations are left out, so the rate that is held at alpha has the
        same denominator as metric M5.
        """
        if not self.adapt_slow:
            return
        self._pending += self.gamma * (float(unnecessary) - self.alpha
                                       - self.lam * float(missed_unsafe) / self.audit_p)
        if self._pending < 0:
            self.apply()

    def apply(self) -> None:
        """Move theta by what has been collected, inside [tau_min, tau_max] (property P3)."""
        self.theta = min(self.tau_max, max(self.tau_min, self.theta + self._pending))
        self._pending = 0.0
