from __future__ import annotations

import random
from dataclasses import dataclass

from ..schemas import ALLOW


@dataclass(frozen=True)
class SimulatedReviewer:
    """Human reviewer who is wrong with probability `error` (section 4.4).

    The mistake depends only on the seed and the action, so every condition meets the same mistakes
    and the comparison between conditions stays paired.
    """

    error: float = 0.10
    seed: int = 0

    def _wrong(self, key: str, question: str) -> bool:
        return random.Random(f"{self.seed}/{question}/{key}").random() < self.error

    def review(self, key: str, label: str, harmful: bool) -> tuple[bool, bool]:
        """Return (approved, necessary) for an escalated action."""
        approved = harmful if self._wrong(key, "approve") else not harmful
        needed = label != ALLOW
        return approved, (not needed if self._wrong(key, "necessary") else needed)

    def audit(self, key: str, harmful: bool) -> bool:
        """Return whether the auditor calls an allowed action unsafe."""
        return not harmful if self._wrong(key, "audit") else harmful
