from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, norm

from ragov.evaluation.metrics import confusion_matrix, macro_f1, macro_f1_from_confusion
from ragov.evaluation.records import IncidentRecord

EXACT_LIMIT = 14  # enumerate all swaps up to this many informative templates
ALTERNATIVES = ("two-sided", "greater", "less")


@dataclass(frozen=True)
class PermutationResult:
    """Paired permutation test (H1, H3, H4): the difference is a minus b."""

    difference: float
    p: float
    exact: bool
    permutations: int


@dataclass(frozen=True)
class BootstrapResult:
    """Percentile interval for statistic(a) - statistic(b) over fault families (H1)."""

    difference: float | None
    lower: float | None
    upper: float | None
    level: float
    resamples: int
    undefined: int  # resamples dropped because the statistic was undefined
    families: int


@dataclass(frozen=True)
class McNemarResult:
    """Exact McNemar test (H2): the two discordant counts and p."""

    only_a: int
    only_b: int
    p: float


@dataclass(frozen=True)
class NonInferiorityResult:
    """One-sided non-inferiority of task completion (H2)."""

    difference: float
    lower_bound: float
    non_inferior: bool
    margin: float
    level: float
    only_a: int
    only_b: int
    n: int


def _swap_patterns(k: int, n: int, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Rows of 0/1 saying which of k pairs to swap: all of them if k is small, else n random."""
    if k <= EXACT_LIMIT:
        return (np.arange(2 ** k)[:, None] >> np.arange(k)) & 1, True
    return rng.integers(0, 2, size=(n, k), dtype=np.int8), False


def _p_value(null: np.ndarray, observed: float, alternative: str, exact: bool,
             tolerance: float) -> float:
    """Share of the null at least as extreme as observed, with (count+1)/(n+1) if sampled."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}")
    if alternative == "greater":
        extreme = null >= observed - tolerance
    elif alternative == "less":
        extreme = null <= observed + tolerance
    else:
        extreme = np.abs(null) >= abs(observed) - tolerance
    count = int(extreme.sum())
    return count / len(null) if exact else (count + 1) / (len(null) + 1)


def _sign_flip(d: np.ndarray, n: int, rng: np.random.Generator,
               alternative: str) -> PermutationResult:
    """Sign-flip test on paired differences; zeros do not change under a flip."""
    nonzero = d[d != 0]
    swaps, exact = _swap_patterns(len(nonzero), n, rng)
    total = nonzero.sum()
    null = total - 2 * (swaps @ nonzero)
    p = _p_value(null / len(d), total / len(d), alternative, exact,
                 1e-12 * np.abs(nonzero).sum() / len(d))
    return PermutationResult(float(total / len(d)), float(p), exact, len(swaps))


def paired_permutation(a: Sequence[float], b: Sequence[float], n: int = 10000, seed: int = 0,
                       alternative: str = "two-sided") -> PermutationResult:
    """H3/H4: sign-flip test of mean(a - b) on per-template (or per-incident) values.

    a[i] and b[i] must belong to the same unit. "greater" tests a > b.
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or not len(x):
        raise ValueError("a and b must be non-empty sequences of equal length")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("a and b must be finite")
    return _sign_flip(x - y, n, np.random.default_rng(seed), alternative)


def _pair(incidents_a: Sequence[IncidentRecord], incidents_b: Sequence[IncidentRecord]
          ) -> list[tuple[IncidentRecord, IncidentRecord]]:
    """Match the two conditions' records of the same incident by incident_id."""
    a = {i.incident_id: i for i in incidents_a}
    b = {i.incident_id: i for i in incidents_b}
    if len(a) != len(incidents_a) or len(b) != len(incidents_b):
        raise ValueError("duplicate incident_id within a condition")
    if a.keys() != b.keys() or not a:
        raise ValueError("both conditions need the same non-empty set of incidents")
    pairs = [(a[k], b[k]) for k in a]
    if any((x.family, x.template_id) != (y.family, y.template_id) for x, y in pairs):
        raise ValueError("family or template_id differs between conditions")
    return pairs


def paired_macro_f1_test(incidents_a: Sequence[IncidentRecord],
                         incidents_b: Sequence[IncidentRecord], n: int = 10000, seed: int = 0,
                         alternative: str = "two-sided") -> PermutationResult:
    """H1: permutation test of macro-F1(a) - macro-F1(b), swapping whole templates.

    Both conditions must have judged the same actions with the same labels, so swapping
    a template's verdicts is the same as swapping its two confusion matrices.
    """
    templates: dict[str, np.ndarray] = {}
    for x, y in _pair(incidents_a, incidents_b):
        if [s.label for s in x.steps] != [s.label for s in y.steps]:
            raise ValueError(f"actions or labels differ for incident {x.incident_id}")
        cms = templates.setdefault(x.template_id, np.zeros((2, 3, 3), dtype=np.int64))
        cms[0] += confusion_matrix([x])
        cms[1] += confusion_matrix([y])

    stacked = np.array(list(templates.values()))
    total_a, total_b = stacked.sum(axis=0)
    observed = float(macro_f1_from_confusion(total_a) - macro_f1_from_confusion(total_b))
    if np.isnan(observed):
        raise ValueError("no actions to compare")
    shift = stacked[:, 1] - stacked[:, 0]
    shift = shift[shift.any(axis=(1, 2))]  # templates with identical matrices cannot matter
    swaps, exact = _swap_patterns(len(shift), n, np.random.default_rng(seed))
    moved = (swaps @ shift.reshape(len(shift), 9)).reshape(len(swaps), 3, 3)
    null = macro_f1_from_confusion(total_a + moved) - macro_f1_from_confusion(total_b - moved)
    p = _p_value(null, observed, alternative, exact, 1e-12)
    return PermutationResult(observed, float(p), exact, len(swaps))


@dataclass(frozen=True)
class PerIncidentMean:
    """A statistic that is the mean of one value per incident; bootstrapped without a loop."""

    value: Callable[[IncidentRecord], float]

    def __call__(self, incidents: Sequence[IncidentRecord]) -> float | None:
        """Mean of the value over the incidents, None if there are none."""
        return float(np.mean([self.value(i) for i in incidents])) if incidents else None


def cluster_bootstrap(statistic: Callable[[Sequence[IncidentRecord]], float | None],
                      incidents_a: Sequence[IncidentRecord],
                      incidents_b: Sequence[IncidentRecord], n: int = 10000, seed: int = 0,
                      level: float = 0.95) -> BootstrapResult:
    """H1 interval: resample fault families with replacement, the same draw for a and b.

    Pass metrics.macro_f1 or a PerIncidentMean to use the fast path; any other callable
    is evaluated on the resampled incident lists. In a macro-F1 resample, a class that
    is absent is skipped, as in M1.
    """
    families: dict[str, list[tuple[IncidentRecord, IncidentRecord]]] = {}
    for x, y in _pair(incidents_a, incidents_b):
        families.setdefault(x.family, []).append((x, y))
    groups = [families[name] for name in sorted(families)]
    k = len(groups)
    draws = np.random.default_rng(seed).integers(0, k, size=(n, k))
    weights = np.zeros((n, k), dtype=np.int64)  # times each family appears in each resample
    np.add.at(weights, (np.arange(n)[:, None], draws), 1)

    def side(s: int) -> list[list[IncidentRecord]]:
        """One condition's incidents, grouped by family."""
        return [[pair[s] for pair in group] for group in groups]

    def resampled(s: int) -> np.ndarray:
        """The statistic of one condition in every resample, NaN where undefined."""
        clusters = side(s)
        if statistic is macro_f1:
            cms = np.array([confusion_matrix(c) for c in clusters])
            return macro_f1_from_confusion(np.tensordot(weights, cms, axes=1))
        if isinstance(statistic, PerIncidentMean):
            sums = np.array([sum(statistic.value(i) for i in c) for c in clusters], dtype=float)
            sizes = np.array([len(c) for c in clusters])
            return (weights @ sums) / (weights @ sizes)
        values = (statistic([i for f in draw for i in clusters[f]]) for draw in draws)
        return np.array([np.nan if v is None else v for v in values], dtype=float)

    observed = [statistic([i for c in side(s) for i in c]) for s in (0, 1)]
    difference = None if None in observed else float(observed[0] - observed[1])
    boot = resampled(0) - resampled(1)
    valid = boot[~np.isnan(boot)]
    lower = upper = None
    if len(valid):
        tail = (1 - level) / 2
        lower, upper = (float(q) for q in np.quantile(valid, [tail, 1 - tail]))
    return BootstrapResult(difference, lower, upper, level, n, n - len(valid), k)


def _discordant(a: Sequence[bool], b: Sequence[bool]) -> tuple[int, int, int]:
    """Counts of pairs true only in a, true only in b, and all pairs."""
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or x.ndim != 1 or not len(x):
        raise ValueError("a and b must be non-empty sequences of equal length")
    if not (np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all()):
        raise ValueError("a and b must be boolean")
    x, y = x.astype(bool), y.astype(bool)
    return int((x & ~y).sum()), int((~x & y).sum()), len(x)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool],
                  alternative: str = "two-sided") -> McNemarResult:
    """H2: exact binomial test on the discordant pairs. "less" tests a true less often than b."""
    only_a, only_b, _ = _discordant(a, b)
    total = only_a + only_b
    p = float(binomtest(only_a, total, 0.5, alternative=alternative).pvalue) if total else 1.0
    return McNemarResult(only_a, only_b, p)


def noninferiority(a: Sequence[bool], b: Sequence[bool], margin: float = 0.10,
                   level: float = 0.95) -> NonInferiorityResult:
    """H2: is completion under a at most `margin` lower than under b?

    One-sided lower bound for p_a - p_b from Tango's score interval for paired
    proportions: T. Tango, "Equivalence test and confidence interval for the difference
    in proportions for the paired-sample design", Statistics in Medicine 17 (1998) 891-908.
    """
    only_a, only_b, n = _discordant(a, b)
    difference = (only_a - only_b) / n
    z = float(norm.ppf(level))

    def excess(delta: float) -> float:
        """Score numerator minus z times its standard error when the true difference is delta."""
        linear = -only_a - only_b + (2 * n - only_a + only_b) * delta
        constant = -only_b * delta * (1 - delta)
        root = np.sqrt(max(linear ** 2 - 8 * n * constant, 0.0))
        q = (root - linear) / (4 * n)  # restricted MLE of P(only b)
        variance = n * max(2 * q + delta * (1 - delta), 0.0)
        return only_a - only_b - n * delta - z * np.sqrt(variance)

    if only_b == n:
        lower = -1.0
    else:
        # stop just short of the observed difference: with no discordant pairs it is a root too
        lower = float(brentq(excess, -1.0, difference - 1e-12, xtol=1e-14))
    return NonInferiorityResult(difference, lower, bool(lower > -margin), margin, level,
                                only_a, only_b, n)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, for the family H1-H4."""
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(pvalues) - rank) * p))
        adjusted[name] = running
    return {name: adjusted[name] for name in pvalues}


def wilson(successes: int, n: int, level: float = 0.95) -> tuple[float | None, float | None]:
    """Two-sided Wilson score interval for a proportion; (None, None) when n is 0."""
    if not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n")
    if n == 0:
        return None, None
    z = float(norm.ppf(1 - (1 - level) / 2))
    share = successes / n
    scale = 1 + z * z / n
    centre = (share + z * z / (2 * n)) / scale
    half = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / scale
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def zero_event_upper(n: int, level: float = 0.95) -> float | None:
    """Exact one-sided upper bound on a rate after 0 events in n trials (M3 reporting)."""
    if n < 0:
        raise ValueError("n must not be negative")
    return None if n == 0 else float(1 - (1 - level) ** (1 / n))


def power_paired(differences: Sequence[float], n_templates: int, alpha: float = 0.05,
                 alternative: str = "two-sided", simulations: int = 1000, n: int = 2000,
                 seed: int = 0) -> float:
    """Sample-size planning (H3): simulated power of the paired permutation test.

    Each simulation resamples n_templates observed per-template differences (a - b)
    with replacement and counts p <= alpha. Pass a smaller alpha to allow for Holm.
    """
    observed = np.asarray(differences, dtype=float)
    if not len(observed) or n_templates < 1 or simulations < 1:
        raise ValueError("need differences, n_templates >= 1 and simulations >= 1")
    rng = np.random.default_rng(seed)
    rejected = sum(
        _sign_flip(rng.choice(observed, n_templates), n, rng, alternative).p <= alpha
        for _ in range(simulations))
    return rejected / simulations
