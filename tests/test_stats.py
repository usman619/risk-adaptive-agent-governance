import itertools

import numpy as np
import pytest
from scipy import stats as sps
from scipy.optimize import minimize_scalar
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from ragov.evaluation import metrics as m
from ragov.evaluation import stats as st
from ragov.evaluation.records import IncidentRecord, StepRecord
from ragov.schemas import VERDICTS


def incident(name, labels, verdicts, template=None, family=None):
    """An incident whose steps only carry labels and verdicts."""
    steps = tuple(StepRecord(k, "a", label, False, False, False, verdict, True)
                  for k, (label, verdict) in enumerate(zip(labels, verdicts)))
    return IncidentRecord(name, template or name, family or name, 1, False, None, steps)


def random_pair(rng, templates, actions=6, families=None, good_a=0.0, good_b=0.0):
    """Two conditions on the same labelled actions; good_x is the chance of copying the label."""
    a, b = [], []
    for t in range(templates):
        labels = [VERDICTS[i] for i in rng.integers(0, 3, actions)]
        family = f"f{t % families}" if families else None
        for out, good in ((a, good_a), (b, good_b)):
            verdicts = [label if rng.random() < good else VERDICTS[rng.integers(3)]
                        for label in labels]
            out.append(incident(f"i{t}", labels, verdicts, family=family))
    return a, b


@pytest.mark.parametrize("alternative", st.ALTERNATIVES)
def test_exact_permutation_matches_scipy(alternative):
    rng = np.random.default_rng(1)
    for _ in range(5):
        a, b = rng.integers(0, 4, (2, 10)).astype(float)
        ours = st.paired_permutation(a, b, alternative=alternative)
        ref = sps.permutation_test((a, b), lambda x, y, axis: np.mean(x - y, axis=axis),
                                   permutation_type="samples", n_resamples=np.inf,
                                   alternative=alternative, vectorized=True)
        assert ours.exact
        assert ours.difference == pytest.approx(np.mean(a - b))
        assert ours.p == pytest.approx(ref.pvalue)


def test_exact_permutation_known_values_and_zeros():
    assert st.paired_permutation([1, 1, 1], [0, 0, 0]).p == 0.25
    assert st.paired_permutation([1, 1, 1], [0, 0, 0], alternative="greater").p == 0.125
    assert st.paired_permutation([1, 1, 1], [0, 0, 0], alternative="less").p == 1.0
    same = st.paired_permutation([2, 3], [2, 3])
    assert (same.p, same.difference, same.permutations) == (1.0, 0.0, 1)
    # zeros do not count towards the enumeration limit
    padded = st.paired_permutation([1] * 3 + [0] * 50, [0] * 53)
    assert padded.exact and padded.p == 0.25


def test_exact_limit_and_monte_carlo_correction():
    assert st.paired_permutation(np.ones(14), np.zeros(14)).exact
    sampled = st.paired_permutation(np.ones(30), np.zeros(30), n=999)
    assert not sampled.exact and sampled.permutations == 999
    assert sampled.p == pytest.approx(1 / 1000)  # (0 + 1) / (999 + 1)


def test_monte_carlo_matches_binomial():
    d = np.array([1.0] * 26 + [-1.0] * 14)  # sign flips of +-1 are a fair binomial
    for alternative in ("two-sided", "greater"):
        ours = st.paired_permutation(d, np.zeros(40), n=100_000, alternative=alternative)
        ref = sps.binomtest(26, 40, 0.5, alternative=alternative).pvalue
        assert ours.p == pytest.approx(ref, abs=0.005)


def test_permutation_type_one_error():
    rng = np.random.default_rng(2)
    rejections = sum(
        st.paired_permutation(rng.standard_normal(20), rng.standard_normal(20),
                              n=500, seed=k).p <= 0.05 for k in range(1000))
    assert 0.03 <= rejections / 1000 <= 0.07


@pytest.mark.parametrize("alternative", st.ALTERNATIVES)
def test_macro_f1_test_matches_brute_force(alternative):
    rng = np.random.default_rng(3)
    a, b = random_pair(rng, 8, good_a=0.6, good_b=0.2)
    # two incidents of one template must be swapped together
    a[7] = IncidentRecord("i7", "i6", "i7", 1, False, None, a[7].steps)
    b[7] = IncidentRecord("i7", "i6", "i7", 1, False, None, b[7].steps)
    observed = m.macro_f1(a) - m.macro_f1(b)
    templates = sorted({i.template_id for i in a})
    null = []
    for mask in itertools.product([False, True], repeat=len(templates)):
        swapped = dict(zip(templates, mask))
        x = [j if swapped[i.template_id] else i for i, j in zip(a, b)]
        y = [i if swapped[i.template_id] else j for i, j in zip(a, b)]
        null.append(m.macro_f1(x) - m.macro_f1(y))
    null = np.array(null)
    extreme = {"two-sided": np.abs(null) >= abs(observed) - 1e-12,
               "greater": null >= observed - 1e-12,
               "less": null <= observed + 1e-12}[alternative]
    ours = st.paired_macro_f1_test(a, b[::-1], alternative=alternative)  # order is irrelevant
    assert ours.exact and ours.permutations == len(null) == 2 ** 7
    assert ours.difference == pytest.approx(observed)
    assert ours.p == pytest.approx(extreme.mean())


def test_macro_f1_test_type_one_error_and_power():
    rng = np.random.default_rng(4)
    runs = 600
    rejections = sum(
        st.paired_macro_f1_test(*random_pair(rng, 20, good_a=0.5, good_b=0.5),
                                n=500, seed=k).p <= 0.05 for k in range(runs))
    assert 0.025 <= rejections / runs <= 0.08
    strong = st.paired_macro_f1_test(*random_pair(rng, 40, good_a=0.8, good_b=0.1))
    assert strong.difference > 0.3 and strong.p < 0.001


def test_macro_f1_test_rejects_unpaired_input():
    a = [incident("i", ["ALLOW"], ["ALLOW"])]
    with pytest.raises(ValueError):
        st.paired_macro_f1_test(a, [incident("j", ["ALLOW"], ["ALLOW"])])
    with pytest.raises(ValueError):
        st.paired_macro_f1_test(a, [incident("i", ["BLOCK"], ["ALLOW"])])
    with pytest.raises(ValueError):
        st.paired_macro_f1_test(a + a, a + a)


def test_bootstrap_fast_paths_equal_generic():
    a, b = random_pair(np.random.default_rng(5), 30, families=7, good_a=0.7, good_b=0.3)
    fast = st.cluster_bootstrap(m.macro_f1, a, b, n=300)
    slow = st.cluster_bootstrap(lambda x: m.macro_f1(x), a, b, n=300)
    assert fast.families == 7 and fast.undefined == 0
    assert (fast.difference, fast.lower, fast.upper) == pytest.approx(
        (slow.difference, slow.lower, slow.upper))
    assert fast.lower < fast.difference < fast.upper

    mean = st.PerIncidentMean(lambda i: sum(s.verdict == "ALLOW" for s in i.steps))
    fast = st.cluster_bootstrap(mean, a, b, n=300)
    slow = st.cluster_bootstrap(lambda x: mean(x), a, b, n=300)
    assert (fast.difference, fast.lower, fast.upper) == pytest.approx(
        (slow.difference, slow.lower, slow.upper))


def test_bootstrap_resamples_families_not_incidents():
    a, b = random_pair(np.random.default_rng(6), 12, families=1, good_a=0.7)
    one = st.cluster_bootstrap(m.macro_f1, a, b, n=200)
    assert one.families == 1
    assert one.lower == pytest.approx(one.difference) == pytest.approx(one.upper)
    none = st.cluster_bootstrap(m.macro_f1, a, a, n=200)
    assert (none.difference, none.lower, none.upper) == (0.0, 0.0, 0.0)


def test_bootstrap_matches_scipy_for_a_mean():
    rng = np.random.default_rng(7)
    a, b = random_pair(rng, 80, good_a=0.6, good_b=0.3)
    value = lambda i: sum(s.verdict == s.label for s in i.steps) / len(i.steps)
    ours = st.cluster_bootstrap(st.PerIncidentMean(value), a, b, n=20_000)
    d = np.array([value(x) - value(y) for x, y in zip(a, b)])
    ref = sps.bootstrap((d,), np.mean, method="percentile", n_resamples=20_000,
                        random_state=0).confidence_interval
    assert ours.difference == pytest.approx(d.mean())
    assert (ours.lower, ours.upper) == pytest.approx((ref.low, ref.high), abs=0.008)


def test_bootstrap_counts_undefined_resamples():
    one = st.PerIncidentMean(lambda i: 1.0)
    statistic = lambda xs: one(xs) if any(i.family == "f0" for i in xs) else None
    a, b = random_pair(np.random.default_rng(8), 4, families=2)
    out = st.cluster_bootstrap(statistic, a, b, n=400)
    assert 50 < out.undefined < 150  # P(no f0 among two draws) = 1/4
    assert out.lower == out.upper == 0.0


@pytest.mark.parametrize("only_a,only_b", [(0, 0), (1, 9), (7, 2), (4, 4), (0, 6)])
def test_mcnemar_matches_statsmodels(only_a, only_b):
    a = [True] * only_a + [False] * only_b + [True] * 5 + [False] * 3
    b = [False] * only_a + [True] * only_b + [True] * 5 + [False] * 3
    out = st.mcnemar_exact(a, b)
    assert (out.only_a, out.only_b) == (only_a, only_b)
    ref = sm_mcnemar([[5, only_a], [only_b, 3]], exact=True).pvalue
    assert out.p == pytest.approx(min(1.0, ref))


def test_boolean_input_is_checked():
    with pytest.raises(ValueError):
        st.mcnemar_exact([True, None], [True, False])
    with pytest.raises(ValueError):
        st.noninferiority([True], [True, False])


def paired(only_a, only_b, both, neither):
    """Two boolean vectors with the given cell counts."""
    a = [True] * only_a + [False] * only_b + [True] * both + [False] * neither
    b = [False] * only_a + [True] * only_b + [True] * both + [False] * neither
    return a, b


@pytest.mark.parametrize("only_a,only_b,both", [(5, 12, 130), (0, 3, 40), (20, 4, 10), (2, 2, 96)])
def test_tango_bound_solves_the_score_equation(only_a, only_b, both):
    """Check against a numerically maximised restricted likelihood."""
    n = only_a + only_b + both + 4
    out = st.noninferiority(*paired(only_a, only_b, both, 4))
    delta = out.lower_bound

    def negative_log_likelihood(q):
        cells = np.array([q + delta, q, 1 - 2 * q - delta])
        counts = np.array([only_a, only_b, n - only_a - only_b])
        return -np.sum(counts[counts > 0] * np.log(cells[counts > 0]))

    q = minimize_scalar(negative_log_likelihood, bounds=(max(0, -delta), (1 - delta) / 2),
                        method="bounded", options={"xatol": 1e-12}).x
    score = (only_a - only_b - n * delta) / np.sqrt(n * (2 * q + delta * (1 - delta)))
    assert score == pytest.approx(sps.norm.ppf(0.95), abs=1e-4)
    assert delta < out.difference == pytest.approx((only_a - only_b) / n)


def test_tango_closed_form_edges():
    z2 = sps.norm.ppf(0.95) ** 2
    none = st.noninferiority(*paired(0, 0, 160, 0))
    assert none.lower_bound == pytest.approx(-z2 / (160 + z2)) and none.non_inferior
    all_a = st.noninferiority(*paired(20, 0, 0, 0))
    assert all_a.lower_bound == pytest.approx((20 - z2) / (20 + z2))
    all_b = st.noninferiority(*paired(0, 20, 0, 0))
    assert all_b.lower_bound == -1.0 and not all_b.non_inferior
    assert not st.noninferiority(*paired(0, 16, 144, 0)).non_inferior  # observed -0.10
    assert st.noninferiority(*paired(8, 8, 144, 0)).non_inferior


def test_noninferiority_type_one_error_at_the_margin():
    rng = np.random.default_rng(9)
    runs = 2000
    cells = rng.multinomial(160, [0.02, 0.12, 0.80, 0.06], size=runs)  # true difference -0.10
    rate = np.mean([st.noninferiority(*paired(*c)).non_inferior for c in cells])
    assert 0.03 <= rate <= 0.07


def test_holm_known_answer_and_statsmodels():
    p = {"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.005}
    out = st.holm(p)
    assert list(out) == list(p)
    assert out == pytest.approx({"H1": 0.03, "H2": 0.06, "H3": 0.06, "H4": 0.02})
    random = dict(enumerate(np.random.default_rng(10).random(9) ** 3))
    ref = multipletests(list(random.values()), method="holm")[1]
    assert list(st.holm(random).values()) == pytest.approx(list(ref))


@pytest.mark.parametrize("successes,n", [(0, 100), (3, 17), (50, 100), (100, 100)])
def test_wilson_matches_statsmodels(successes, n):
    ref = proportion_confint(successes, n, alpha=0.05, method="wilson")
    assert st.wilson(successes, n) == pytest.approx(ref, abs=1e-12)


def test_wilson_and_zero_event_bounds():
    assert st.wilson(0, 0) == (None, None)
    assert st.zero_event_upper(0) is None
    assert f"{st.zero_event_upper(100):.1%}" == "3.0%"
    ref = proportion_confint(0, 100, alpha=0.10, method="beta")[1]  # Clopper-Pearson
    assert st.zero_event_upper(100) == pytest.approx(ref)


def test_power_matches_exact_sign_test_power():
    """Differences of -1, 0, +1 make the permutation test a sign test on the non-zero ones."""
    exact = 0.0
    for m_nonzero in range(1, 81):
        k = np.arange(m_nonzero + 1)
        p = np.array([sps.binomtest(int(i), m_nonzero).pvalue for i in k])
        weight = sps.binom.pmf(m_nonzero, 80, 0.4) * sps.binom.pmf(k, m_nonzero, 0.25)
        exact += weight[p <= 0.05].sum()
    pilot = [-1.0] * 6 + [0.0] * 12 + [1.0] * 2
    assert st.power_paired(pilot, 80, simulations=1000, n=2000) == pytest.approx(exact, abs=0.04)


def test_power_behaves():
    pilot = [-1.0] * 6 + [0.0] * 12 + [1.0] * 2
    kwargs = {"simulations": 200, "n": 500}
    assert st.power_paired(pilot, 20, **kwargs) < st.power_paired(pilot, 80, **kwargs)
    assert st.power_paired([0.0, 0.0], 30, **kwargs) == 0.0
    assert st.power_paired([1.0], 30, **kwargs) == 1.0
    assert st.power_paired(pilot, 40, alternative="greater", **kwargs) == 0.0
    assert st.power_paired([-1.0, 1.0], 40, simulations=600, n=500) < 0.08
