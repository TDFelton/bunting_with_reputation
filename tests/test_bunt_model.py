"""Tests for buntrl.bunt_model: the saved bunt pieces load and fit together (1.7e, D133)."""
import numpy as np
import pytest

from buntrl import config
from buntrl.bunt_model import load
from buntrl.bunts import BUNT_CLASSES, allowed_by_rule
from buntrl.data import BASE_OUT_STATES

FILES = (config.FIRST_ATTEMPT_COUNTS_FILE, config.BUNT_PITCH_MODELS_SITUATION_FILE, config.BUNT_OUTCOMES_FILE,
         config.BUNT_ADVANCEMENT_FILE, config.BUNT_TABLE_CHECKS_FILE)


@pytest.fixture(scope="module")
def model():
    if not all(f.exists() for f in FILES):
        pytest.skip("1.7a-1.7d outputs not built")
    return load()


def test_every_distribution_sums_to_one(model):
    for m in (model.first_counts, model.attempt, model.after, model.outcome):
        assert np.allclose(m.sum(axis=1), 1)
    assert all(np.isclose(g["prob"].sum(), 1) for g in model.advancement.values())


def test_impossible_classes_are_zero_and_possible_ones_have_advancement(model):
    rule = allowed_by_rule()
    for state in BASE_OUT_STATES:
        for speed in (26.0, 28.0, 30.0):
            for al in ("Normal", "Strategic"):
                p = model.outcome_probs(state, speed, al)
                assert (p[~rule[BASE_OUT_STATES.index(state)]] == 0).all()
                for c in BUNT_CLASSES:
                    if p[c] > 0:
                        assert (state, c) in model.advancement


def test_lookups(model):
    assert model.first_count_probs("1__ 0")["3-2"] == 0
    assert model.attempt_probs("1__ 0", "Waste", "0-0")["missed_bunt"] > model.attempt_probs("1__ 0", "Heart", "0-0")["missed_bunt"]
    assert model.after_probs("1__ 0", "Heart", "0-1")["swing"] > model.after_probs("1__ 0", "Waste", "0-1")["swing"]
    with pytest.raises(KeyError):
        model.advancement_probs("___ 0", "sac")


def test_attempt_and_after_pieces_follow_the_start_states_situation(model):
    """D144: one (48, 3) slice per situation; states in the same situation share it; sacrifice bunters try again
    after a failed attempt far more often than hitters bunting for a hit (D143)."""
    assert model.attempt.shape == (3 * 48, 3) and model.after.shape == (3 * 48, 3)
    assert np.array_equal(model.after_cells("1__ 0"), model.after_cells("12_ 1"))          # both sacrifice
    assert np.array_equal(model.attempt_cells("___ 0"), model.attempt_cells("1__ 2"))      # both bunt for a hit
    assert model.after_probs("1__ 0", "Heart", "0-1")["bunt"] > 3 * model.after_probs("___ 0", "Heart", "0-1")["bunt"]


def test_raw_pieces_are_the_cells_own_rates(model):
    """D151: raw rates sum to 1, keep the rule mask, and differ from the shrunk rates in thin cells only."""
    raw = load(raw=True)
    for m in (raw.first_counts, raw.attempt, raw.after, raw.outcome):
        assert np.allclose(m.sum(axis=1), 1)
    rule = allowed_by_rule()
    for i, state in enumerate(BASE_OUT_STATES):
        assert (raw.outcome[i * 6:(i + 1) * 6][:, ~rule[i]] == 0).all()
    assert not np.allclose(raw.after, model.after) and raw.advancement.keys() == model.advancement.keys()


def test_earlier_bunt_piece_versions_load(model):
    """D153: d145 differs from now only in the after-attempt piece; d142 is the same in every situation."""
    from buntrl.bunt_model import PITCH_VERSIONS
    d145, d142 = load(pitch_version="d145"), load(pitch_version="d142")
    assert np.array_equal(d145.attempt, model.attempt) and not np.allclose(d145.after, model.after)
    assert np.array_equal(d142.after[:48], d142.after[48:96]) and np.allclose(d142.attempt.sum(axis=1), 1)
    assert PITCH_VERSIONS[0] == "current"


def test_bunt_success_adjustment():
    """D212: the shift moves one class's log-odds by exactly delta, keeps rows summing to 1, changes nothing at the
    fitting centers, and leaves a situation without slopes (squeeze) alone."""
    import numpy as np
    from buntrl.bunt_model import _shift, adjust_for_success
    from buntrl.bunts import ATTEMPT_RESULTS, BUNT_CLASSES
    p = np.array([[0.4, 0.5, 0.1], [0.2, 0.3, 0.5], [0.0, 0.9, 0.1]])
    q = _shift(p, 0, 0.7)
    assert np.allclose(q.sum(axis=1), 1)
    lo = lambda x: np.log(x / (1 - x))
    assert np.allclose(lo(q[:2, 0]) - lo(p[:2, 0]), 0.7)
    assert np.allclose(q[:2, 1] / q[:2, 2], p[:2, 1] / p[:2, 2])    # others rescaled in proportion
    assert np.array_equal(q[2], p[2])                               # a zero probability stays zero
    adj = {"bunt_for_hit": dict(fair_b_f=4.0, fair_speed=-0.07, fair_center_b_f=0.035, fair_center_speed=28.1,
                                safe_b_f=-6.5, safe_center_b_f=0.037)}
    att = np.tile([0.4, 0.5, 0.1], (48, 1))
    fair = np.array([0.0, 0.5, 0.3, 0.1, 0.1])
    a0, f0 = adjust_for_success(att, fair, "___ 0", 0.035, 28.1, adj)
    assert np.allclose(a0, att)
    a1, f1 = adjust_for_success(att, fair, "___ 0", 0.2, 28.1, adj)
    assert (a1[:, ATTEMPT_RESULTS.index("fair_bunt")] > 0.4).all() and f1[BUNT_CLASSES.index("safe")] < 0.5
    a2, f2 = adjust_for_success(att, fair, "__3 0", 0.2, 30.0, adj)    # squeeze: no slopes
    assert np.array_equal(a2, att) and np.array_equal(f2, fair)


def test_pooled_safe_situation_levels():
    """D225/D226: pooled_safe uses the start state's situation level when given, else the single level; the out
    outcomes keep their relative shares and every row sums to 1."""
    from buntrl.bunt_model import pooled_safe
    si = BUNT_CLASSES.index("safe")
    p = np.full(len(BUNT_CLASSES), 1.0 / len(BUNT_CLASSES))
    pooled = {("1__ 0", "Normal"): p, ("___ 0", "Normal"): p}
    one = dict(level=0.0, strategic=-1.0, beta=0.1, mean_speed=27.0)
    two = dict(one, level_by_situation={"sacrifice": -1.0, "bunt_for_hit": 1.0})
    sig = lambda z: 1 / (1 + np.exp(-z))
    assert pooled_safe("1__ 0", "Normal", 27.0, pooled, one)[si] == pytest.approx(0.5)
    assert pooled_safe("1__ 0", "Normal", 27.0, pooled, two)[si] == pytest.approx(sig(-1.0))
    assert pooled_safe("___ 0", "Normal", 28.0, pooled, two)[si] == pytest.approx(sig(1.1))
    for adj in (one, two):
        out = pooled_safe("1__ 0", "Normal", 26.0, pooled, adj)
        assert out.sum() == pytest.approx(1.0)
        rest = np.delete(out, si)
        assert np.allclose(rest, rest[0])


def test_pooled_safe_third_base_depth_responds_to_bunt_rate():
    """D238: P(safe) falls as b_f rises (the third baseman moves in) by exactly per_ft x the depth change, the rows still
    sum to 1, and b_f and xwoba are required once depth is in the model."""
    from buntrl.bunt_model import pooled_safe, third_base_depth
    si = BUNT_CLASSES.index("safe")
    pooled = {("___ 0", "Normal"): np.full(len(BUNT_CLASSES), 1.0 / len(BUNT_CLASSES))}
    dep = dict(speed=-1.0, xwoba=30.0, sqrt_b_f={"0": -50.0, "1": -40.0, "27": -20.0}, speed0=27.0, xwoba0=0.32, per_ft=0.035)
    adj = dict(level=0.0, strategic=0.0, beta=0.0, mean_speed=27.0, depth=dep)
    assert third_base_depth("___ 0", 27.0, 0.32, 0.04, dep) == pytest.approx(-10.0)
    assert third_base_depth("12_ 1", 28.0, 0.32, 0.04, dep) == pytest.approx(-5.0)
    p = [pooled_safe("___ 0", "Normal", 27.0, pooled, adj, b, 0.32) for b in (0.0, 0.04, 0.16)]
    assert p[0][si] == pytest.approx(0.5) and p[0][si] > p[1][si] > p[2][si]
    assert np.log(p[1][si] / (1 - p[1][si])) == pytest.approx(-0.35)
    assert all(q.sum() == pytest.approx(1.0) for q in p)
    with pytest.raises(ValueError):
        pooled_safe("___ 0", "Normal", 27.0, pooled, adj)


def test_pooled_safe_theta_safe_moves_bunts_for_a_hit_only():
    """D240: the batter's safe skill adds to the log-odds of safe on bunts for a hit and leaves sacrifices alone."""
    from buntrl.bunt_model import pooled_safe
    si = BUNT_CLASSES.index("safe")
    p = np.full(len(BUNT_CLASSES), 1.0 / len(BUNT_CLASSES))
    pooled = {("1__ 0", "Normal"): p, ("___ 0", "Normal"): p}
    adj = dict(level=0.0, strategic=0.0, beta=0.0, mean_speed=27.0)
    hit, sac = (pooled_safe(s, "Normal", 27.0, pooled, adj, theta_safe=0.5) for s in ("___ 0", "1__ 0"))
    assert hit[si] == pytest.approx(1 / (1 + np.exp(-0.5))) and hit.sum() == pytest.approx(1.0)
    assert sac[si] == pytest.approx(0.5)
