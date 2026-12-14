"""Tests for buntrl.pa_chain: small chains solved by hand (1.8b)."""
from math import comb

import numpy as np
import pandas as pd
import pytest

from buntrl.bip import BIP_CLASSES, INNING_OVER
from buntrl.bunts import BUNT_CLASSES
from buntrl.data import BASE_OUT_STATES
from buntrl.pa_chain import (BB, BIP0, BUNT0, ENDINGS, HBP, K, KB, BuntProbs, PitchProbs, bunt, count_index, ending_values,
                             expected_re24, simulate, strikeout, swing_away, walk)

UNIFORM_ZONE = np.full((12, 4), 0.25)


def pitches(take=(1, 0, 0), result=(1, 0, 0), swing=0.0, bip=None):
    return PitchProbs(zone=UNIFORM_ZONE, swing=np.full(48, swing), take=np.tile(take, (48, 1)).astype(float),
                      result=np.tile(result, (48, 1)).astype(float),
                      bip=np.tile(np.eye(len(BIP_CLASSES))[0] if bip is None else bip, (4, 1)))


def test_always_a_ball_is_a_four_pitch_walk():
    r = swing_away(pitches(take=(1, 0, 0)))
    assert np.isclose(r["endings"][BB], 1) and np.isclose(r["pitches"], 4)
    assert np.allclose(r["count_reach"][[count_index(b, 0) for b in range(4)]], 1)


def test_always_a_whiff_is_a_three_pitch_strikeout():
    r = swing_away(pitches(swing=1.0, result=(1, 0, 0)))
    assert np.isclose(r["endings"][K], 1) and np.isclose(r["pitches"], 3)


def test_two_strike_fouls_loop_until_the_ball_is_in_play():
    f = 0.6
    r = swing_away(pitches(swing=1.0, result=(0, f, 1 - f)))
    assert np.isclose(r["endings"][BIP0], 1) and np.isclose(r["pitches"], 1 / (1 - f))
    assert np.isclose(r["count_reach"][count_index(0, 2)], f * f)     # two fouls to reach 0-2, once


def test_walk_probability_matches_the_negative_binomial():
    p = 0.4                                         # always take; ball with probability p, else a called strike
    r = swing_away(pitches(take=(p, 1 - p, 0)))
    walk_p = sum(comb(3 + k, k) * p ** 4 * (1 - p) ** k for k in range(3))
    assert np.isclose(r["endings"][BB], walk_p) and np.isclose(r["endings"][K], 1 - walk_p)


def test_endings_sum_to_one_with_random_pieces():
    rng = np.random.default_rng(0)
    norm = lambda a: a / a.sum(axis=-1, keepdims=True)
    pp = PitchProbs(zone=norm(rng.random((12, 4))), swing=rng.random(48), take=norm(rng.random((48, 3))),
                    result=norm(rng.random((48, 3))), bip=norm(rng.random((4, len(BIP_CLASSES)))))
    bp = BuntProbs(first_count=norm(rng.random(12)), attempt=norm(rng.random((48, 3))), after=norm(rng.random((48, 3))),
                   fair_class=norm(rng.random(len(BUNT_CLASSES))))
    assert np.isclose(swing_away(pp)["endings"].sum(), 1) and np.isclose(bunt(pp, bp)["endings"].sum(), 1)


def test_a_bunter_who_fouls_every_attempt_strikes_out_in_three_pitches():
    first = np.zeros(12)
    first[count_index(0, 0)] = 1
    bp = BuntProbs(first_count=first, attempt=np.tile([0, 1.0, 0], (48, 1)), after=np.tile([1.0, 0, 0], (48, 1)),
                   fair_class=np.eye(len(BUNT_CLASSES))[0])
    r = bunt(pitches(), bp)
    assert np.isclose(r["endings"][KB], 1) and np.isclose(r["pitches"], 3)     # a two-strike foul bunt
    bp.attempt = np.tile([1.0, 0, 0], (48, 1))                         # now every attempt is fair
    assert np.isclose(bunt(pitches(), bp)["endings"][BUNT0], 1)


def test_walk_and_strikeout_rules():
    assert walk("___ 0") == ("1__ 0", 0) and walk("1_3 1") == ("123 1", 0) and walk("_2_ 0") == ("12_ 0", 0)
    assert walk("123 2") == ("123 2", 1) and walk("12_ 1") == ("123 1", 0)
    assert strikeout("1__ 1") == ("1__ 2", 0) and strikeout("123 2") == (INNING_OVER, 0)


def test_ending_values_and_expected_re24():
    re = pd.Series(np.linspace(0.1, 2.4, 24), index=BASE_OUT_STATES)
    v = ending_values("___ 0", re, {("___ 0", "single"): re["1__ 0"]}, {})
    assert np.isclose(v[BB], re["1__ 0"] - re["___ 0"]) and np.isclose(v[K], re["___ 1"] - re["___ 0"])
    single = BIP0 + list(BIP_CLASSES).index("single")
    e = np.zeros(len(v))
    e[[K, single]] = 0.5
    assert np.isclose(expected_re24(e, v), 0.5 * v[K] + 0.5 * v[single])
    e[HBP + 0] = 0.0
    e[BIP0] = 0.1                                                       # 'out' has no value here: must raise
    with pytest.raises(ValueError):
        expected_re24(e, v)


def test_solve_many_equals_reward_pa_by_pa():
    """The batch engine (1.8d) gives the same chain as reward() for each PA, with its own controls or a zone override."""
    from buntrl import config
    from buntrl.pa_chain import SimModels
    if not (config.ZONE_MIX_VALIDATION_FILE.exists() and config.BUNT_ADVANCEMENT_FILE.exists()):
        pytest.skip("1.6-1.8a outputs not built")
    sim = SimModels.load()
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"state": ["___ 0", "1__ 0", "_2_ 1", "123 1", "1_3 2"], "f": ["Normal", "Strategic", "Normal", "Strategic", "Normal"],
                      "b": [0.01, 0.12, 0.0, 0.05, 0.3], "speed": [27.5, 29.8, 25.1, 28.0, 30.5],
                      "xwoba": [0.315, 0.380, 0.260, 0.300, 0.340], "action": ["swing", "bunt", "swing", "bunt", "bunt"],
                      "p_throws": ["R", "L", "R", "R", "L"], "stand": ["L", "R", "R", "L", "R"], "lineup_slot": [1, 9, 4, 2, 7],
                      "inning": [1, 7, 12, 3, 9], "score_diff": [0, -2, 6, 1, -7]})
    d["theta_swing"] = list(rng.normal(0, 0.3, (len(d), 4)))
    d["theta_result"] = list(rng.normal(0, 0.4, (len(d), 8)))
    controls = ["p_throws", "stand", "lineup_slot", "inning", "score_diff"]
    batch = sim.solve_many(d)
    zones = []
    for i, r in d.iterrows():
        c = pd.DataFrame([r[controls]]).assign(base_out=r["state"], weight=1.0)
        one = sim.reward(r["action"], r["state"], r["f"], r["b"], r["speed"], r["xwoba"], r["theta_swing"], r["theta_result"], c)
        assert np.allclose(batch["endings"][i], one["endings"], atol=1e-12)
        assert np.isclose(batch["expected_re24"][i], one["expected_re24"], atol=1e-12)
        assert np.isclose(batch["pitches"][i], one["pitches"]) and np.allclose(batch["count_reach"][i], one["count_reach"])
        zones.append(sim.zone_probs(r["b"], r["speed"], r["xwoba"], c))
    override = sim.solve_many(d, zone=np.stack(zones))
    assert np.allclose(override["expected_re24"], batch["expected_re24"], atol=1e-12)


@pytest.mark.parametrize("action", ["swing", "bunt"])
def test_simulated_pas_match_the_exact_chain(action):
    rng = np.random.default_rng(5)
    norm = lambda a: a / a.sum(axis=-1, keepdims=True)
    pp = PitchProbs(zone=norm(rng.random((12, 4))), swing=rng.random(48), take=norm(rng.random((48, 3))),
                    result=norm(rng.random((48, 3))), bip=norm(rng.random((4, len(BIP_CLASSES)))))
    bp = BuntProbs(first_count=norm(rng.random(12)), attempt=norm(rng.random((48, 3))), after=norm(rng.random((48, 3))),
                   fair_class=norm(rng.random(len(BUNT_CLASSES))))
    exact = swing_away(pp) if action == "swing" else bunt(pp, bp)
    n = 20000
    sims = [simulate(rng, pp, bp, action) for _ in range(n)]
    freq = np.bincount([s["ending"] for s in sims], minlength=len(ENDINGS)) / n
    se = np.sqrt(exact["endings"] * (1 - exact["endings"]) / n) + 1e-12
    assert (np.abs(freq - exact["endings"]) < 4 * se + 1e-9).all()
    p = np.array([s["pitches"] for s in sims])
    assert abs(p.mean() - exact["pitches"]) < 4 * p.std() / np.sqrt(n)


def test_swing_away_from_a_later_count():
    """Always a ball: from 3-1 the PA is a one-pitch walk; from 1-2, three pitches; 0-0 is the default start."""
    pp = pitches(take=(1, 0, 0))
    assert np.isclose(swing_away(pp, count_index(3, 1))["pitches"], 1)
    assert np.isclose(swing_away(pp, count_index(1, 2))["pitches"], 3)
    assert np.allclose(swing_away(pp, count_index(0, 0))["endings"], swing_away(pp)["endings"])


def _window300_quick():
    """The redesigned MDP's 3-hitter quick inputs (scripts/phase3_mdp_inputs.py --quick 3 --version window300)."""
    from buntrl import config
    fi, fh = config.MDP_INPUTS_FILE["window300"], config.MDP_HITTERS_FILE["window300"]
    fi, fh = fi.with_name(fi.stem + "_quick.npz"), fh.with_name(fh.stem + "_quick.parquet")
    if not (fi.exists() and fh.exists()):
        pytest.skip("window300 quick inputs not built")
    return np.load(fi), pd.read_parquet(fh)


CASES = [("bunt", "___ 0", 40, 1), ("swing", "1__ 1", 4, 0)]    # (action, state, b_f index, Strategic)


def test_pa_probs_reproduce_the_mdp_rewards_exactly():
    """D212 / Phase 4: the learners' PA pieces (pa_probs) give exactly the DP reward R[s, k, f, a] of the MDP inputs."""
    from buntrl.mdp import FS, b_grid
    from buntrl.pa_chain import SimModels, swing_away
    inp, hitters = _window300_quick()
    sim = SimModels.load(zone_mix_file=None, bunt_success=True)
    h, g = hitters.iloc[0], b_grid()
    for action, state, k, f in CASES:
        s = BASE_OUT_STATES.index(state)
        pp, bp = sim.pa_probs(state, FS[f], inp["zone"][0, k], h["speed"], h["xwoba"], h["theta_swing"],
                              h["theta_result"], g[k])
        r = swing_away(pp) if action == "swing" else bunt(pp, bp)
        val = ending_values(state, sim.re24, sim.bip_values, sim.bunt_values)
        exact = float(np.nansum(np.where(r["endings"] > 0, r["endings"] * val, 0.0)))
        assert abs(exact - inp["rewards"][0, s, k, f, 0 if action == "swing" else 1]) < 1e-9


@pytest.mark.parametrize("case", CASES)
def test_sampled_pas_match_the_mdp_rewards(case):
    """D212 / Phase 4: the mean RE24 of PAs sampled with sample_pa matches the DP reward within 4 SE."""
    from buntrl.mdp import FS, b_grid
    from buntrl.pa_chain import SimModels
    action, state, k, f = case
    inp, hitters = _window300_quick()
    sim = SimModels.load(zone_mix_file=None, bunt_success=True)
    h, g = hitters.iloc[0], b_grid()
    rng = np.random.default_rng(31)
    x = np.array([sim.sample_pa(rng, action, state, FS[f], inp["zone"][0, k], h["speed"], h["xwoba"],
                                h["theta_swing"], h["theta_result"], g[k])["re24"] for _ in range(20_000)])
    target = inp["rewards"][0, BASE_OUT_STATES.index(state), k, f, 0 if action == "swing" else 1]
    assert abs(x.mean() - target) < 4 * x.std(ddof=1) / np.sqrt(len(x))
