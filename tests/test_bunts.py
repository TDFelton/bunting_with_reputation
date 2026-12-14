"""Tests for buntrl.bunts: situation and speed groups (1.7, D125)."""
import numpy as np

from buntrl.bunts import ATTEMPT_RESULTS, BUNT_CLASSES, allowed_by_rule, bunt_class, fair_bunt_rates, first_attempt_counts, situation, situation_cells, situation_zone_count_rates, speed_cuts, speed_group, zone_count_rates
from buntrl.data import BASE_OUT_STATES
from buntrl.pitch_models import COUNTS


def test_situation_groups():
    got = dict(zip(BASE_OUT_STATES, situation(BASE_OUT_STATES)))
    assert got["1__ 0"] == got["12_ 1"] == got["_2_ 0"] == "sacrifice"
    assert got["__3 0"] == got["123 1"] == got["1_3 0"] == "squeeze"
    assert got["___ 0"] == got["___ 1"] == got["1__ 2"] == got["123 2"] == "bunt_for_hit"
    assert sum(v == "sacrifice" for v in got.values()) == 6 and sum(v == "squeeze" for v in got.values()) == 8


def test_speed_groups_are_terciles_and_keep_missing():
    cuts = speed_cuts([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan])
    groups = speed_group([1.0, 3.5, 6.0, np.nan], cuts)
    assert list(groups[:3]) == ["slow", "mid", "fast"] and groups.isna().tolist()[3]


def test_first_attempt_counts_shrink_a_thin_state_toward_its_group():
    rng = np.random.default_rng(0)
    # Sacrifice states start at 0-0 most of the time; one sacrifice state ('_2_ 1') has a single PA, at 1-1.
    states = list(rng.choice(["1__ 0", "12_ 0", "_2_ 0"], 600)) + ["_2_ 1"] + ["___ 0"] * 300
    counts = list(rng.choice(["0-0", "1-0"], 600, p=[0.8, 0.2])) + ["1-1"] + list(rng.choice(["0-0", "0-1"], 300))
    rates, fit = first_attempt_counts(states, counts)
    assert np.allclose(rates.sum(axis=1), 1)
    thin = rates[BASE_OUT_STATES.index("_2_ 1")]
    assert thin[COUNTS.index("0-0")] > thin[COUNTS.index("1-1")]       # leans on its group, not its one PA
    assert (rates[:, COUNTS.index("3-2")] == 0).all()                    # never seen league-wide


def test_zone_count_rates_fill_an_empty_cell_from_its_zone():
    rng = np.random.default_rng(1)
    zones = rng.choice(["Heart", "Waste"], 2000)
    p_miss = np.where(zones == "Waste", 0.3, 0.05)
    labels = np.where(rng.random(2000) < p_miss, "missed_bunt", rng.choice(["fair_bunt", "foul_bunt"], 2000))
    counts = rng.choice(["0-0", "0-1"], 2000)
    rates, fit = zone_count_rates(zones, counts, labels, ATTEMPT_RESULTS)
    assert np.allclose(rates.sum(axis=1), 1)
    miss = list(ATTEMPT_RESULTS).index("missed_bunt")
    heart_00, waste_00 = COUNTS.index("0-0"), 3 * len(COUNTS) + COUNTS.index("0-0")
    assert rates[waste_00, miss] > 0.2 > 0.1 > rates[heart_00, miss]
    heart_32 = COUNTS.index("3-2")                                    # no pitches: takes its zone's rates
    assert np.allclose(rates[heart_32], fit["group_rates"][0])


def test_bunt_classes_and_rule_mask():
    assert bunt_class(["sac_bunt", "double", "fielders_choice", "fielders_choice_out"]).tolist() == ["sac", "safe", "safe", "lead_runner_out"]
    a = dict(zip(BASE_OUT_STATES, allowed_by_rule()))
    sac, lro, dp = (BUNT_CLASSES.index(c) for c in ("sac", "lead_runner_out", "double_play"))
    assert not a["___ 0"][sac] and not a["___ 0"][lro] and a["___ 0"].sum() == 2
    assert a["1__ 2"][lro] and not a["1__ 2"][sac] and not a["1__ 2"][dp] and a["1__ 0"].all()


def test_fair_bunt_rates_respect_the_mask_and_pool_speed_within_situation():
    rng = np.random.default_rng(2)
    n = 3000
    states = rng.choice(["___ 0", "1__ 0", "_2_ 1"], n)
    speed = rng.choice(["slow", "mid", "fast"], n)
    align = rng.choice(["Normal", "Strategic"], n)
    p_safe = np.where(speed == "fast", 0.6, 0.3)
    safe = rng.random(n) < p_safe
    other = np.where(states == "___ 0", "out", rng.choice(["sac", "out"], n))
    classes = np.where(safe, "safe", other)
    rates, fit = fair_bunt_rates(states, speed, align, classes, allowed_by_rule())
    assert np.allclose(rates.sum(axis=1), 1)
    cell = lambda st, sp, al: (BASE_OUT_STATES.index(st) * 3 + ["slow", "mid", "fast"].index(sp)) * 2 + ["Normal", "Strategic"].index(al)
    assert rates[cell("___ 0", "fast", "Normal"), BUNT_CLASSES.index("sac")] == 0
    s = BUNT_CLASSES.index("safe")
    assert rates[cell("1__ 1", "fast", "Normal"), s] > rates[cell("1__ 1", "slow", "Normal"), s]   # no data: pooled


def test_situation_zone_count_rates_keep_situations_apart_and_fill_empty_cells():
    """Sacrifices in Heart always fair, bunts for a hit in Heart always foul (200 each at 0-0 and 1-1); a squeeze in
    Heart only at 0-0. Situations stay apart, an empty cell takes its situation x zone rates, rows sum to 1."""
    sits = ["sacrifice"] * 400 + ["bunt_for_hit"] * 400 + ["squeeze"] * 20
    counts = (["0-0"] * 200 + ["1-1"] * 200) * 2 + ["0-0"] * 20
    labels = ["fair_bunt"] * 400 + ["foul_bunt"] * 400 + ["fair_bunt"] * 10 + ["missed_bunt"] * 10
    rates, fit = situation_zone_count_rates(sits, ["Heart"] * len(sits), counts, labels, ATTEMPT_RESULTS)
    assert rates.shape == (3 * 48, 3) and np.allclose(rates.sum(axis=1), 1)
    sac, hit = situation_cells(["sacrifice", "bunt_for_hit"], ["Heart"] * 2, ["0-0"] * 2)
    assert rates[sac, 0] > 0.9 and rates[hit, 1] > 0.9
    squeeze_empty = situation_cells(["squeeze"], ["Heart"], ["2-2"])[0]
    sit_zone = fit["levels"][1]                     # levels are top first: zone, situation x zone, cell
    assert np.allclose(rates[squeeze_empty], sit_zone[1 * 4 + 0])   # squeeze is situation 1 (SITUATIONS), Heart zone 0


def test_strikes_level_keeps_one_and_two_strike_cells_apart():
    """Sacrifices in Heart: bunt again on half the pitches at 0-1, never at 0-2 (300 each), and 3 pitches at 1-2 with
    one bunt. Without the strikes level the thin 1-2 cell leans on the pooled Heart rate; with it, on the two-strike
    rate, so it comes out lower."""
    counts = ["0-1"] * 300 + ["0-2"] * 300 + ["1-2"] * 3
    labels = ["bunt", "swing"] * 150 + ["swing"] * 300 + ["bunt", "swing", "swing"]
    kw = dict(situations=["sacrifice"] * len(counts), zones=["Heart"] * len(counts), counts=counts, labels=labels,
              classes=("bunt", "take", "swing"))
    pooled, _ = situation_zone_count_rates(**kw)
    split, fit = situation_zone_count_rates(**kw, by_strikes=True)
    c12, c01 = situation_cells(["sacrifice"] * 2, ["Heart"] * 2, ["1-2", "0-1"])
    assert split[c12, 0] < pooled[c12, 0] and np.allclose(split.sum(axis=1), 1)
    assert len(fit["levels"]) == 4 and split[c01, 0] > 0.4
