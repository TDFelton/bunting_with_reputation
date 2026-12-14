"""Logic tests for the swing-away pitch-model candidates and their comparison (buntrl.pitch_models, PLAN 1.5, D082).

Synthetic pitches with known rates; they test the code, not Statcast's data.
"""
import numpy as np
import pandas as pd
import pytest

from buntrl import config
from buntrl.pitch_models import (COUNTS, N_CELLS, Boosting, CellRates, SplineLogit, batter_folds, cell_index, compare,
                                 compare_runs, cross_validate, dirichlet_strength, grid_end_fits, one_se_choice,
                                 paired_se, pitch_log_loss)


def synthetic(n=60_000, n_batters=120, seed=1):
    """Pitches whose true swing probability is a cell effect plus a smooth speed effect (no xwOBA effect)."""
    rng = np.random.default_rng(seed)
    batter = rng.integers(0, n_batters, n)
    speed = rng.normal(27, 1.3, n_batters)[batter]
    xwoba = rng.normal(0.31, 0.03, n_batters)[batter]
    cell = rng.integers(0, N_CELLS, n)
    cell_effect = np.linspace(-2, 2, N_CELLS)
    p = 1 / (1 + np.exp(-(cell_effect[cell] + 0.4 * np.sin(speed - 27))))
    y = (rng.random(n) < p).astype(int)
    count = np.array(COUNTS)[cell % len(COUNTS)]
    d = pd.DataFrame({"cell": cell, "balls": [int(c[0]) for c in count], "strikes": [int(c[2]) for c in count],
                      "speed": speed, "xwoba": xwoba, "batter": batter})
    return d, y, p


def test_cell_index_layout_and_unknown_labels():
    idx = cell_index(["Heart", "Waste", "Fringe"], ["0-0", "3-2", "1-1"])
    assert idx.tolist() == [0, 3 * 12 + 11, 1 * 12 + 4]
    assert (idx // 12).tolist() == [0, 3, 1]
    with pytest.raises(ValueError):
        cell_index(["Shadow"], ["0-0"])      # Savant's name; ours is Fringe


def test_batter_folds_keep_each_batter_in_one_fold():
    b = np.repeat(np.arange(23), 5)
    f = batter_folds(b, n_folds=5, seed=0)
    assert pd.Series(f).groupby(b).nunique().max() == 1
    assert sorted(set(f)) == [0, 1, 2, 3, 4]


def test_pitch_log_loss():
    p = np.array([[0.25, 0.75], [1.0, 0.0]])
    assert pitch_log_loss(p, np.array([1, 1])) == pytest.approx([-np.log(0.75), -np.log(config.PROB_CLIP)])


def test_paired_se_matches_the_cluster_formula_and_is_zero_for_equal_batters():
    diff = np.array([1.0, 3.0, 0.0, 2.0, 2.0])
    b = np.array([0, 0, 1, 2, 2])
    # D = (4, 0, 4), n = (2, 1, 2), N = 5, dbar = 8/5; residuals 0.8, -1.6, 0.8
    expected = np.sqrt(3 / 2 * (0.8 ** 2 + 1.6 ** 2 + 0.8 ** 2)) / 5
    assert paired_se(diff, b) == pytest.approx(expected)
    assert paired_se(np.full(6, 0.5), np.repeat([0, 1, 2], 2)) == pytest.approx(0.0)


def test_one_se_rule_takes_the_simplest_close_enough_candidate():
    mean = {"cells": 0.70, "logit": 0.6005, "logit_zone": 0.6000, "boosting": 0.6001}
    se = {"cells": 0.01, "logit": 0.001, "logit_zone": 0.0, "boosting": 0.0002}
    assert one_se_choice(mean, se) == "logit"
    se["logit"] = 0.0001                     # now logit's gap (0.0005) is 5 SEs: too far
    assert one_se_choice(mean, se) == "logit_zone"


def test_dirichlet_strength_recovers_a_known_prior():
    rng = np.random.default_rng(3)
    parent, k_true = np.array([0.2, 0.3, 0.5]), 80.0
    rates = rng.dirichlet(k_true * parent, size=400)
    counts = np.vstack([rng.multinomial(500, r) for r in rates])
    k, at_bound = dirichlet_strength(counts, np.tile(parent, (400, 1)))
    assert not at_bound and 60 < k < 105


def test_a_class_impossible_in_a_parent_drops_out_and_stays_at_zero():
    # Cells 0-199 never see class 2 (its parent rate is 0); the strength must equal the fit without that class.
    rng = np.random.default_rng(4)
    rates = rng.dirichlet(80.0 * np.array([0.4, 0.6]), size=200)
    two = np.vstack([rng.multinomial(300, r) for r in rates])
    three = np.column_stack([two, np.zeros(200)])
    k2, _ = dirichlet_strength(two, np.tile([0.4, 0.6], (200, 1)))
    k3, _ = dirichlet_strength(three, np.tile([0.4, 0.6, 0.0], (200, 1)))
    assert k3 == pytest.approx(k2, rel=1e-9)
    with pytest.raises(ValueError):                    # a class the cells do contain can't have a zero parent rate
        dirichlet_strength(three + [0, 0, 1], np.tile([0.4, 0.6, 0.0], (200, 1)))
    # CellRates: a class that never occurs in a zone gets exactly 0 there, and rows still sum to 1.
    zone0 = np.arange(len(COUNTS))                     # zone 0's 12 cells; every zone has pitches
    cells = np.repeat(np.arange(N_CELLS), 50)
    y = np.where(cells < len(COUNTS), np.arange(len(cells)) % 2, np.arange(len(cells)) % 3)
    m = CellRates(3).fit(pd.DataFrame({"cell": cells}), y)
    assert (m.rates[zone0, 2] == 0).all() and (m.rates[len(COUNTS):, 2] > 0).all()
    assert np.allclose(m.rates.sum(axis=1), 1)


def test_cell_rates_shrink_sparse_cells_more_and_rows_sum_to_one():
    d, y, _ = synthetic()
    sparse = d["cell"] == 5
    keep = ~sparse | (np.arange(len(d)) % 50 == 0)    # leave cell 5 with only a few pitches
    m = CellRates(2).fit(d[keep], y[keep])
    assert np.allclose(m.rates.sum(axis=1), 1)
    raw = m.counts[:, 1] / m.counts.sum(axis=1)
    parent = m.counts[:12].sum(axis=0)[1] / m.counts[:12].sum()     # cells 0-11 are zone 0
    big = 7
    assert abs(m.rates[5, 1] - raw[5]) / abs(parent - raw[5]) > abs(m.rates[big, 1] - raw[big]) / abs(parent - raw[big])


@pytest.mark.parametrize("by_zone", [False, True])
def test_spline_logit_recovers_the_true_probabilities_and_converges(by_zone):
    d, y, p = synthetic()
    m = SplineLogit(by_zone, seed=0).fit(d, y)
    x = m.design(d)
    n_zones = len(config.ZONES)
    assert x.shape[1] == n_zones + N_CELLS + (n_zones if by_zone else 1) * 2 * (config.SPLINE_N_KNOTS + config.SPLINE_DEGREE - 2)
    s = m.summary()
    assert s["converged"] and [t["C"] for t in s["tuning"]] == list(config.LOGIT_C_GRID)
    assert np.abs(m.predict_proba(d)[:, 1] - p).mean() < 0.02


def test_spline_logit_keeps_a_class_a_sparse_cell_never_showed_possible():
    """The 1.5a trial run's failure: a sparse cell with no pitch of some class (like the 3 swings at 3-0 in Waste).
    Unpenalized, that class's probability goes to 0 and the fit doesn't converge; the ridge pulls the cell toward
    its zone instead. (With many pitches of one class, a near-0 probability would be right, so the cell is sparse.)"""
    d, y, _ = synthetic()
    in5 = (d["cell"] == 5).to_numpy()
    keep = ~in5 | (np.cumsum(in5) <= 3)      # cell 5 (zone 0) keeps 3 pitches
    d, y = d[keep].reset_index(drop=True), y[keep].copy()
    lone = (d["cell"] == 5).to_numpy()
    y[lone] = 1                              # all 3 are swings
    m = SplineLogit(False, seed=0).fit(d, y)
    p_take = m.predict_proba(d[lone])[:, 0]
    zone_take = 1 - y[(d["cell"] // 12 == 0).to_numpy() & ~lone].mean()
    assert m.summary()["converged"]
    assert p_take.min() > 0.01 and p_take.max() < zone_take


def test_boosting_tunes_inside_the_training_data_and_returns_probabilities():
    d, y, _ = synthetic(n=20_000, n_batters=60)
    m = Boosting(seed=0).fit(d, y)
    s = m.summary()
    assert [t["leaves"] for t in s["tuning"]] == list(config.HGB_LEAF_GRID)
    assert 1 <= s["trees"] <= config.HGB_MAX_ITER
    assert s["leaves_at_grid_edge"] == (s["leaves"] in (min(config.HGB_LEAF_GRID), max(config.HGB_LEAF_GRID)))
    assert np.allclose(m.predict_proba(d).sum(axis=1), 1)


def test_grid_end_fits_flags_only_end_choices_with_their_gain():
    def logit(fold, c, losses):
        return {"fold": fold, "candidate": "logit", "C": c,
                "tuning": [{"C": g, "held_out_log_loss": v} for g, v in zip((0.01, 0.1, 1.0), losses)]}
    fits = [logit(0, 0.01, (1.0, 1.2, 1.3)),          # low end, still falling: gain 0.2
            logit(1, 0.1, (1.2, 1.0, 1.3)),           # interior: not listed
            logit(2, 1.0, (1.3, 1.1, 1.1)),           # high end, flat: gain 0
            {"fold": 0, "candidate": "boosting", "leaves": 15, "trees": 40,
             "tuning": [{"leaves": 15, "trees": 40, "held_out_log_loss": 0.5},
                        {"leaves": 31, "trees": 30, "held_out_log_loss": 0.6}]},
            {"fold": 0, "candidate": "cells", "prior_strength_k": 6.0}]
    out = grid_end_fits(fits)
    assert [(r["fold"], r["candidate"], r["end"]) for r in out] == [(0, "logit", "low"), (2, "logit", "high"), (0, "boosting", "low")]
    assert [r["gain_over_neighbor"] for r in out] == pytest.approx([0.2, 0.0, 0.1])
    assert out[0]["neighbor"] == 0.1 and out[2]["neighbor"] == 31


def test_compare_runs_matches_fits_and_flags_changed_settings():
    def run(c_fold1, loss_fold1, choice):
        fits = [{"fold": k, "candidate": "cells", "prior_strength_k": 6.0} for k in (0, 1)]
        fits += [{"fold": 0, "candidate": "logit", "C": 0.1}, {"fold": 1, "candidate": "logit", "C": c_fold1}]
        return {"models": {"swing": {"fits": fits, "choice": choice,
                                     "by_fold": {"cells": {0: 0.50, 1: 0.52}, "logit": {0: 0.51, 1: loss_fold1}},
                                     "mean_log_loss": {"cells": 0.51, "logit": (0.51 + loss_fold1) / 2}}}}
    first, second = run(0.01, 0.53, "cells"), run(0.001, 0.50, "logit")
    first = {"models": {"swing": {**first["models"]["swing"],      # a run read back from JSON has string fold keys
                                  "by_fold": {c: {str(k): v for k, v in f.items()}
                                              for c, f in first["models"]["swing"]["by_fold"].items()}}}}
    out = compare_runs(first, second)["swing"]
    assert out["same_setting_fits"] == 3 and out["changed_setting_fits"] == 1
    assert out["largest_abs_loss_change_same_setting"] == 0.0
    changed = [r for r in out["fits"] if not r["same_setting"]][0]
    assert (changed["fold"], changed["candidate"], changed["first_setting"], changed["second_setting"]) == (1, "logit", {"C": 0.01}, {"C": 0.001})
    assert changed["loss_change"] == pytest.approx(-0.03)
    assert out["mean_log_loss_change"]["logit"] == pytest.approx(-0.015)
    assert out["choice"] == {"first": "cells", "second": "logit"}


def test_cross_validation_scores_every_pitch_out_of_fold_and_prefers_the_true_model():
    d, y, _ = synthetic()
    d["fold"] = batter_folds(d["batter"], n_folds=3, seed=0)
    oof, fits = cross_validate(d, y, 2, candidates=("cells", "logit"), log=lambda s: None)
    assert all(not np.isnan(v).any() for v in oof.values())
    assert len(fits) == 3 * 2
    out = compare(oof, y, d["batter"].to_numpy(), order=("cells", "logit"))
    assert out["best"] == "logit"            # the truth has a speed effect, which cells can't see
