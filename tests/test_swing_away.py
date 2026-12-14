"""Tests for buntrl.swing_away: the simulator's swing-away pitch probabilities (1.5c-4, D107)."""
import numpy as np
import pytest
from scipy.special import expit

from buntrl import config
from buntrl.pitch_models import COUNTS, N_CELLS
from buntrl.swing_away import SwingAwayModel, load, param_names


def toy_model(seed=0):
    rng = np.random.default_rng(seed)
    def rates(k):
        r = rng.uniform(0.05, 1, size=(N_CELLS, k))
        return r / r.sum(axis=1, keepdims=True)
    return SwingAwayModel(swing_rates=rates(2), result_rates=rates(3), take_rates=rates(3))


def test_zero_shifts_give_the_cell_tables_and_rows_sum_to_one():
    m = toy_model()
    p = m.probs(np.zeros(4), np.zeros(8))
    assert np.allclose(p["swing"], m.swing_rates[:, 0]) and np.allclose(p["result"], m.result_rates)
    shifted = m.probs(np.array([0.3, -0.2, 0.5, 1.0]), np.linspace(-1, 1, 8))
    assert np.allclose(shifted["result"].sum(axis=-1), 1) and ((shifted["swing"] > 0) & (shifted["swing"] < 1)).all()


def test_a_shift_moves_only_its_own_zone_and_class():
    m = toy_model(1)
    theta_r = np.zeros(8)
    theta_r[2 * 2 + 1] = 0.7                          # Chase (zone 2), foul (class 1)
    p = m.probs(np.array([0, 0.4, 0, 0]), theta_r)    # Fringe (zone 1) swing shift
    zone = np.arange(N_CELLS) // len(COUNTS)
    base_logodds = np.log(m.swing_rates[:, 0] / m.swing_rates[:, 1])
    assert np.allclose(p["swing"], expit(base_logodds + 0.4 * (zone == 1)))
    lo = np.log(p["result"] / p["result"][:, 2:])     # log-odds against a ball in play
    base = np.log(m.result_rates / m.result_rates[:, 2:])
    assert np.allclose(lo[:, 0], base[:, 0]) and np.allclose(lo[:, 1], base[:, 1] + 0.7 * (zone == 2))
    batch = m.probs(np.zeros((5, 4)), np.zeros((5, 8)))   # several batters at once
    assert batch["swing"].shape == (5, N_CELLS) and batch["result"].shape == (5, N_CELLS, 3)


def test_param_names_follow_the_design_order():
    assert param_names("swing", "similar") == [f"swing_similar_{z}_swing" for z in config.ZONES]
    assert param_names("result", "league")[:3] == ["result_league_Heart_whiff", "result_league_Heart_foul",
                                                   "result_league_Fringe_whiff"]


def test_saved_tables_load_in_cell_order():
    if not (config.SHIFT_MODELS_CELL_RATES_FILE.exists() and config.TAKE_MODEL_RATES_FILE.exists()):
        pytest.skip("1.5c-1/1.5c-2 outputs not built")
    m = load()
    for r in (m.swing_rates, m.result_rates, m.take_rates):
        assert r.shape[0] == N_CELLS and np.allclose(r.sum(axis=1), 1)
    heart = np.arange(N_CELLS) // len(COUNTS) == 0
    assert (m.take_rates[heart, 2] == 0).all() and (m.take_rates[~heart, 2] > 0).all()   # D102
