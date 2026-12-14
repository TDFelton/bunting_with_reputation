"""Phase 7: backward induction for the playoff series, on a small made-up MDP with the real kernel."""
import itertools

import numpy as np
import pytest

from buntrl import series
from buntrl.dp import HitterMDP


@pytest.fixture
def m():
    rng = np.random.default_rng(3)
    grid = np.round(np.linspace(0, 1, 11), 10)
    R = rng.normal(0, 0.05, (3, 11, 2, 2))
    R[..., 1] += 0.06 - 0.3 * grid[None, :, None]                   # bunting pays at a low belief and costs at a high one
    return HitterMDP(R, np.array([0.5, 0.3, 0.2]), np.clip(0.1 + grid[:, None] * np.array([0.2, 0.4, 0.6]), 0, 1), grid, 0.2,
                     bunt_allowed=np.array([True, True, False]))


def test_value_equals_following_the_plan(m):
    out, d0 = series.solve(m, 6, 1.0), m.start_distribution(0.13)
    assert np.isclose(d0 @ out["W"][6], series.follow(m, out["pi"], d0, 6, 1.0)["runs"], atol=1e-12)
    assert out["pi"][:, 2].sum() == 0                                # no bunt where it is not allowed


def test_last_pa_is_myopic(m):
    assert np.array_equal(series.solve(m, 4, 1.0)["pi"][0], m.myopic())


def test_plan_beats_every_belief_threshold_plan(m):
    out, d0 = series.solve(m, 3, 1.0), m.start_distribution(0.1)
    best = d0 @ out["W"][3]
    for cuts in itertools.product(range(0, 12, 2), repeat=3):        # bunt whenever allowed and k < cut, a cut per PA
        pi = np.stack([np.broadcast_to((np.arange(11) < c)[None, :, None], (3, 11, 2)) * m.allow for c in cuts])
        assert series.follow(m, pi, d0, 3, 1.0)["runs"] <= best + 1e-12
    for pi in (m.never(), m.myopic()):
        assert series.follow(m, pi, d0, 3, 1.0)["runs"] <= best + 1e-12


def test_long_discounted_horizon_reaches_the_stationary_optimum(m):
    m.gamma = 0.9
    out, inf = series.solve(m, 300, 0.9), m.policy_iteration()
    assert np.allclose(out["W"][300], inf["W"], atol=1e-8) and np.array_equal(out["pi"][299], inf["pi"])


def test_window_simulation_matches_when_the_policy_never_bunts(m):
    d0 = m.start_distribution(0.0)
    exact = series.follow(m, m.never(), d0, 5, 1.0)["runs"]           # no bunts in the window: both beliefs stay at 0
    sim = series.simulate_window(m, m.never(), np.zeros(5), 5, seed=0, series=20000, horizon=5)
    assert abs(sim["runs"] - exact) < 4 * sim["runs_se"] and sim["bunts"] == 0


def test_exact_window_value_and_optimality(m):
    out, h0 = series.solve_window(m, 5, 6, 1.0), series.history_code([0, 1, 0, 0, 1])
    exact = series.follow_window(m, 5, lambda h: out["pi"][h - 1], h0, 6, 1.0)
    assert np.isclose(exact["runs"], out["W"][6][h0], atol=1e-12)
    approx = series.solve(m, 6, 1.0)["pi"]                          # the exponential-update plan, played in the true last-5 world
    k = series.window_index(m, 5)
    played = series.follow_window(m, 5, lambda h: approx[h - 1][:, k].transpose(1, 0, 2), h0, 6, 1.0)
    assert played["runs"] <= exact["runs"] + 1e-12


def test_exact_window_matches_simulation(m):
    approx = series.solve(m, 5, 1.0)["pi"]
    k = series.window_index(m, 5)
    last = np.array([0, 1, 0, 0, 1])
    ex = series.follow_window(m, 5, lambda h: approx[h - 1][:, k].transpose(1, 0, 2), series.history_code(last), 5, 1.0)
    sim = series.simulate_window(m, approx, last, 5, seed=1, series=40000, horizon=5)
    assert abs(sim["runs"] - ex["runs"]) < 4 * sim["runs_se"] and abs(sim["bunts"] - ex["bunts"]) < 4 * sim["bunts_se"]
