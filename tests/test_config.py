"""Consistency checks on config.py, so a later edit can't silently break documented facts."""
import math

from buntrl import config


def test_belief_grid_has_101_points():
    # CLAUDE.md: b from 0 to 0.5 in steps of 0.005 = 101 points, 2,424 states with 24 base-outs.
    n_steps = (config.B_MAX - config.B_MIN) / config.B_STEP
    assert math.isclose(n_steps, round(n_steps)), "B_STEP must divide the grid evenly"
    n_points = round(n_steps) + 1
    assert n_points == 101
    assert n_points * config.N_BASE_OUT == 2424


def test_game_type_groups_are_disjoint():
    groups = [set(config.REGULAR_SEASON_TYPES), set(config.POSTSEASON_TYPES),
              set(config.DROPPED_GAME_TYPES)]
    assert sum(len(g) for g in groups) == len(set().union(*groups))


def test_reference_totals_cover_every_season():
    assert set(config.BREF_REGULAR_SEASON_PA) == set(config.SEASONS)
    assert set(config.BREF_SACRIFICE_HITS) == set(config.SEASONS)


def test_rho_half_lives_match_claude_md():
    # Half-life of the belief update b' = (1 - rho) b: the PAs until a bunt's weight halves.
    half_lives = [math.log(0.5) / math.log(1 - rho) for rho in config.RHO_SWEEP]
    assert [round(h) for h in half_lives] == [69, 23, 7]


def test_thin_bunt_states_match_the_counts():
    """D205: the thin-state mask is every non-squeeze base-out state with fewer than BUNT_THIN_MIN real bunt PAs."""
    import pandas as pd
    from buntrl import config
    import pytest
    path = config.PHASE3_RESULTS_DIR / "bunt_counts_by_state.csv"
    if not path.exists():   # GitHub copy: written by the original project's scripts/phase3_bunt_counts.py, not part of this repo
        pytest.skip("bunt counts by state not built")
    t = pd.read_csv(path)
    thin = t[(t["bunt_pas"] < config.BUNT_THIN_MIN) & ~t["state"].isin(config.BUNT_SQUEEZE_STATES)]["state"]
    assert tuple(thin) == config.BUNT_THIN_STATES
