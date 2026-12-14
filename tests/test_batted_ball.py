"""Tests for buntrl.batted_ball (Test 2 geometry, B3)."""
import numpy as np

from buntrl import config
from buntrl.batted_ball import clipped_angle, lane, pickup_radius, spray_angle

X0, Y0 = config.SPRAY_HOME_X, config.SPRAY_HOME_Y


def test_spray_angle_lines_and_center():
    # Straight away center, the first-base line (+45) and the third-base line (-45) in the hc frame.
    assert np.allclose(spray_angle([X0, X0 + 10, X0 - 10], [Y0 - 10, Y0 - 10, Y0 - 10]), [0.0, 45.0, -45.0])


def test_clipping_lanes_and_radius():
    a = clipped_angle([X0 + 20, X0 - 20], [Y0 - 10, Y0 - 10])     # about +-63 degrees, clipped
    assert np.allclose(a, [45.0, -45.0])
    assert list(lane([-31.0, -30.0, 0.0, 30.0, 31.0])) == ["3b", "middle", "middle", "middle", "1b"]
    assert np.allclose(pickup_radius([X0 + 3], [Y0 - 4]), [5.0])


def test_earlier_counts_exclude_own_row_and_restart_per_batter():
    from buntrl.batted_ball import earlier_counts
    c = earlier_counts([1, 1, 1, 2, 2], [0, 1, -1, 1, 1], 2)
    # Batter 1: nothing, then one 0, then one 0 and one 1 (the third row adds nothing); batter 2 starts again.
    assert np.allclose(c, [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1]])


def test_blended_percentiles_league_when_no_data_and_own_when_k_small():
    from buntrl.batted_ball import blended_percentiles
    edges = np.array([0.0, 0.5, 1.0])
    prior = np.array([0.5, 0.5])                                  # league: uniform on [0, 1]
    q = blended_percentiles([[0, 0], [100, 0]], prior, k=1e-9, edges=edges, quantiles=[0.5])
    assert np.isclose(q[0, 0], 0.5)                               # no earlier balls: the league median
    assert np.isclose(q[1, 0], 0.25)                              # all earlier balls in [0, 0.5): his median 0.25
    q2 = blended_percentiles([[100, 0]], prior, k=100.0, edges=edges, quantiles=[0.5])
    # Blended shares (100 + 100 x 0.5) / 200 = 0.75 and 0.25: the median is 0.5 / 0.75 = 2/3 of the way into [0, 0.5].
    assert np.isclose(q2[0, 0], 0.5 * (0.5 / 0.75))
