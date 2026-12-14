"""Tests for the attack-zone helpers in buntrl.data (they test the code, not Savant's data)."""
import numpy as np
import pytest

from buntrl import config
from buntrl.data import attack_zone_pct, attack_zone_search_path, zone_from_pct

# A batter whose zone runs from 1.5 to 3.5 ft: center 2.5 ft, half-height 1 ft.
TOP, BOT = 3.5, 1.5


def test_zone_codes_match_savant_legend():
    # Legend: 1-9 Heart, 11-19 Shadow, 21-29 Chase, 31-39 Waste; no x5 code in the rings.
    codes = config.ATTACK_ZONE_CODES
    assert list(codes) == ["Heart", "Shadow", "Chase", "Waste"]
    assert codes["Heart"] == tuple(range(1, 10))
    for ring, zone in ((1, "Shadow"), (2, "Chase"), (3, "Waste")):
        assert codes[zone] == tuple(10 * ring + k for k in (1, 2, 3, 4, 6, 7, 8, 9))
    assert config.ZONE_NAME["Shadow"] == "Fringe"


def test_search_path_encodes_zone_and_dates():
    path = attack_zone_search_path("Chase", "2025-06-15", "2025-06-21")
    assert "hfNewZones=21%7C22%7C23%7C24%7C26%7C27%7C28%7C29%7C&" in path
    assert "hfGT=R%7CPO%7C&" in path
    assert "game_date_gt=2025-06-15&game_date_lt=2025-06-21&" in path
    assert path.startswith("/statcast_search/csv?") and "type=details" in path


def test_pct_is_zero_at_center_and_100_on_the_border():
    half_width_bare = config.PLATE_WIDTH_IN / 24          # 8.5 in, in feet
    r = config.BALL_DIAMETER_IN / 2 / 12
    assert attack_zone_pct(0.0, 2.5, TOP, BOT, 0.0) == pytest.approx(0.0)
    assert attack_zone_pct(half_width_bare, 2.5, TOP, BOT, 0.0) == pytest.approx(100.0)
    assert attack_zone_pct(-(half_width_bare + r), 2.5, TOP, BOT, config.BALL_DIAMETER_IN / 2) == pytest.approx(100.0)
    assert attack_zone_pct(0.0, TOP + r, TOP, BOT, config.BALL_DIAMETER_IN / 2) == pytest.approx(100.0)
    assert attack_zone_pct(0.0, BOT, TOP, BOT, 0.0) == pytest.approx(100.0)


def test_pct_takes_the_larger_of_the_two_directions():
    # 50% of the way out side to side, 80% of the way up: the pitch counts as 80%.
    x = 0.5 * config.PLATE_WIDTH_IN / 24
    assert attack_zone_pct(x, 2.5 + 0.8, TOP, BOT, 0.0) == pytest.approx(80.0)


def test_zone_from_pct_uses_tangos_boundaries():
    pct = np.array([0, 66.0, 200 / 3, 67.0, 100, 133.0, 134.0, 200.0, 201.0, np.nan])
    assert zone_from_pct(pct).tolist() == ["Heart", "Heart", "Heart", "Shadow", "Shadow", "Shadow",
                                           "Chase", "Chase", "Waste", None]
