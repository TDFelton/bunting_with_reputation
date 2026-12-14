"""D261: the rolling 2026 inputs of a hitter-block use only his earlier blocks (no look-ahead), and never another hitter's data."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase3_rolling_inputs import earlier_counts, normal_posterior  # noqa: E402

ROWS = pd.DataFrame({"batter": [1, 1, 1, 2, 2], "block": [0, 1, 2, 0, 1]})
ROWS["first_row"] = np.arange(len(ROWS)) - ROWS["block"]


def test_earlier_counts_match_a_direct_count():
    rng = np.random.default_rng(0)
    row, cell = rng.integers(0, len(ROWS), 200), rng.integers(0, 3, 200)
    got = earlier_counts(None, row, ROWS, (3,), (cell,))
    for i, r in ROWS.iterrows():
        earlier = ROWS.index[(ROWS["batter"] == r["batter"]) & (ROWS["block"] < r["block"])]
        assert (got[i] == np.bincount(cell[np.isin(row, earlier)], minlength=3)).all()


def posterior(d):
    x, w = np.polynomial.hermite_e.hermegauss(21)
    hist = pd.DataFrame({"batter": [1, 1], "eta": [0.0, 0.0], "fair": [1, 0]})
    return normal_posterior(SimpleNamespace(x=x, lw=np.log(w / w.sum())), d, ROWS, hist, mu=0.2, tau=0.7)


def test_bunt_skill_ignores_the_block_itself_and_later_ones():
    d = pd.DataFrame({"row": [0, 1, 1, 2, 3, 4], "eta": 0.0, "fair": [1, 0, 1, 1, 0, 1]})
    flipped = d.assign(fair=np.where(d["row"] == 1, 1, d["fair"]))          # hitter 1's block 1: both bunts fair
    a, b = posterior(d), posterior(flipped)
    assert np.allclose(a[[0, 1, 3, 4]], b[[0, 1, 3, 4]])                                     # nothing before or beside block 2 moves
    assert b[2] > a[2]
    assert np.isclose(a[3], 0.2) and a[4] < a[3]                                             # no earlier bunts: the prior mean; then one failure
