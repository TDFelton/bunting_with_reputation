"""Phase 8 helpers: rank stability of the sensitivity scenarios."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase8_players import rank_stability  # noqa: E402


def test_rank_stability_identical_and_reversed():
    base = [0.10, 0.08, 0.05, 0.02, 0.0]
    t = pd.DataFrame({"rate_full": base, "rate_full_same": base, "rate_full_rev": base[::-1],
                      "rate_own": base, "rate_own_cut": [0.05, 0.03, 0.0, 0.0, 0.0]})
    r = rank_stability(t, top=2)
    assert r["rate_full_same"]["spearman_with_approved"] == pytest.approx(1.0)
    assert r["rate_full_rev"]["spearman_with_approved"] == pytest.approx(-1.0)
    assert r["rate_own_cut"]["still_bunting"] == 2
    assert r["rate_own_cut"]["share_of_them_in_approved_top_2"] == pytest.approx(1.0)   # the two still bunting were the top two
