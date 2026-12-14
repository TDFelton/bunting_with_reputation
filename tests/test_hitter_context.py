"""D255: power and lineup context. One hitter's models change the ball-in-play mix and the run values, and nothing else."""
import numpy as np
import pandas as pd
import pytest

from buntrl import config
from buntrl.data import BASE_OUT_STATES
from buntrl.mdp import b_grid
from buntrl.pa_chain import BIP0, BUNT0, SimModels, ending_values

pytestmark = pytest.mark.skipif(not config.POWER_LINEUP_PKL.exists(), reason="power and lineup pieces not fitted")
V = "depth35_full_pl"


@pytest.fixture(scope="module")
def sim():
    p = config.MDP_VERSION_PIECES[V]
    return SimModels.load(zone_mix_file=getattr(config, p["zone"]), bunt_safe_pooled=p["bunt_safe_pooled"], power_lineup=True)


def _hitter(sim, barrel, lineup):
    return {"barrel": barrel, "lineup_xwoba": sim.context["mean"] if lineup is None else lineup}


def test_without_context_every_hitter_shares_the_models():
    p = config.MDP_VERSION_PIECES["depth35_full"]
    plain = SimModels.load(zone_mix_file=getattr(config, p["zone"]), bunt_safe_pooled=p["bunt_safe_pooled"])
    assert plain.for_hitter({}) is plain


def test_average_lineup_keeps_the_league_run_values(sim):
    h = sim.for_hitter(_hitter(sim, 0.07, None))
    assert np.allclose(h.re24, sim.re24)
    assert all(abs(h.bip_values[k] - v) < 1e-12 for k, v in sim.bip_values.items())


def test_better_hitters_behind_make_reaching_base_worth_more(sim):
    lo, hi = (sim.for_hitter(_hitter(sim, 0.07, x)) for x in (0.29, 0.35))
    gain = [h.re24["1__ 0"] - h.re24["___ 1"] for h in (lo, hi)]
    assert gain[1] > gain[0]


def test_more_barrels_mean_more_home_runs(sim):
    rows = pd.DataFrame({"base_out_bip": ["___ 0"], "zone": ["Heart"], "alignment": ["Normal"], "speed": [28.0], "xwoba": [0.330]})
    from buntrl.bip import BIP_CLASSES
    j = BIP_CLASSES.index("home_run")
    weak, strong = (sim.for_hitter(_hitter(sim, b, None)).bip.predict_proba(rows) for b in (0.03, 0.15))
    assert strong[0, j] > weak[0, j]
    assert np.allclose([weak.sum(), strong.sum()], 1.0)


def test_sampled_run_values_average_to_the_ending_values(sim):
    """The learners draw from bip_rows / bunt_rows; DP uses bip_values / bunt_values. They must describe the same hitter."""
    h = sim.for_hitter(_hitter(sim, 0.12, 0.35))
    for state in ("___ 0", "12_ 0", "1__ 2"):
        v = ending_values(state, h.re24, h.bip_values, h.bunt_values)
        for e in range(BIP0, len(v)):
            from buntrl.bip import BIP_CLASSES
            from buntrl.bunts import BUNT_CLASSES
            rows, c = (h.bip_rows, BIP_CLASSES[e - BIP0]) if e < BUNT0 else (h.bunt_rows, BUNT_CLASSES[e - BUNT0])
            if (state, c) in rows:
                x, p = rows[(state, c)]
                assert abs(float(np.dot(x, p)) - h.re24[state] - v[e]) < 1e-9


def test_rewards_equal_the_tested_prototype(sim):
    """The core code must give the rewards of the prototype the decision was based on (scripts/phase3_power_lineup.py, 'both')."""
    f = config.MDP_PARTIAL_DIR / "power_lineup" / "677951.npz"                       # Bobby Witt Jr.
    if not f.exists():
        pytest.skip("prototype rewards not here")
    from buntrl.hitter_context import add_columns
    hh = add_columns(pd.read_parquet(config.MDP_HITTERS_FILE["depth35_full"]), sim.context)
    i = hh.index[hh["batter"] == 677951][0]
    x, zone, old = hh.loc[i], np.load(config.MDP_INPUTS_FILE["depth35_full"])["zone"][i], np.load(f)["both"]
    cells = [("___ 0", 0, "Normal", a) for a in (0, 1)] + [("12_ 0", 12, "Strategic", a) for a in (0, 1)] + [("1__ 2", 30, "Normal", 1)]
    d = pd.DataFrame([dict(state=s, f=f_, action=("swing", "bunt")[a], b=0.0, speed=x["speed"], xwoba=x["xwoba"], b_f=b_grid()[k], theta_fair=x["theta_fair"],
                           theta_swing=x["theta_swing"], theta_result=x["theta_result"]) for s, k, f_, a in cells])
    r = sim.for_hitter(x).solve_many(d, zone=zone[[k for _, k, _, _ in cells]])["expected_re24"]
    want = [old[BASE_OUT_STATES.index(s), k, ("Normal", "Strategic").index(f_), a] for s, k, f_, a in cells]
    assert np.allclose(r, want, atol=1e-9)


def test_own_depth_moves_in_and_back_and_equals_the_prototype():
    """D253: the third baseman moves in as the hitter bunts more and back as he bunts less; bunt rewards equal the tested prototype's."""
    from buntrl.bunt_model import third_base_depth
    from buntrl.hitter_context import add_columns, load_pieces
    if not config.BUNT_WEAK_FULL_SAFE_JSON.exists():
        pytest.skip("weaker reaction not fitted")
    p = config.MDP_VERSION_PIECES["depth35_full_plw"]
    s = SimModels.load(zone_mix_file=getattr(config, p["zone"]), bunt_safe_pooled=p["bunt_safe_pooled"], power_lineup=True)
    dep = s.bunt_safe_pooled["depth"]
    with pytest.raises(ValueError):
        third_base_depth("___ 0", 28.0, 0.32, 0.05, dep)
    d = [third_base_depth("___ 0", 28.0, 0.32, b, dict(dep, s=0.2, u=0.0)) for b in (0.0, 0.04, 0.15)]
    assert d[0] > d[1] > d[2]                                                      # feet: larger = deeper
    f = config.MDP_PARTIAL_DIR / "weak_reaction" / "802415.npz"                    # Chandler Simpson
    if not f.exists():
        pytest.skip("prototype rewards not here")
    hh = add_columns(pd.read_parquet(config.MDP_HITTERS_FILE["depth35_full"]), load_pieces())
    i = hh.index[hh["batter"] == 802415][0]
    own = pd.read_csv(config.DEPTH_OWN_CSV).set_index("batter").loc[802415]
    x = dict(hh.loc[i], depth_s=own["depth_s"], depth_u=own["depth_u"])
    zone, old = np.load(config.MDP_INPUTS_FILE["depth35_full"])["zone"][i], np.load(f)["weak_both"]
    cells = [("___ 0", 0, "Normal"), ("___ 0", 30, "Normal"), ("12_ 0", 12, "Strategic"), ("1__ 2", 60, "Normal")]
    t = pd.DataFrame([dict(state=st, f=a, action="bunt", b=0.0, speed=x["speed"], xwoba=x["xwoba"], b_f=b_grid()[k], theta_fair=x["theta_fair"],
                           theta_swing=x["theta_swing"], theta_result=x["theta_result"]) for st, k, a in cells])
    r = s.for_hitter(x).solve_many(t, zone=zone[[k for _, k, _ in cells]])["expected_re24"]
    assert np.allclose(r, [old[BASE_OUT_STATES.index(st), k, ("Normal", "Strategic").index(a)] for st, k, a in cells], atol=1e-9)
