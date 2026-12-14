"""Phase 8 (D268, item 3): advice for made-up hitters on a grid of sprint speed x xwOBA, in the final model (full credit; own record beside it).

Each grid hitter is built the way the model builds a hitter it has no pitches for:
  swing shifts   the similar-hitters prior mean at his speed and xwOBA (as for hitters new in 2026, D261)
  bunt skill     the league mean (theta_fair = mu); own record's safe skill 0 (no record)
  barrel rate    the 612 hitters' least-squares line of barrel rate on xwOBA, at his xwOBA
  lineup         the league mean of the 3 hitters behind him; lineup slot MAP_SLOT; the 2026 league batter-hand x pitcher-hand mix
  b_f at start   b0, the league bunt rate
Then the same MDP and solve as the final model (cap on both rates, no bunt with third occupied, 200-PA memory). Rewards are exact at
ROLLING_B_NODES and filled in by a spline in sqrt(b_f) (D261).
Writes results/phase8/map.csv and map.json. Usage: python scripts/phase8_map.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import bunt_model, bunts, config, hitter_context, mdp  # noqa: E402
from buntrl.batter_shifts import design, similar_prior_means  # noqa: E402
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from buntrl.dp import HitterMDP, constrained_optimum_both  # noqa: E402
from buntrl.opponent import load as load_model  # noqa: E402
from buntrl.pa_chain import SimModels  # noqa: E402
from buntrl.pitch_models import COUNTS, N_CELLS  # noqa: E402
from phase1_batter_shifts import MODELS, batter_features, jsonable, load, log, model_inputs  # noqa: E402
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402
from phase3_rolling_test import cached_situation  # noqa: E402
from phase3_solve import SCALE, season_cap  # noqa: E402

VERSIONS = {"full": "depth35_full_pl200", "own": "depth35_skill_pl200"}
NODES = list(config.ROLLING_B_NODES)


def grid_hitters() -> pd.DataFrame:
    g = pd.DataFrame([(s, x) for s in config.MAP_SPEEDS for x in config.MAP_XWOBAS], columns=["speed", "xwoba"])
    fits = json.loads(config.SHIFT_MODELS_FILE.read_text())
    p = load(False)
    p["test"] = False
    feats, scale = batter_features(p)
    z = np.stack([(g[f] - scale["mean"][f]) / scale["sd"][f] for f in ("speed", "xwoba")], axis=1)
    train = p.groupby("batter").size()
    for name in MODELS:
        m, mf = model_inputs(name, p, feats, train), fits["models"][name]
        a = design(np.arange(N_CELLS) // len(COUNTS), len(config.ZONES), m.j)
        league, sim = mf["fits"]["league"], mf["fits"]["similar"]
        mean = similar_prior_means(z, m.f_tr, m.counts, m.eta, a, mf["k"], np.array(league["mu"]), np.array(league["cov"]),
                                   mu=np.array(sim["mu"]), beta=sim["beta"])
        g[f"theta_{name}"] = list(mean)
    h = pd.read_parquet(config.MDP_HITTERS_FILE[VERSIONS["full"]])
    slope, icept = np.polyfit(h["xwoba"], h["barrel"], 1)
    ctx = hitter_context.load_pieces()
    hb = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(hb.loc[hb["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    g = g.assign(batter=-1 - np.arange(len(g)), name=[f"speed {s:.0f}, xwOBA {x:.3f}" for s, x in zip(g["speed"], g["xwoba"])],
                 slot=config.MAP_SLOT, barrel=np.clip(icept + slope * g["xwoba"], 0, None), lineup_xwoba=ctx["mean"], b0=b0, b_s=b0, b_f_start=b0,
                 theta_fair=float(json.loads(config.BUNT_SKILL_JSON.read_text())["mu"]), theta_safe=0.0)
    return g, {"barrel_line": {"slope": slope, "intercept": icept}, "b0": b0}


def main() -> None:
    config.PHASE8_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bunts.situation = bunt_model.situation = cached_situation(bunts.situation)
    H, info = grid_hitters()
    sit, hands = mdp.slot_situations(config.MDP_SEASON)
    hand = hands.groupby(["stand", "p_throws"])["w"].sum().reset_index()                  # the league's 2026 hand mix
    q = pd.read_csv(config.BASE_OUT_BY_SLOT_FILE).set_index("lineup_slot").loc[config.MAP_SLOT].to_numpy(float)
    p = config.MDP_VERSION_PIECES[VERSIONS["full"]]
    zm, draw = load_model(getattr(config, p["zone"])), load_model(getattr(config, p["alignment"]))
    sims = {t: SimModels.load(zone_mix_file=getattr(config, config.MDP_VERSION_PIECES[v]["zone"]), bunt_success=p["bunt_success"],
                              bunt_speed=p.get("bunt_speed", False), bunt_safe_pooled=config.MDP_VERSION_PIECES[v]["bunt_safe_pooled"], power_lineup=True)
            for t, v in VERSIONS.items()}
    allowed = np.array([s not in config.no_bunt_states(VERSIONS["full"] + "_no3") for s in BASE_OUT_STATES])
    cap, g, rho = season_cap(config.MDP_SEASON)["cap"], mdp.b_grid(), mdp_rho_f(VERSIONS["full"])
    rows = []
    for _, h in H.iterrows():
        hd = h.to_dict()
        zone = mdp.zone_by_b_f(zm, hd, sit[config.MAP_SLOT], hand, config.MDP_SEASON)
        ps = mdp.p_strategic_by_state(draw, hd, sit[config.MAP_SLOT], hand, config.MDP_SEASON)
        mdp.b_grid = lambda: g[NODES]
        sw = None
        for t, sim in sims.items():
            d = hd if t == "own" else {k: v for k, v in hd.items() if k != "theta_safe"}
            r = mdp.rewards(sim.for_hitter(d), d, zone[NODES], actions=(0, 1) if sw is None else (1,))
            sw = r[..., 0] if sw is None else sw
            r[..., 0] = sw
            R = CubicSpline(np.sqrt(g[NODES]), r, axis=1)(np.sqrt(g))
            mdp.b_grid, keep = (lambda: g), mdp.b_grid
            m = HitterMDP(R, q, ps, g, rho, bunt_allowed=allowed)
            d0 = m.start_distribution(hd["b_f_start"])
            c, my = constrained_optimum_both(m, d0, cap), constrained_optimum_both(m, d0, cap, planner="myopic")
            never = float(d0 @ m.evaluate(m.never())["W"])
            rows.append({"speed": h["speed"], "xwoba": h["xwoba"], "barrel": h["barrel"], "version": t, "rate": c["rates_mix"]["long_run"],
                         "free_rate": c["unconstrained_rates"]["long_run"], "cap_binding": bool(c["binding"]), "myopic_rate": my["rates_mix"]["long_run"],
                         "gain_vs_never": (c["v_mix"] - never) * SCALE, "planning_value": (c["v_mix"] - my["v_mix"]) * SCALE})
            mdp.b_grid = keep
        mdp.b_grid = lambda: g
        log(f"{h['name']}: full {rows[-2]['rate']:.3f}, own {rows[-1]['rate']:.3f}")
    r = pd.DataFrame(rows)
    r.to_csv(config.PHASE8_RESULTS_DIR / "map.csv", index=False)
    (config.PHASE8_RESULTS_DIR / "map.json").write_text(json.dumps(jsonable({"decision": "D268", "slot": config.MAP_SLOT, **info,
                                                                            "points": len(H)}), indent=1))
    for t in VERSIONS:
        print(t)
        print(r[r["version"] == t].pivot(index="speed", columns="xwoba", values="rate").round(3).to_string())
        print(r[r["version"] == t].pivot(index="speed", columns="xwoba", values="planning_value").round(2).to_string())


if __name__ == "__main__":
    main()
