"""D261 (Thomas): the final 2026 test. Each hitter's MDP is rebuilt and re-solved every 10 of his PAs with the rolling inputs
(scripts/phase3_rolling_inputs.py), and his next PAs are scored with the model as it stood before them.

Per hitter-block, for full credit (the final model) and own record:
  rewards      the exact expected RE24 at ROLLING_B_NODES values of b_f, then a cubic spline in sqrt(b_f) onto the 101-point grid
               (against the saved exact tables its largest error is below 1e-5 runs; checked by the summary)
  solve        the capped optimum (both rates, dp.constrained_optimum_both) from his current b_f, and the capped myopic rule
  saved        the recommended long-run bunt rate, the planning value, and for each real PA of the block (the gate's filters) the model's
               swing and bunt values and what the policy says
Writes one file per hitter to data/derived/mdp_partial/rolling_2026/ (--resume skips finished ones); then --summary writes
results/phase3/rolling_test.json, rolling_test_hitters.csv and rolling_test_blocks.csv.
Usage: python scripts/phase3_rolling_test.py --part i/n   (named hitters first), then --summary
"""
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import bunt_model, bunts, config, mdp  # noqa: E402
from buntrl.data import BASE_OUT_STATES, PA_KEY  # noqa: E402
from buntrl.dp import HitterMDP, constrained_optimum_both  # noqa: E402
from buntrl.opponent import load  # noqa: E402
from buntrl.pa_chain import SimModels  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase3_final_hitters import named  # noqa: E402
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402
from phase3_solve import SCALE, season_cap  # noqa: E402
from phase3_version_compare import clustered_mean, real_pas  # noqa: E402

VERSIONS = {"full": "depth35_full_pl200", "own": "depth35_skill_pl200"}
PART = config.MDP_PARTIAL_DIR / "rolling_2026"
NODES = list(config.ROLLING_B_NODES)


def cached_situation(original):
    """bunts.situation of one base-out label, remembered: the same answers, without rebuilding a pandas Series each call."""
    one = functools.lru_cache(None)(lambda s: original([s]))
    return lambda b: one(b[0]) if isinstance(b, list) and len(b) == 1 else original(b)


def to_grid(r: np.ndarray, g: np.ndarray) -> np.ndarray:
    """(24, nodes, 2, A) -> (24, 101, 2, A)."""
    return CubicSpline(np.sqrt(g[NODES]), r, axis=1)(np.sqrt(g))


def main(part: list[int]) -> None:
    keep_awake()
    PART.mkdir(parents=True, exist_ok=True)
    sit_fn = cached_situation(bunts.situation)
    bunts.situation = bunt_model.situation = sit_fn
    hit = {t: pd.read_parquet(config.MDP_HITTERS_FILE[v]).set_index("batter") for t, v in VERSIONS.items()}
    roll = pd.read_parquet(config.ROLLING_INPUTS_FILE)
    pas = real_pas(set(hit["full"].index), config.belief_window(VERSIONS["full"])).merge(
        pd.read_parquet(config.ROLLING_BLOCKS_FILE).drop(columns="batter"), on=PA_KEY, how="left", validate="1:1")
    assert pas["block"].notna().all()
    sit, hands = mdp.slot_situations(config.MDP_SEASON)
    q = pd.read_csv(config.BASE_OUT_BY_SLOT_FILE).set_index("lineup_slot")
    cap, g = season_cap(config.MDP_SEASON)["cap"], mdp.b_grid()
    allowed = np.array([s not in config.no_bunt_states(VERSIONS["full"] + "_no3") for s in BASE_OUT_STATES])
    sims = {}
    for t, v in VERSIONS.items():
        p = config.MDP_VERSION_PIECES[v]
        sims[t] = SimModels.load(zone_mix_file=getattr(config, p["zone"]), bunt_success=p["bunt_success"], bunt_speed=p.get("bunt_speed", False),
                                 bunt_safe_pooled=p["bunt_safe_pooled"], power_lineup=True)
    pc = config.MDP_VERSION_PIECES[VERSIONS["full"]]
    assert all(pc[k] == config.MDP_VERSION_PIECES[VERSIONS["own"]][k] for k in ("zone", "alignment"))
    zm, draw, rho = load(getattr(config, pc["zone"])), load(getattr(config, pc["alignment"])), mdp_rho_f(VERSIONS["full"])
    first = [b for b in named() if b in hit["full"].index]
    order = first + [b for b in hit["full"].index if b not in set(first)]
    mdp.b_grid = lambda: g[NODES]                                 # mdp.rewards then builds only the node rows
    for b in order[part[0]::part[1]]:
        f = PART / f"{b}.pkl"
        if f.exists():
            continue
        t0, rows, scored, hand = time.perf_counter(), [], [], hands[hands["batter"] == b]
        mine = pas[pas["batter"] == b]
        for _, x in roll[roll["batter"] == b].iterrows():
            base = dict(hit["full"].loc[b].to_dict(), batter=b, **{c: x[c] for c in ("xwoba", "theta_swing", "theta_result", "theta_fair", "barrel")})
            mdp.b_grid = lambda: g
            zone = mdp.zone_by_b_f(zm, base, sit[base["slot"]], hand, config.MDP_SEASON)
            ps = mdp.p_strategic_by_state(draw, base, sit[base["slot"]], hand, config.MDP_SEASON)
            mdp.b_grid = lambda: g[NODES]
            z, now = zone[NODES], mine[mine["block"] == x["block"]]
            s = pd.Categorical(now["base_out"], BASE_OUT_STATES).codes
            k = np.clip(np.rint((now["b_f"].to_numpy() - g[0]) / config.B_STEP).astype(int), 0, len(g) - 1)
            al = (now["alignment"] == "Strategic").to_numpy(int)
            row, pa_out = {"batter": b, "block": int(x["block"]), "pas": int(x["pas"]), "xwoba": x["xwoba"], "b_f": x["b_f"]}, now[PA_KEY].copy()
            swing = None
            for t, sim in sims.items():
                hd = dict(base, theta_safe=float(x["theta_safe"])) if t == "own" else base
                r = mdp.rewards(sim.for_hitter(hd), hd, z, actions=(0, 1) if swing is None else (1,))
                if swing is None:
                    swing = r[..., 0]
                r[..., 0] = swing
                R = to_grid(r, g)
                m = HitterMDP(R, q.loc[base["slot"]].to_numpy(float), ps, g, rho, bunt_allowed=allowed)
                d0 = m.start_distribution(x["b_f"])
                c, my = constrained_optimum_both(m, d0, cap), constrained_optimum_both(m, d0, cap, planner="myopic")
                row.update({f"rate_{t}": c["rates_mix"]["long_run"], f"cap_{t}": bool(c["binding"]), f"myopic_rate_{t}": my["rates_mix"]["long_run"],
                            f"planning_{t}": (c["v_mix"] - my["v_mix"]) * SCALE})
                pa_out[f"swing_{t}"], pa_out[f"bunt_{t}"] = R[s, k, al, 0], R[s, k, al, 1]
                pa_out[f"says_{t}"] = c["pi"][s, k, al].astype(int)
            rows.append(row)
            scored.append(pa_out)
        tmp = f.with_suffix(".tmp")
        pd.to_pickle({"blocks": pd.DataFrame(rows), "pas": pd.concat(scored)}, tmp)
        tmp.replace(f)
        log(f"{b}: {len(rows)} blocks, {time.perf_counter() - t0:.0f} s")


def score(p: pd.DataFrame, tag: str) -> dict:
    """The gate's checks on real PAs: p has batter, pa_run_value, bunt_attempt, swing_, bunt_, says_<tag>."""
    did = p["bunt_attempt"].to_numpy(int)
    edge = p[f"bunt_{tag}"] - p[f"swing_{tag}"]
    res = p["pa_run_value"] - np.where(did == 1, p[f"bunt_{tag}"], p[f"swing_{tag}"])
    sw = p[did == 0].assign(res=res[did == 0])
    h = sw.groupby("batter").agg(n=("res", "size"), actual=("pa_run_value", "mean"), model=(f"swing_{tag}", "mean"))
    w = h["n"] / h["n"].sum()
    cov = lambda a, b: float((w * (a - (w * a).sum()) * (b - (w * b).sum())).sum())
    out = {"swings": clustered_mean(sw["res"], sw["batter"]),
           "swing_squared_error": float((sw["res"] ** 2).mean()),
           "hitter_weighted_correlation": cov(h["actual"], h["model"]) / np.sqrt(cov(h["actual"], h["actual"]) * cov(h["model"], h["model"])),
           "bunts": clustered_mean(res[did == 1], p.loc[did == 1, "batter"]), "share_pas_advised_bunt": float((p[f"says_{tag}"] == 1).mean()),
           "share_followed": float((p[f"says_{tag}"] == did).mean())}
    for a, an in ((1, "bunt"), (0, "swing")):
        for d, dn in ((1, "bunt"), (0, "swing")):
            c = (p[f"says_{tag}"] == a).to_numpy() & (did == d)
            out[f"says_{an}_did_{dn}"] = clustered_mean(res[c], p.loc[c, "batter"])
    c = (p[f"says_{tag}"] == 1).to_numpy()
    out["claimed_edge_where_advised"] = clustered_mean(edge[c], p.loc[c, "batter"])
    return out


def summary() -> None:
    hit = {t: pd.read_parquet(config.MDP_HITTERS_FILE[v]) for t, v in VERSIONS.items()}
    d = {b: pd.read_pickle(PART / f"{b}.pkl") for b in hit["full"]["batter"]}
    bl, pr = pd.concat([x["blocks"] for x in d.values()], ignore_index=True), pd.concat([x["pas"] for x in d.values()], ignore_index=True)
    real = real_pas(set(hit["full"]["batter"]), config.belief_window(VERSIONS["full"]))
    p = real.merge(pr, on=PA_KEY, how="left", validate="1:1")
    assert p["swing_full"].notna().all() and len(p) == len(real)
    idx = p["batter"].map({b: j for j, b in enumerate(hit["full"]["batter"])}).to_numpy()
    s, out = pd.Categorical(p["base_out"], BASE_OUT_STATES).codes, {"decision": "D261", "hitters": len(d), "hitter_blocks": len(bl), "pas": len(p)}
    names = hit["full"].set_index("batter")["name"]
    H = bl.groupby("batter").agg(blocks=("block", "size"), pas=("pas", "sum"), xwoba_first=("xwoba", "first"), xwoba_last=("xwoba", "last"))
    for t, v in VERSIONS.items():
        inp, pol = np.load(config.MDP_INPUTS_FILE[v]), np.load(config.version_file(config.POLICIES_NPZ, v + "_no3"))
        saved = pd.read_csv(config.version_file(config.POLICIES_CSV, v + "_no3")).set_index("batter")
        g, R = inp["b_grid"], inp["rewards"]
        k = np.clip(np.rint((p["b_f"].to_numpy() - g[0]) / config.B_STEP).astype(int), 0, len(g) - 1)
        al = (p["alignment"] == "Strategic").to_numpy(int)
        x = R[idx, s, k, al]
        fixed = p.assign(**{f"swing_{t}": x[:, 0], f"bunt_{t}": x[:, 1], f"says_{t}": pol["pi"][idx, s, k, al].astype(int)})
        err = np.abs(CubicSpline(np.sqrt(g[NODES]), R[:, :, NODES], axis=2)(np.sqrt(g)) - R).max()
        b0 = bl[bl["block"] == 0].set_index("batter")
        same = hit[t].set_index("batter")["shift_source"].eq("2023_25").reindex(b0.index)
        out[t] = {"rolling": score(p, t), "entering_2026": score(fixed, t), "spline_max_error_runs": float(err),
                  "block0_rate_vs_saved_max_abs_difference": float((b0[f"rate_{t}"] - saved["cap_mix_long_run_bunt_rate"].reindex(b0.index))[same].abs().max())}
        gain = (p["pa_run_value"] - fixed[f"swing_{t}"]) ** 2 - (p["pa_run_value"] - p[f"swing_{t}"]) ** 2
        sw = p["bunt_attempt"] == 0
        out[t]["swing_squared_error_gain_of_rolling"] = clustered_mean(gain[sw], p.loc[sw, "batter"])
        block = p[PA_KEY].merge(pd.read_parquet(config.ROLLING_BLOCKS_FILE), on=PA_KEY, how="left", validate="1:1")["block"].to_numpy()
        out[t]["gain_of_rolling_by_stage"] = {}             # by how many of his own 2026 PAs came before (blocks of ROLLING_BLOCK_PAS)
        for lo, hi in ((0, 10), (10, 20), (20, 30), (30, np.inf)):
            c = sw.to_numpy() & (block >= lo) & (block < hi)
            out[t]["gain_of_rolling_by_stage"][f"from_pa_{lo * config.ROLLING_BLOCK_PAS}"] = clustered_mean(gain[c], p.loc[c, "batter"])
        # the bunt edge real bunts showed where the policy said bunt: claimed edge + bunt residual - swing residual (an association)
        o = out[t]["rolling"]
        both = p[(p[f"says_{t}"] == 1) & (p["bunt_attempt"] == 1)]
        out[t]["advised_real_bunts_claimed_edge"] = clustered_mean(both[f"bunt_{t}"] - both[f"swing_{t}"], both["batter"])
        out[t]["advised_realized_edge"] = {
            "mean": out[t]["advised_real_bunts_claimed_edge"]["mean"] + o["says_bunt_did_bunt"]["mean"] - o["says_bunt_did_swing"]["mean"],
            "se_residuals": float(np.hypot(o["says_bunt_did_bunt"]["se"], o["says_bunt_did_swing"]["se"]))}
        w = bl.assign(x=bl[f"rate_{t}"] * bl["pas"], y=bl[f"planning_{t}"] * bl["pas"]).groupby("batter")[["x", "y"]].sum().div(H["pas"], axis=0)
        r = bl.groupby("batter")[f"rate_{t}"]
        H[f"entering_{t}"], H[f"mean_{t}"], H[f"low_{t}"], H[f"high_{t}"], H[f"last_{t}"] = saved["cap_mix_long_run_bunt_rate"], w["x"], r.min(), r.max(), r.last()
        H[f"planning_mean_{t}"], H[f"share_blocks_capped_{t}"] = w["y"], bl.groupby("batter")[f"cap_{t}"].mean()
        H["real_2026"] = saved["actual_bunt_rate_2026"]
        reg = H[H["pas"] >= 200]
        out[t]["rates"] = {"mean_rolling": float(H[f"mean_{t}"].mean()), "mean_entering": float(H[f"entering_{t}"].mean()),
                           "median_planning_rolling": float(H[f"planning_mean_{t}"].median()), "ever_capped": int((H[f"share_blocks_capped_{t}"] > 0).sum()),
                           "regulars": len(reg), "regulars_mean_rolling": float(reg[f"mean_{t}"].mean()), "regulars_mean_real": float(reg["real_2026"].mean()),
                           "spearman_rolling": float(reg[f"mean_{t}"].corr(reg["real_2026"], method="spearman")),
                           "spearman_entering": float(reg[f"entering_{t}"].corr(reg["real_2026"], method="spearman")),
                           "median_within_hitter_range": float((reg[f"high_{t}"] - reg[f"low_{t}"]).median())}
    H.insert(0, "name", names)
    H["named"] = H.index.isin(list(named()))
    H.to_csv(config.PHASE3_RESULTS_DIR / "rolling_test_hitters.csv", encoding="utf-8-sig")
    bl.to_csv(config.PHASE3_RESULTS_DIR / "rolling_test_blocks.csv", index=False)
    (config.PHASE3_RESULTS_DIR / "rolling_test.json").write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out)))
    pd.set_option("display.width", 260)
    print(H[H["named"]][["name", "pas", "real_2026", "xwoba_first", "xwoba_last"] + [f"{c}_{t}" for t in VERSIONS for c in ("entering", "mean", "low", "high", "last")]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        main([int(x) for x in sys.argv[sys.argv.index("--part") + 1].split("/")] if "--part" in sys.argv else [0, 1])
