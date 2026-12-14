"""Phase 7 (D263-D264): the 28-PA playoff series for the 30 named hitters, at each opponent memory, solved by backward induction.

Per hitter, memory N and version (full credit; own record):
  hitter     as at the end of the 2026 regular season: the rolling test's last block (xwOBA, swing shifts, bunt skill, barrel; at most his last
             10 PAs missing), sprint speed entering 2026, real last-N-PA bunt share as the starting b_f. Own record adds his 2023-26 safe record
  pieces     regular-season fits at memory N (phase7_window_fits.py), with the alignment, overall pitch mix and swing level moved toward the
             postseason (phase7_postseason_fits.py). The swing constant is the total shift minus what the new pitch mix already explains,
             averaged over the 30 hitters, so the mix is not counted twice
  series     28 PAs, no discounting, no bunt cap, no bunt with third occupied; base-out drawn from his lineup slot's 2026 mix
Plans compared, all scored in the same series: optimal (knows the series ends), season plan (the best stationary plan of a series that never
ends, gamma 0.999, no cap), myopic (bunt iff it pays now), never bunt.
"blend" (main, D265): the postseason level shift applies to swings and bunts alike, so it lowers every PA's value and changes no choice.
Sensitivity: "swings_only" lowers swings but not bunts; "regular" uses regular-season pieces only.
Memories 5 and 10 (D267): solved exactly with the last N actions in the state (series.solve_window); every plan is scored in that true last-N world, and the approximate (b' = b + (1[bunt] - b) / N) results are kept beside them.
Writes results/phase7/series.csv, series_by_pa.csv, series.json and data/derived/series_policies.npz.
Usage: python scripts/phase7_series.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_corner_depth as cd  # noqa: E402
from buntrl import bunt_model, bunts, config, mdp, series  # noqa: E402
from buntrl.bunt_model import third_base_depth  # noqa: E402
from buntrl.bunts import bunt_class  # noqa: E402
from buntrl.data import BASE_OUT_STATES, PA_KEY  # noqa: E402
from buntrl.dp import HitterMDP  # noqa: E402
from buntrl.opponent import load  # noqa: E402
from buntrl.pa_chain import SimModels  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase3_bunt_skill import Skill  # noqa: E402
from phase3_final_hitters import named  # noqa: E402
from phase3_rolling_inputs import normal_posterior  # noqa: E402
from phase3_rolling_test import cached_situation  # noqa: E402
from phase7_postseason_fits import pieces_dir, playoff_dir  # noqa: E402

BASE = "depth35_full_pl200"
MEMORIES = (*config.SERIES_MEMORIES, config.SERIES_MEMORY_REF)
NODES = list(config.SERIES_B_NODES)


def history(ids) -> dict:
    """Each hitter's last MEMORIES[-1] regular-season PAs to the end of 2026, oldest first, 1 = bunt attempt (missing ones filled at b0)."""
    h = pd.read_parquet(config.BUNT_HISTORY_FILE).sort_values(["batter", "seq"])
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    n = max(MEMORIES)
    out = {}
    for b in ids:
        x = h.loc[h["batter"] == b, "bunt_attempt"].to_numpy(float)[-n:]
        out[b] = np.r_[np.full(n - len(x), b0), x]
    return out


def safe_skill(ids, n: int) -> np.ndarray:
    """Own record's theta_safe at memory n: the posterior of D240 with all his 2023-2026 regular-season fair bunts for a hit."""
    W = pieces_dir(n)
    adj = json.loads((W / "bunt_depth35_safe.json").read_text())["adjustment"]
    dep, base = adj["depth"], adj["level_by_situation"]["bunt_for_hit"]
    config.TEST1_RESPONSE_BELIEF_WINDOW, config.BELIEFS_WINDOW_FILE = n, config.SERIES_BELIEFS_FILE          # read by cd.load_pas
    feats, _ = cd.load_pas()
    bt = pd.read_parquet(config.DERIVED_DIR / "bunt_table.parquet").dropna(subset=["speed", "alignment"])
    f = bt[(bt["situation"] == "bunt_for_hit") & (bt["bunt_class"] == "bunt_in_play")].drop(columns="xwoba").merge(feats[PA_KEY + ["xwoba", "b_f"]], on=PA_KEY)
    f["fair"] = (bunt_class(f["events"].to_numpy()) == "safe").astype(int)
    f["eta"] = (adj["strategic"] * (f["alignment"] == "Strategic") + adj["beta"] * (f["speed"] - adj["mean_speed"]) + dep["per_ft"]
                * np.array([third_base_depth(s, v, x, b, dep) for s, v, x, b in zip(f["base_out_start"], f["speed"], f["xwoba"], f["b_f"])]))
    tau = json.loads((W / "bunt_safe_skill.json").read_text())["tau"]
    rows = pd.DataFrame({"batter": list(ids), "first_row": np.arange(len(ids))})
    return normal_posterior(Skill(), f.iloc[:0].assign(row=0)[["row", "eta", "fair"]], rows, f, base, tau) - base


def hitter_table() -> pd.DataFrame:
    ids = list(named())
    h = pd.read_parquet(config.MDP_HITTERS_FILE[BASE]).set_index("batter").loc[ids]
    last = pd.read_parquet(config.ROLLING_INPUTS_FILE).groupby("batter").tail(1).set_index("batter").loc[ids]
    for c in ("xwoba", "theta_swing", "theta_result", "theta_fair", "barrel"):
        h[c] = last[c]
    return h.reset_index()


def node_rewards(sim, hd, zone, actions):
    """(24, grid, 2, 2) rewards: exact at the nodes, cubic spline in sqrt(b_f) between them (as in D261)."""
    g = mdp.b_grid()
    full = mdp.b_grid
    mdp.b_grid = lambda: g[NODES]
    try:
        r = mdp.rewards(sim, hd, zone[NODES], actions=actions)
    finally:
        mdp.b_grid = full
    return CubicSpline(np.sqrt(g[NODES]), r[..., list(actions)], axis=1)(np.sqrt(g))


def main() -> None:
    config.B_MAX = config.SERIES_B_MAX
    config.PHASE7_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bunts.situation = bunt_model.situation = cached_situation(bunts.situation)
    p = config.MDP_VERSION_PIECES[BASE]
    H, hist = hitter_table(), history(named())
    sit, hands = mdp.slot_situations(config.MDP_SEASON)
    q = pd.read_csv(config.BASE_OUT_BY_SLOT_FILE).set_index("lineup_slot")
    allowed = np.array([s not in config.no_bunt_states(BASE + "_no3") for s in BASE_OUT_STATES])
    fits = json.loads((config.PHASE7_RESULTS_DIR / "postseason_fits.json").read_text())
    g = mdp.b_grid()
    rows, by_pa, pols, info = [], [], {}, {"decision": "D263-D264", "hitters": len(H), "memories": {}, "spline_max_error_runs": 0.0}
    for n in MEMORIES:
        W, P = pieces_dir(n), playoff_dir(n)
        config.SERIES_FULL_SAFE, config.SERIES_OWN_SAFE = W / "bunt_depth35_full_safe.json", W / "bunt_depth35_safe.json"
        H["theta_safe"] = safe_skill(H["batter"], n)
        kinds = {"blend": (P / "zone_mix_playoff.pkl", P / "alignment_playoff.pkl"),
                 "regular": (W / "zone_mix_one_belief_2023_2025.pkl", W / "alignment_model_recent_2026.pkl")}
        sims = {t: SimModels.load(zone_mix_file=kinds["blend"][0], bunt_success=p["bunt_success"], bunt_speed=p.get("bunt_speed", False),
                                  bunt_safe_pooled=f, power_lineup=True) for t, f in (("full", "SERIES_FULL_SAFE"), ("own", "SERIES_OWN_SAFE"))}
        built, mix_effect = {}, []
        for i, h in H.iterrows():
            b, hand = h["batter"], hands[hands["batter"] == h["batter"]]
            hd = {t: h.drop("theta_safe").to_dict() if t == "full" else h.to_dict() for t in sims}
            for kind, (zf, af) in kinds.items():
                zone = mdp.zone_by_b_f(load(zf), hd["full"], sit[h["slot"]], hand, config.MDP_SEASON)
                ps = mdp.p_strategic_by_state(load(af), hd["full"], sit[h["slot"]], hand, config.MDP_SEASON)
                sf = sims["full"].for_hitter(hd["full"])
                sw = node_rewards(sf, hd["full"], zone, (0,))
                R = {t: np.concatenate([sw, node_rewards(sims[t].for_hitter(hd[t]), hd[t], zone, (1,))], axis=-1) for t in sims}
                if i == 0 and kind == "blend":                                   # the spline against exact rewards on the whole grid
                    info["spline_max_error_runs"] = max(info["spline_max_error_runs"], float(np.abs(mdp.rewards(sf, hd["full"], zone) - R["full"]).max()))
                built[b, kind] = (R, ps)
            k0 = int(round(hist[b][-n:].mean() / config.B_STEP))
            w = q.loc[h["slot"]].to_numpy(float)
            mean = lambda kind: float(w @ (built[b, kind][0]["full"][:, k0, 0, 0]))
            mix_effect.append(mean("blend") - mean("regular"))
        level = fits["swings"]["shift"] - float(np.mean(mix_effect))
        info["memories"][n] = {"swing_shift_total": fits["swings"]["shift"], "pitch_mix_part": float(np.mean(mix_effect)), "swing_constant": level}
        for i, h in H.iterrows():
            b = h["batter"]
            for kind in ("blend", "swings_only", "regular"):
                R_, ps = built[b, "regular" if kind == "regular" else "blend"]
                for t in sims:
                    R = R_[t].copy()
                    R += level * np.array({"blend": (1, 1), "swings_only": (1, 0), "regular": (0, 0)}[kind])
                    m = HitterMDP(R, q.loc[h["slot"]].to_numpy(float), ps, g, 1.0 / n, bunt_allowed=allowed)
                    start = float(hist[b][-n:].mean())
                    d0 = m.start_distribution(start)
                    opt = series.solve(m)
                    plans = {"optimal": opt["pi"], "season_plan": m.policy_iteration()["pi"], "myopic": m.myopic(), "never": m.never()}
                    f = {k: series.follow(m, v, d0) for k, v in plans.items()}
                    assert abs(d0 @ opt["W"][-1] - f["optimal"]["runs"]) < 1e-9
                    row = {"batter": b, "name": h["name"], "memory": n, "pieces": kind, "version": t, "b_f_start": start,
                           **{f"runs_{k}": x["runs"] for k, x in f.items()}, **{f"bunts_{k}": x["bunts"] for k, x in f.items()},
                           "first_pa_bunt": f["optimal"]["bunt_by_pa"][0], "last_pa_bunt": f["optimal"]["bunt_by_pa"][-1],
                           "first_half_bunts": f["optimal"]["bunt_by_pa"][:config.SERIES_PAS // 2].sum(), "end_belief": f["optimal"]["belief_by_pa"][-1],
                           "p_strategic_start": float(d0 @ (ps @ m.q))}
                    share = np.einsum("hskf,ksf->hk", opt["pi"], m.w)                                    # P(bunt | PAs remaining, belief)
                    if n in config.SERIES_EXACT_MEMORIES:
                        # D267: the opponent remembers exactly the last n PAs; the state holds them. These values replace the approximate ones
                        x = hist[b][-n:]
                        assert np.isin(x, (0, 1)).all()
                        h0, ex = series.history_code(x), series.solve_window(m, n)
                        kk = series.window_index(m, n)
                        stat = lambda p: (lambda hh: p[:, kk].transpose(1, 0, 2))
                        fx = {"optimal": series.follow_window(m, n, lambda hh: ex["pi"][hh - 1], h0)}
                        fx.update({k: series.follow_window(m, n, stat(plans[k]), h0) for k in ("season_plan", "myopic", "never")})
                        ap = series.follow_window(m, n, lambda hh: opt["pi"][hh - 1][:, kk].transpose(1, 0, 2), h0)
                        assert abs(fx["optimal"]["runs"] - ex["W"][-1][h0]) < 1e-9 and ap["runs"] <= fx["optimal"]["runs"] + 1e-9
                        row.update({"approx_runs_optimal": row["runs_optimal"], "approx_bunts_optimal": row["bunts_optimal"],
                                    "approx_plan_true_runs": ap["runs"], "approx_plan_true_bunts": ap["bunts"],
                                    **{f"runs_{k}": v["runs"] for k, v in fx.items()}, **{f"bunts_{k}": v["bunts"] for k, v in fx.items()},
                                    "first_pa_bunt": fx["optimal"]["bunt_by_pa"][0], "last_pa_bunt": fx["optimal"]["bunt_by_pa"][-1],
                                    "first_half_bunts": fx["optimal"]["bunt_by_pa"][:config.SERIES_PAS // 2].sum(),
                                    "end_belief": fx["optimal"]["belief_by_pa"][-1]})
                        f = fx
                        # for the plan figure: P(bunt) by belief, the histories with that bunt count weighted equally
                        hb = (ex["pi"] * m.w[kk][None]).sum(axis=(2, 3))                                # (horizon, histories)
                        share = np.zeros_like(share)
                        for kv in np.unique(kk):
                            share[:, kv] = hb[:, kk == kv].mean(axis=1)
                    rows.append(row)
                    if kind == "blend":
                        pols[f"{b}_{n}_{t}"] = (ex["pi"] if n in config.SERIES_EXACT_MEMORIES else opt["pi"]).astype(bool)
                        pols[f"share_{b}_{n}_{t}"] = share
                        for k in ("optimal", "season_plan", "myopic"):
                            by_pa.append(pd.DataFrame({"batter": b, "memory": n, "version": t, "plan": k, "pa": np.arange(1, config.SERIES_PAS + 1),
                                                       "p_bunt": f[k]["bunt_by_pa"], "belief": f[k]["belief_by_pa"]}))
        log(f"memory {n}: {info['memories'][n]}")
    r = pd.DataFrame(rows)
    r["gain_vs_never"], r["planning_value"] = r["runs_optimal"] - r["runs_never"], r["runs_optimal"] - r["runs_myopic"]
    r["knowing_the_end"] = r["runs_optimal"] - r["runs_season_plan"]
    r.to_csv(config.PHASE7_RESULTS_DIR / "series.csv", index=False, encoding="utf-8-sig")
    pd.concat(by_pa).to_csv(config.PHASE7_RESULTS_DIR / "series_by_pa.csv", index=False)
    np.savez_compressed(config.DERIVED_DIR / "series_policies.npz", b_grid=g, **pols)
    a = r.groupby(["pieces", "version", "memory"]).agg(
        bunts_optimal=("bunts_optimal", "mean"), bunts_season_plan=("bunts_season_plan", "mean"), bunts_myopic=("bunts_myopic", "mean"),
        hitters_bunting=("bunts_optimal", lambda x: int((x > 0.05).sum())), first_pa=("first_pa_bunt", "mean"), last_pa=("last_pa_bunt", "mean"),
        gain_vs_never=("gain_vs_never", "mean"), planning_value=("planning_value", "mean"), planning_value_median=("planning_value", "median"),
        knowing_the_end=("knowing_the_end", "mean"), knowing_the_end_max=("knowing_the_end", "max")).reset_index()
    info["summary"] = a.to_dict("records")
    s = r[r["approx_runs_optimal"].notna() & (r["pieces"] == "blend")]
    info["exact_vs_approximate"] = s.groupby(["version", "memory"]).apply(lambda x: pd.Series({
        "bunts_exact": x["bunts_optimal"].mean(), "bunts_approximate_model": x["approx_bunts_optimal"].mean(),
        "approximate_plan_bunts_in_true_world": x["approx_plan_true_bunts"].mean(),
        "runs_lost_by_approximate_plan_mean": (x["runs_optimal"] - x["approx_plan_true_runs"]).mean(),
        "runs_lost_by_approximate_plan_max": (x["runs_optimal"] - x["approx_plan_true_runs"]).max(),
        "approximate_value_minus_true_mean": (x["approx_runs_optimal"] - x["approx_plan_true_runs"]).mean()}), include_groups=False).reset_index().to_dict("records")
    (config.PHASE7_RESULTS_DIR / "series.json").write_text(json.dumps(jsonable(info), indent=1))
    pd.set_option("display.width", 260)
    print(a.round(3).to_string(index=False))
    print(pd.DataFrame(info["exact_vs_approximate"]).round(4).to_string(index=False), "\nspline error", info["spline_max_error_runs"])
    for t in ("full", "own"):
        print(t, "expected bunts in 28 PAs, optimal plan")
        print(r[(r["pieces"] == "blend") & (r["version"] == t)].pivot(index="name", columns="memory", values="bunts_optimal").round(1).to_string())


if __name__ == "__main__":
    main()
