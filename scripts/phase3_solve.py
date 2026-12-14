"""Phase 3, 3c-3d (PLAN 3.3-3.6; validation version, D193): the optimal policy and the baselines for every MDP hitter.

Per hitter (inputs from phase3_mdp_inputs.py): HitterMDP with rho_f = rho-hat_f, gamma = GAMMA.
- Optimal policy by policy iteration (reference) and value iteration (cross-check: same W within eps, same policy
  apart from ties).
- Policies scored exactly: optimal, myopic, never bunt, actual-rate random (his 2026 bunt-attempt rate).
- Values from his entering-2026 b_f (D192): discounted value expressed per 600 PAs, (1 - gamma) x V x 600, and the
  600-PA season value (expected runs over 600 PAs by forward propagation), both in runs.
- Investment value = V* - V*_frozen (frozen: b_f never updates, PLAN 3.6) and its share of V* - V_never.
- Long-run bunt rate (stationary), mean b_f and mass at the 0.5 cap under the optimal policy; cap-binding rows.
Writes results/phase3/policies_validation.csv and .json, data/derived/policies_validation.npz.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.dp import HitterMDP, best_capped_search, constrained_optimum, constrained_optimum_both  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402

SCALE = config.SEASON_PAS * (1 - config.GAMMA)        # discounted value -> runs per 600 PAs


def season_cap(season: int) -> dict:
    """D199 / D204: the season's highest bunt-attempt rate among hitters with >= BUNT_CAP_MIN_PAS regular-season PAs,
    plus BUNT_CAP_MARGIN (percentage points)."""
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    g = h[h["season"] == season].groupby("batter")["bunt_attempt"].agg(["size", "mean"])
    g = g[g["size"] >= config.BUNT_CAP_MIN_PAS]
    top = g["mean"].idxmax()
    return dict(season=season, hitters=len(g), max_rate=float(g["mean"].max()), max_batter=int(top),
                cap=float(g["mean"].max() + config.BUNT_CAP_MARGIN))


def searched(m: HitterMDP, d0: np.ndarray, cap: float, c: dict) -> dict:
    """D233: for a hitter the both-rates cap binds on, replace the bisection's answer c by the best capped policy found
    (dp.best_capped_search, seeded with both bisections' policies) when that is worth more. Records the gain (runs,
    discounted) in c['cap_search_gain'] and c['cap_method']."""
    if not c["binding"]:
        return dict(c, cap_method="none", cap_search_gain=0.0)
    cm = constrained_optimum_both(m, d0, cap, planner="myopic")
    s = best_capped_search(m, d0, cap, extra=[c["pi"], c["pi_over"], cm["pi"], cm["pi_over"]])
    gain = s["v_mix"] - c["v_mix"]
    if gain <= config.DP_TIE_TOL:
        return dict(c, cap_method="bisection", cap_search_gain=0.0)
    return dict(c, pi=s["pi"], pi_over=s["pi_over"], q=s["q"], v_mix=s["v_mix"], W=s["W"], v=s["v"], rates=s["rates"],
                rates_mix=s["rates_mix"], cap_method="search", cap_search_gain=gain)


def main(quick: bool, version: str = "validation") -> None:
    tag = "_quick" if quick else ""
    fi, fh = config.MDP_INPUTS_FILE[version], config.MDP_HITTERS_FILE[version]
    inp = np.load(fi.with_name(fi.stem + tag + ".npz"))
    hitters = pd.read_parquet(fh.with_name(fh.stem + tag + ".parquet"))
    rho_f = mdp_rho_f(version)
    pieces = config.MDP_VERSION_PIECES.get(version, {})
    capped = version != "validation" and pieces.get("cap", True)
    both = config.MDP_VERSION_PIECES.get(version, {}).get("cap_rates") == "both"   # D218: discounted and long-run
    cap = season_cap(config.MDP_SEASON) if capped else None
    if capped:
        log(f"cap {cap}")
    slots = list(inp["slots"])
    from buntrl.data import BASE_OUT_STATES
    allowed = np.array([s not in config.no_bunt_states(version) for s in BASE_OUT_STATES])   # D194, D205, D245
    if pieces.get("bunt_situations"):   # D222: bunt only in these situation groups (sacrifice)
        from buntrl.bunts import situation
        allowed &= np.isin(situation(BASE_OUT_STATES), pieces["bunt_situations"])
    log(f"bunt allowed in {int(allowed.sum())} base-out states: {[s for s, a in zip(BASE_OUT_STATES, allowed) if a]}")
    rows, pis, Ws = [], [], []
    t0 = time.perf_counter()
    for i, h in hitters.iterrows():
        q = inp["q_slot"][slots.index(h["slot"])]
        m = HitterMDP(inp["rewards"][i], q, inp["p_strategic"][i], inp["b_grid"], rho_f, bunt_allowed=allowed)
        opt = m.policy_iteration()
        vi = m.value_iteration()
        d0 = m.start_distribution(h["b_f_start"])
        free = opt
        if capped:   # D205: the constrained optimum replaces the free one as "optimal"
            solve = constrained_optimum_both if both else constrained_optimum
            c = solve(m, d0, cap["cap"])
            if both:   # report the discounted rate under the same names as the discounted-only cap
                c = searched(m, d0, cap["cap"], c)   # D233
                c = dict(c, rate=c["rates"]["discounted"], unconstrained_rate=c["unconstrained_rates"]["discounted"],
                         unconstrained_long_run=c["unconstrained_rates"]["long_run"])
            opt = dict(free, pi=c["pi"], W=c["W"])
            mf = HitterMDP(inp["rewards"][i], q, inp["p_strategic"][i], inp["b_grid"], 0.0, bunt_allowed=allowed)
            cf = solve(mf, d0, cap["cap"])
            if both:
                cf = searched(mf, d0, cap["cap"], cf)
        pols = {"optimal": opt["pi"], "myopic": m.myopic(), "never": m.never(),
                "actual_rate": m.constant_rate(h["bunt_attempt_rate_2026"])}
        row = {"batter": h["batter"], "name": h["name"], "slot": h["slot"], "speed": h["speed"], "xwoba": h["xwoba"],
               "b_s": h["b_s"], "b_f_start": h["b_f_start"], "actual_bunt_rate_2026": h["bunt_attempt_rate_2026"],
               "pi_iterations": free["iterations"], "vi_iterations": vi["iterations"],   # cross-check: the free optimum
               "vi_max_abs_W_diff": float(np.abs(vi["W"] - free["W"]).max()),
               "vi_policy_agreement": float((vi["pi"] == free["pi"]).mean())}
        for name, pi in pols.items():
            ev = m.evaluate(pi)
            row[f"v600_{name}"] = float(d0 @ ev["W"]) * SCALE
            row[f"season_{name}"] = m.season(pi, h["b_f_start"])["runs"]
        frozen = (cf["v"] if capped else float(d0 @ m.frozen_optimal_W())) * SCALE
        if capped:
            row.update(cap=cap["cap"], cap_binding=c["binding"], bunt_price_lam=c["lam"],
                       free_discounted_bunt_rate=c["unconstrained_rate"], discounted_bunt_rate=c["rate"],
                       v600_free_optimal=float(d0 @ free["W"]) * SCALE, v600_cap_mix=c["v_mix"] * SCALE,
                       cap_mix_q=c["q"], frozen_cap_binding=cf["binding"], cap_rates="both" if both else "discounted",
                       free_long_run_bunt_rate=c.get("unconstrained_long_run", np.nan))
            # D228: the capped optimum is the q-mix of pi_over and pi; its rates mix linearly. The optimal_* columns
            # below describe pi alone (the deterministic policy under the cap), which understates the mix when the
            # rate jumps across the cap at the binding price.
            if both:
                row.update(cap_mix_long_run_bunt_rate=c["rates_mix"]["long_run"],
                           cap_mix_discounted_bunt_rate=c["rates_mix"]["discounted"],
                           cap_method=c["cap_method"], cap_search_gain_v600=c["cap_search_gain"] * SCALE)
            else:
                row.update(cap_mix_discounted_bunt_rate=c["rate_mix"],
                           cap_mix_long_run_bunt_rate=c["q"] * m.long_run(c["pi_over"], d0)["bunt_rate"]
                           + (1 - c["q"]) * m.long_run(c["pi"], d0)["bunt_rate"])
        row["v600_frozen"] = frozen
        row["investment_value_v600"] = row["v600_optimal"] - frozen
        gain = row["v600_optimal"] - row["v600_never"]
        row["investment_share"] = row["investment_value_v600"] / gain if gain > config.DP_TIE_TOL else np.nan
        # D218: the long run from his own start (well defined with several closed classes); the eigenvector version
        # used before is kept alongside to show where the two disagree.
        st = m.long_run(opt["pi"], d0)
        row["stationary_eig_bunt_rate"] = m.stationary(opt["pi"])["bunt_rate"]
        row.update(optimal_long_run_bunt_rate=st["bunt_rate"], optimal_mean_b_f=st["mean_b_f"],
                   optimal_mass_at_cap=st["mass_at_cap"], cap_rows_bunt=m.cap_rows[1],
                   share_states_bunt_optimal=float(opt["pi"].mean()), share_states_bunt_myopic=float(pols["myopic"].mean()),
                   share_states_optimal_differs_from_myopic=float((opt["pi"] != pols["myopic"]).mean()))
        rows.append(row)
        pis.append(opt["pi"].astype(np.int8))
        Ws.append(opt["W"])
        if (i + 1) % 50 == 0:
            log(f"{i + 1}/{len(hitters)} solved ({time.perf_counter() - t0:.0f} s)")
    t = pd.DataFrame(rows)
    if quick:
        print(t.T.to_string())
        return
    config.PHASE3_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(config.version_file(config.POLICIES_CSV, version), index=False)
    np.savez(config.version_file(config.POLICIES_NPZ, version), pi=np.stack(pis), W=np.stack(Ws), batter=hitters["batter"].to_numpy())
    out = {"version": version, "cap": cap, "cap_rates": "both" if both else ("discounted" if capped else None), "hitters": len(t), "rho_f": rho_f, "gamma": config.GAMMA, "seconds": time.perf_counter() - t0,
           "hitters_cap_binding": int(t["cap_binding"].sum()) if capped else None,
           "vi_max_abs_W_diff_max": float(t["vi_max_abs_W_diff"].max()), "vi_policy_agreement_min": float(t["vi_policy_agreement"].min()),
           "hitters_any_optimal_bunt": int((t["share_states_bunt_optimal"] > 0).sum()),
           "hitters_optimal_differs_from_myopic": int((t["share_states_optimal_differs_from_myopic"] > 0).sum()),
           "investment_value_v600_quantiles": t["investment_value_v600"].quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict(),
           "gain_optimal_vs_never_v600_quantiles": (t["v600_optimal"] - t["v600_never"]).quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict(),
           "season_gain_optimal_vs_never_quantiles": (t["season_optimal"] - t["season_never"]).quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict(),
           "season_gain_optimal_vs_actual_quantiles": (t["season_optimal"] - t["season_actual_rate"]).quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict(),
           "optimal_long_run_bunt_rate_quantiles": t["optimal_long_run_bunt_rate"].quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict(),
           "cap_mix_long_run_bunt_rate_quantiles": (t["cap_mix_long_run_bunt_rate"].quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict()
                                                    if capped else None),
           "max_mass_at_cap": float(t["optimal_mass_at_cap"].max()), "cap_rows_bunt": int(t["cap_rows_bunt"].max())}
    config.version_file(config.POLICIES_JSON, version).write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, version=sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else "validation")
