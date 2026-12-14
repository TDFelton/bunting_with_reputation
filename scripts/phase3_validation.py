"""Phase 3, 3.7: the environment validation gate (validation version, D193), on the 2026 test season.

Uses each MDP hitter's validation inputs (phase3_mdp_inputs.py) and optimal policy (phase3_solve.py), and his real
2026 regular-season PAs with a first-pitch alignment (intentional walks left out, as D149), each with the b_f entering
it (rho_f, nearest grid point), its base-out state, alignment, action and RE24 run value.
1. Never-bunt check: per hitter, the model's swing-away reward averaged over his real 2026 swing-away PAs' (state,
   b_f, f) vs. their actual mean run value; mean error and PA-weighted correlation, all hitters and rare bunters.
2. Belief dynamics: b_f simulated under his actual 2026 bunt rate for his 2026 PA count from his entering b_f
   (GATE_SIM_SEED) vs. his actual running b_f: mean and 90th percentile, compared across hitters.
3. Alignment by b_f bin: the MDP's P(Strategic) at each real PA's (k, state) vs. the real first-pitch share.
4. Agreement (D193): the optimal action at each real PA's (state, k, f) vs. what the batter did; by base-out state,
   actual mean run value for followed / not followed, and the model's reward for the action taken.
Zones by b_f bin are Test 3's 2026 check (D187); mid-PA baserunning is D123; both are restated in the report.
Writes results/phase3/validation_gate.json, validation_gate_hitters.csv, agreement_by_state.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import BASE_OUT_STATES, PA_KEY  # noqa: E402
from buntrl.dp import kernel  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase2_test1_data import rho_col  # noqa: E402
from phase2_test1_profile import add_extension_columns  # noqa: E402
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402


def wcorr(x, y, w) -> float:
    x, y, w = map(np.asarray, (x, y, w))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def main(version: str = "validation") -> None:
    """version "window300": each real PA's b_f is the batter's actual last-300-PA bunt share (D208); the simulated
    belief path uses the MDP's update with rho_f = 1/300, so check 2 also measures that approximation (D207)."""
    inp = np.load(config.MDP_INPUTS_FILE[version])
    hitters = pd.read_parquet(config.MDP_HITTERS_FILE[version])
    pol = np.load(config.version_file(config.POLICIES_NPZ, version))
    rho_f = mdp_rho_f(version)
    grid = inp["b_grid"]
    hidx = {b: i for i, b in enumerate(hitters["batter"])}
    assert list(pol["batter"]) == list(hitters["batter"])

    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "==", config.MDP_SEASON)],
                         columns=PA_KEY + ["group", "batter", "base_out", "alignment", "bunt_attempt", "pa_run_value", "events",
                                           "play_date", "game_order"])
    pa = pa[(pa["group"] == "regular") & pa["alignment"].notna() & pa["pa_run_value"].notna()
            & ~pa["events"].isin(config.VALIDATION_DROP_EVENTS) & pa["batter"].isin(hidx)]
    if version == "validation":
        bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), [rho_f])
        pa = pa.merge(bel[PA_KEY + [rho_col(rho_f)]], on=PA_KEY, how="left").rename(columns={rho_col(rho_f): "b_f"})
    else:
        n = config.belief_window(version)
        win = pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{n}"])
        pa = pa.merge(win.rename(columns={f"bw_{n}": "b_f"}), on=PA_KEY, how="left")
    assert pa["b_f"].notna().all()
    pa = pa.sort_values(["batter", "play_date", "game_order", "game_pk", "at_bat_number"]).reset_index(drop=True)
    i = pa["batter"].map(hidx).to_numpy()
    s = pd.Categorical(pa["base_out"], BASE_OUT_STATES).codes
    k = np.clip(np.rint((pa["b_f"].to_numpy() - grid[0]) / config.B_STEP).astype(int), 0, len(grid) - 1)
    f = (pa["alignment"] == "Strategic").to_numpy(int)
    a = pa["bunt_attempt"].to_numpy(int)
    R = inp["rewards"]
    pa = pa.assign(model_swing=R[i, s, k, f, 0], model_bunt=R[i, s, k, f, 1], model_taken=R[i, s, k, f, a],
                   p_strategic=inp["p_strategic"][i, k, s], optimal=pol["pi"][i, s, k, f])
    out = {"version": version, "rho_f": rho_f, "pas": len(pa), "hitters": int(pa["batter"].nunique())}

    # 1. Never-bunt check.
    sw = pa[pa["bunt_attempt"] == 0].groupby("batter").agg(pas=("pa_run_value", "size"), actual=("pa_run_value", "mean"),
                                                            model=("model_swing", "mean"))
    sw = sw.join(hitters.set_index("batter")[["bunt_attempt_rate_2026"]])
    rare = sw["bunt_attempt_rate_2026"] < config.GATE_RARE_BUNTER_RATE
    out["never_bunt_check"] = {lab: dict(hitters=int(m.sum()), pas=int(sw.loc[m, "pas"].sum()),
                                         mean_error=float(np.average(sw.loc[m, "model"] - sw.loc[m, "actual"], weights=sw.loc[m, "pas"])),
                                         weighted_correlation=wcorr(sw.loc[m, "model"], sw.loc[m, "actual"], sw.loc[m, "pas"]))
                               for lab, m in (("all", np.ones(len(sw), bool)), ("rare_bunters", rare.to_numpy()))}

    # 2. Belief dynamics under the actual bunt rate.
    rng = np.random.default_rng(config.GATE_SIM_SEED)
    K0, K1, _ = kernel(grid, rho_f)
    act = pa.groupby("batter")["b_f"].agg(actual_mean="mean", actual_p90=lambda x: x.quantile(0.9), n="size")
    sim_rows = []
    for b, r in act.iterrows():
        h = hitters.iloc[hidx[b]]
        p = float(h["bunt_attempt_rate_2026"])
        bf, path = float(h["b_f_start"]), []
        for _ in range(int(r["n"])):
            path.append(bf)
            bf = (1 - rho_f) * bf + rho_f * float(rng.uniform() < p)
        sim_rows.append(dict(batter=b, sim_mean=float(np.mean(path)), sim_p90=float(np.quantile(path, 0.9))))
    dyn = act.join(pd.DataFrame(sim_rows).set_index("batter"))
    out["belief_dynamics"] = dict(mean_actual=float(dyn["actual_mean"].mean()), mean_sim=float(dyn["sim_mean"].mean()),
                                  corr_mean=float(dyn[["actual_mean", "sim_mean"]].corr().iloc[0, 1]),
                                  p90_actual=float(dyn["actual_p90"].mean()), p90_sim=float(dyn["sim_p90"].mean()),
                                  corr_p90=float(dyn[["actual_p90", "sim_p90"]].corr().iloc[0, 1]))

    # 3. Alignment by b_f bin.
    bins = pd.cut(pa["b_f"], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    al = pa.groupby(bins).agg(pas=("p_strategic", "size"), model=("p_strategic", "mean"),
                              actual=("alignment", lambda x: (x == "Strategic").mean()))
    out["alignment_by_b_f_bin"] = al.reset_index().to_dict("records")

    # 4. Agreement check (D193).
    pa["followed"] = (pa["optimal"].to_numpy(int) == a)
    rows = []
    for st, g in pa.groupby("base_out"):
        for (opt, did), gg in g.groupby([g["optimal"].astype(int), g["bunt_attempt"].astype(int)]):
            rows.append(dict(state=st, model_says="bunt" if opt else "swing", batter_did="bunt" if did else "swing",
                             pas=len(gg), actual_mean=float(gg["pa_run_value"].mean()), model_mean_for_action=float(gg["model_taken"].mean()),
                             model_mean_swing=float(gg["model_swing"].mean()), model_mean_bunt=float(gg["model_bunt"].mean())))
    ag = pd.DataFrame(rows)
    tot = ag.groupby(["model_says", "batter_did"]).apply(
        lambda x: pd.Series(dict(pas=x["pas"].sum(), actual_mean=np.average(x["actual_mean"], weights=x["pas"]),
                                 model_mean_for_action=np.average(x["model_mean_for_action"], weights=x["pas"])))).reset_index()
    out["agreement"] = dict(share_followed=float(pa["followed"].mean()), by_cell=tot.to_dict("records"),
                            note="within-state differences are in agreement_by_state.csv; associations, not experiments")

    config.PHASE3_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sw.join(dyn).to_csv(config.version_file(config.GATE_HITTERS_CSV, version))
    ag.to_csv(config.version_file(config.GATE_AGREEMENT_CSV, version), index=False)
    config.version_file(config.GATE_JSON, version).write_text(json.dumps(jsonable(out), indent=1, default=str))
    log("written")
    print(json.dumps(jsonable(out), indent=1, default=str))


if __name__ == "__main__":
    main(version=sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else "validation")
