"""Phase 8 (D268): sensitivity of the final model's advice, all 612 hitters, full credit and own record.

Scenarios (each re-solves the hitter's MDP from the saved rewards; nothing is refitted):
  base         the approved model, re-solved here the same way as the others (so differences are not method differences)
  cut_0.01 ... every bunt's expected run value lowered by c runs (G1: hitters choose when to bunt, so values learned from real bunts
               probably run high). Applied in every state where a bunt is allowed
  gamma_0.995  discount factor 0.995 in place of 0.999 (the season bunt cap applies to the discounted rate at this gamma)
Per scenario: the capped optimum (both rates under the 2026 cap, bunt-price bisection; D218), the capped myopic rule, never bunting.
Rates are long-run bunt rates from the hitter's entering-2026 b_f; values are runs per 600 PAs, (1 - gamma) x V x 600.
Writes results/phase8/sensitivity.csv and sensitivity.json. Usage: python scripts/phase8_sensitivity.py --part i/n, then --summary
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
from buntrl.data import BASE_OUT_STATES  # noqa: E402
from buntrl.dp import HitterMDP, constrained_optimum_both  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase3_final_hitters import named  # noqa: E402
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402
from phase3_solve import season_cap  # noqa: E402

VERSIONS = {"full": "depth35_full_pl200_no3", "own": "depth35_skill_pl200_no3"}
OUT = config.PHASE8_RESULTS_DIR
PART = config.MDP_PARTIAL_DIR / "phase8_sensitivity"


def scenarios() -> dict:
    s = {"base": (0.0, config.GAMMA)}
    s.update({f"cut_{c}": (c, config.GAMMA) for c in config.PHASE8_BUNT_CUTS})
    s[f"gamma_{config.GAMMA_ROBUST}"] = (0.0, config.GAMMA_ROBUST)
    return s


def solve_one(R, q, ps, grid, rho, allowed, b_start, cap, cut, gamma) -> dict:
    R = R - np.array([0.0, cut])
    m = HitterMDP(R, q, ps, grid, rho, gamma=gamma, bunt_allowed=allowed)
    d0 = m.start_distribution(b_start)
    c, my = constrained_optimum_both(m, d0, cap), constrained_optimum_both(m, d0, cap, planner="myopic")
    never = float(d0 @ m.evaluate(m.never())["W"])
    scale = config.SEASON_PAS * (1 - gamma)
    return {"rate": c["rates_mix"]["long_run"], "free_rate": c["unconstrained_rates"]["long_run"], "cap_binding": bool(c["binding"]),
            "myopic_rate": my["rates_mix"]["long_run"], "gain_vs_never": (c["v_mix"] - never) * scale, "planning_value": (c["v_mix"] - my["v_mix"]) * scale}


def main(part: tuple[int, int]) -> None:
    PART.mkdir(parents=True, exist_ok=True)
    cap, sc = season_cap(config.MDP_SEASON)["cap"], scenarios()
    data = {t: (np.load(config.MDP_INPUTS_FILE[v]), pd.read_parquet(config.MDP_HITTERS_FILE[v])) for t, v in VERSIONS.items()}
    allowed = np.array([s not in config.no_bunt_states(VERSIONS["full"]) for s in BASE_OUT_STATES])
    rho = mdp_rho_f(VERSIONS["full"])
    hit = data["full"][1]
    assert (hit["batter"] == data["own"][1]["batter"]).all()
    for i in range(part[0], len(hit), part[1]):
        f = PART / f"{hit['batter'][i]}.json"
        if f.exists():
            continue
        t0, rows = time.perf_counter(), []
        for t, (inp, h) in data.items():
            slots = list(inp["slots"])
            q = inp["q_slot"][slots.index(h["slot"][i])]
            for name, (cut, gamma) in sc.items():
                rows.append({"batter": int(h["batter"][i]), "version": t, "scenario": name,
                             **solve_one(inp["rewards"][i], q, inp["p_strategic"][i], inp["b_grid"], rho, allowed, h["b_f_start"][i], cap, cut, gamma)})
        f.write_text(json.dumps(jsonable(rows)))
        log(f"{i + 1}/{len(hit)}: {time.perf_counter() - t0:.0f} s")


def summary() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hit = pd.read_parquet(config.MDP_HITTERS_FILE[VERSIONS["full"]])
    r = pd.DataFrame([x for b in hit["batter"] for x in json.loads((PART / f"{b}.json").read_text())])
    pol = pd.read_csv(config.version_file(config.POLICIES_CSV, VERSIONS["full"]))
    r = r.merge(pol[["batter", "name", "speed", "xwoba", "actual_bunt_rate_2026"]], on="batter")
    r["named"] = r["batter"].isin(list(named()))
    r.to_csv(OUT / "sensitivity.csv", index=False, encoding="utf-8-sig")
    saved = {t: pd.read_csv(config.version_file(config.POLICIES_CSV, v)).set_index("batter")["cap_mix_long_run_bunt_rate"] for t, v in VERSIONS.items()}
    out = {"decision": "D268", "hitters": len(hit), "scenarios": {k: {"bunt_cut_runs": c, "gamma": g} for k, (c, g) in scenarios().items()}, "by": {}}
    for t in VERSIONS:
        b = r[(r["version"] == t) & (r["scenario"] == "base")].set_index("batter")["rate"]
        out[f"base_vs_saved_max_abs_rate_difference_{t}"] = float((b - saved[t].reindex(b.index)).abs().max())
    for (t, s), g in r.groupby(["version", "scenario"]):
        out["by"][f"{t}/{s}"] = {"mean_rate": g["rate"].mean(), "median_rate": g["rate"].median(), "p90_rate": g["rate"].quantile(.9),
                                 "hitters_any_bunting": int((g["rate"] > 1e-4).sum()), "hitters_over_5pct": int((g["rate"] > .05).sum()),
                                 "cap_binding": int(g["cap_binding"].sum()), "median_planning_value": g["planning_value"].median(),
                                 "mean_gain_vs_never": g["gain_vs_never"].mean(), "share_planning_positive": float((g["planning_value"] > 1e-6).mean()),
                                 "spearman_vs_real_200pa": None}
    (OUT / "sensitivity.json").write_text(json.dumps(jsonable(out), indent=1))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out["by"]).T.drop(columns="spearman_vs_real_200pa").round(4).to_string())
    print({k: v for k, v in out.items() if k.startswith("base_vs")})
    print(r[r["named"] & (r["version"] == "full")].pivot(index="name", columns="scenario", values="rate").round(3).to_string())


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        main(tuple(int(x) for x in sys.argv[sys.argv.index("--part") + 1].split("/")) if "--part" in sys.argv else (0, 1))
