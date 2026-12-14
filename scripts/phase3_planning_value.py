"""Phase 3, D232 (Thomas, option 2): the planning value, optimal minus myopic, per hitter.

The value of planning for reputation: how much a hitter gains by weighing what each choice does to his b_f, against a
hitter who decides on this PA's expected runs alone. Both policies run in the same MDP (same b_f drift), so unlike the
frozen-belief investment value (PLAN 3.6, D231) the drift of b_f from its start cancels. It counts both directions:
bunting more to build a useful reputation and bunting less to avoid a costly one.
Where the version has a cap, the myopic rule is held to the same cap (same bunt-price method, dp.constrained_optimum_both
with planner="myopic"); the optimal side is the cap mix (v600_cap_mix). Runs per 600 PAs, (1 - gamma) x V x 600, from
each hitter's entering-2026 b_f.
Writes results/phase3/planning_value_<version>.csv and .json.
Usage: python scripts/phase3_planning_value.py --version midpoint_safe [--version ...]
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
from phase3_mdp_inputs import mdp_rho_f  # noqa: E402
from phase3_solve import SCALE, season_cap  # noqa: E402


def run(version: str) -> None:
    pieces = config.MDP_VERSION_PIECES[version]
    if pieces.get("cap_rates", "discounted") != "both" or not pieces.get("cap", True):
        raise ValueError(f"{version}: the planning value script handles versions capped on both rates only")
    inp = np.load(config.MDP_INPUTS_FILE[version])
    hitters = pd.read_parquet(config.MDP_HITTERS_FILE[version])
    pol = pd.read_csv(config.version_file(config.POLICIES_CSV, version)).set_index("batter")
    cap = season_cap(config.MDP_SEASON)["cap"]
    rho_f = mdp_rho_f(version)
    allowed = np.array([s not in config.no_bunt_states(version) for s in BASE_OUT_STATES])
    slots = list(inp["slots"])
    rows, t0 = [], time.perf_counter()
    for i, h in hitters.iterrows():
        m = HitterMDP(inp["rewards"][i], inp["q_slot"][slots.index(h["slot"])], inp["p_strategic"][i], inp["b_grid"], rho_f,
                      bunt_allowed=allowed)
        d0 = m.start_distribution(h["b_f_start"])
        c = constrained_optimum_both(m, d0, cap, planner="myopic")
        p = pol.loc[h["batter"]]
        opt = float(p["v600_cap_mix"])
        myo = c["v_mix"] * SCALE
        rows.append(dict(batter=h["batter"], name=h["name"], speed=h["speed"], xwoba=h["xwoba"],
                         actual_bunt_rate_2026=h["bunt_attempt_rate_2026"], cap_binding=bool(p["cap_binding"]),
                         myopic_cap_binding=bool(c["binding"]), v600_optimal_cap_mix=opt, v600_myopic_capped=myo,
                         v600_myopic_free=float(p["v600_myopic"]), planning_value_v600=opt - myo,
                         myopic_long_run_bunt_rate=c["rates_mix"]["long_run"],
                         # solves before D228 have no cap_mix columns; there the cap binds for no one (sacrifice_safe)
                         optimal_long_run_bunt_rate=float(p["cap_mix_long_run_bunt_rate"] if "cap_mix_long_run_bunt_rate" in p
                                                          else p["optimal_long_run_bunt_rate"]),
                         investment_value_v600=float(p["investment_value_v600"])))
        if (i + 1) % 100 == 0:
            log(f"{version}: {i + 1}/{len(hitters)} ({time.perf_counter() - t0:.0f} s)")
    t = pd.DataFrame(rows)
    t.to_csv(config.PHASE3_RESULTS_DIR / f"planning_value_{version}.csv", index=False)
    pv = t["planning_value_v600"]
    t["speed_tercile"] = pd.qcut(t["speed"], 3, labels=["slow", "mid", "fast"])
    t["xwoba_tercile"] = pd.qcut(t["xwoba"], 3, labels=["low", "mid", "high"])
    grid = (t.groupby(["speed_tercile", "xwoba_tercile"], observed=True)["planning_value_v600"]
             .agg(hitters="size", median="median", mean="mean", p90=lambda s: s.quantile(0.9)).reset_index())
    out = {"decision": "D232", "version": version, "cap": cap, "hitters": len(t),
           "myopic_cap_binding": int(t["myopic_cap_binding"].sum()), "optimal_cap_binding": int(t["cap_binding"].sum()),
           "planning_value_v600_quantiles": pv.quantile([0.0, 0.1, 0.5, 0.9, 0.99, 1.0]).to_dict(),
           "planning_value_mean": float(pv.mean()), "share_positive": float((pv > 1e-6).mean()),
           "min_check_nonnegative": float(pv.min()),
           "corr_with_investment_value": float(pv.corr(t["investment_value_v600"])),
           "corr_with_speed": float(pv.corr(t["speed"])), "corr_with_xwoba": float(pv.corr(t["xwoba"])),
           # planning lowers the bunt rate (avoiding a reputation) vs. raises it (building one)
           "optimal_bunts_less_than_myopic": int((t["optimal_long_run_bunt_rate"] < t["myopic_long_run_bunt_rate"] - 1e-4).sum()),
           "optimal_bunts_more_than_myopic": int((t["optimal_long_run_bunt_rate"] > t["myopic_long_run_bunt_rate"] + 1e-4).sum()),
           "by_speed_xwoba": grid.to_dict("records"),
           "top10": t.nlargest(10, "planning_value_v600")[["name", "speed", "xwoba", "actual_bunt_rate_2026",
                                                            "optimal_long_run_bunt_rate", "myopic_long_run_bunt_rate",
                                                            "planning_value_v600"]].to_dict("records")}
    (config.PHASE3_RESULTS_DIR / f"planning_value_{version}.json").write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable({k: v for k, v in out.items() if k not in ("by_speed_xwoba", "top10")}), indent=1))


if __name__ == "__main__":
    versions = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--version"] or ["midpoint_safe"]
    for v in versions:
        run(v)
