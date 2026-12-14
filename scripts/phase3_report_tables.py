"""Phase 3 report tables for the main MDP version (D230: midpoint_safe).

- baselines: median / p90 of runs per 600 PAs (discounted, from each hitter's entering-2026 b_f) and 600-PA season runs
  for the optimal (cap mix where binding), myopic, never-bunt and actual-rate policies, and the gains between them
- the top free bunters, the hitters the cap binds for, and the heaviest real 2026 bunters (plus David Hamilton)
- free long-run bunt rate and investment value by speed tercile x xwOBA tercile
Writes results/phase3/report_tables_<version>.json and .csv files of the hitter lists.
Usage: python scripts/phase3_report_tables.py [--version midpoint_safe]
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

COLS = ["batter", "name", "speed", "xwoba", "actual_bunt_rate_2026", "free_long_run_bunt_rate", "cap_mix_long_run_bunt_rate",
        "cap_binding", "investment_value_v600", "season_gain_vs_never", "season_gain_vs_actual"]
HAMILTON = 666152


def main(version: str) -> None:
    t = pd.read_csv(config.version_file(config.POLICIES_CSV, version))
    t["season_gain_vs_never"] = t["season_optimal"] - t["season_never"]
    t["season_gain_vs_actual"] = t["season_optimal"] - t["season_actual_rate"]
    t["season_gain_vs_myopic"] = t["season_optimal"] - t["season_myopic"]
    q = lambda s: dict(median=float(s.median()), p90=float(s.quantile(0.9)), max=float(s.max()), min=float(s.min()))
    out = {"version": version, "hitters": len(t)}
    out["v600"] = {p: q(t[f"v600_{p}"]) for p in ("optimal", "cap_mix", "free_optimal", "myopic", "never", "actual_rate")}
    out["season"] = {p: q(t[f"season_{p}"]) for p in ("optimal", "myopic", "never", "actual_rate")}
    out["season_gains"] = {g: q(t[f"season_gain_vs_{g}"]) for g in ("never", "actual", "myopic")}
    out["season_gain_vs_myopic_positive"] = int((t["season_gain_vs_myopic"] > 1e-6).sum())
    out["investment_value_v600"] = dict(q(t["investment_value_v600"]), share_positive=float((t["investment_value_v600"] > 0).mean()))
    out["myopic_long_run_note"] = "season_* use the deterministic under-cap policy for capped hitters; v600_cap_mix is the mix"
    t["speed_tercile"] = pd.qcut(t["speed"], 3, labels=["slow", "mid", "fast"])
    t["xwoba_tercile"] = pd.qcut(t["xwoba"], 3, labels=["low", "mid", "high"])
    g = t.groupby(["speed_tercile", "xwoba_tercile"], observed=True)
    grid = g.agg(hitters=("batter", "size"), free_lr_mean=("free_long_run_bunt_rate", "mean"),
                 ever_bunt=("free_long_run_bunt_rate", lambda s: int((s > 1e-4).sum())),
                 investment_median=("investment_value_v600", "median"),
                 gain_vs_never_median=("season_gain_vs_never", "median")).reset_index()
    out["by_speed_xwoba"] = grid.to_dict("records")
    out["tercile_cuts"] = dict(speed=t["speed"].quantile([1 / 3, 2 / 3]).tolist(), xwoba=t["xwoba"].quantile([1 / 3, 2 / 3]).tolist())
    top = t.nlargest(15, "free_long_run_bunt_rate")[COLS]
    capped = t[t["cap_binding"]].sort_values("free_long_run_bunt_rate", ascending=False)[COLS]
    real = t[(t["actual_bunt_rate_2026"] >= t["actual_bunt_rate_2026"].nlargest(10).min()) | (t["batter"] == HAMILTON)]
    real = real.sort_values("actual_bunt_rate_2026", ascending=False)[COLS]
    d = config.PHASE3_RESULTS_DIR
    top.to_csv(d / f"report_top_free_bunters_{version}.csv", index=False)
    capped.to_csv(d / f"report_cap_binding_{version}.csv", index=False)
    real.to_csv(d / f"report_real_bunters_{version}.csv", index=False)
    out["top_free_bunters"] = top.to_dict("records")
    out["cap_binding"] = capped.to_dict("records")
    out["real_bunters"] = real.to_dict("records")
    (d / f"report_tables_{version}.json").write_text(json.dumps(jsonable(out), indent=1))
    pd.set_option("display.width", 220)
    for k in ("v600", "season", "season_gains", "investment_value_v600"):
        print(k, json.dumps(jsonable(out[k])))
    print("season_gain_vs_myopic_positive", out["season_gain_vs_myopic_positive"])
    print(grid.round(4).to_string(index=False))
    for name, df in (("top", top), ("capped", capped), ("real", real)):
        print(name)
        print(df.drop(columns="batter").round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else "midpoint_safe")
