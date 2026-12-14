"""D258, D260: the 30 named hitters (scripts/refit_2023_2026_rates.py) in the old main version, the final one and its own-record version,
all as they entered 2026, and each version's summary numbers for reports/phase_3.md.

Rates are the capped optimum's long-run bunt rate; planning value is optimal - myopic, runs per 600 PAs.
Writes results/phase3/final_hitters.csv and final_summary.json.
Usage: python scripts/phase3_final_hitters.py
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402

OLD, NEW, OWN = "depth35_full_no3", "depth35_full_pl200_no3", "depth35_skill_pl200_no3"


def named() -> dict:
    """NAMED and FILL, read without importing that script (it redirects the import path to the refit copy)."""
    tree = ast.parse((Path(__file__).parent / "refit_2023_2026_rates.py").read_text(encoding="utf-8"))
    d = {t.targets[0].id: ast.literal_eval(t.value) for t in tree.body if isinstance(t, ast.Assign) and getattr(t.targets[0], "id", "") in ("NAMED", "FILL")}
    return {**d["NAMED"], **d["FILL"]}


def main() -> None:
    ids = named()
    assert len(ids) == 30
    out = None
    for tag, v in (("old", OLD), ("new", NEW), ("own", OWN)):
        p = pd.read_csv(config.version_file(config.POLICIES_CSV, v)).set_index("batter")
        pv = pd.read_csv(config.PHASE3_RESULTS_DIR / f"planning_value_{v}.csv").set_index("batter")
        if out is None:
            out = p.loc[list(ids), ["name", "speed", "xwoba", "actual_bunt_rate_2026"]].assign(why=list(ids.values()))
        out[f"rate_{tag}"] = p["cap_mix_long_run_bunt_rate"]
        out[f"cap_{tag}"] = p["cap_binding"]
        out[f"pv_{tag}"] = pv[[c for c in pv.columns if c.startswith("planning_value")][0]]
    out.to_csv(config.PHASE3_RESULTS_DIR / "final_hitters.csv")
    summ = {}
    for v in (OLD, NEW, OWN):
        p = pd.read_csv(config.version_file(config.POLICIES_CSV, v))
        pv = pd.read_csv(config.PHASE3_RESULTS_DIR / f"planning_value_{v}.csv")["planning_value_v600"]
        free, cap = p["free_long_run_bunt_rate"], p["cap_mix_long_run_bunt_rate"]
        summ[v] = {"hitters": len(p), "cap_binding": int(p["cap_binding"].sum()), "ever_bunt": int((cap > 1e-9).sum()), "over_5pct": int((cap > .05).sum()),
                   "free": {"mean": free.mean(), "median": free.median(), "p90": free.quantile(.9), "max": free.max()},
                   "capped": {"mean": cap.mean(), "median": cap.median(), "p90": cap.quantile(.9), "max": cap.max()},
                   "real": {"mean": p["actual_bunt_rate_2026"].mean(), "median": p["actual_bunt_rate_2026"].median(),
                            "p90": p["actual_bunt_rate_2026"].quantile(.9), "max": p["actual_bunt_rate_2026"].max()},
                   "spearman_capped_vs": {c: cap.corr(p[c], method="spearman") for c in ("speed", "xwoba", "actual_bunt_rate_2026")},
                   "planning_value": {"median": pv.median(), "p90": pv.quantile(.9), "max": pv.max(), "share_positive": (pv > 1e-6).mean()},
                   "max_mass_at_grid_edge": p["optimal_mass_at_cap"].max()}
    (config.PHASE3_RESULTS_DIR / "final_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, default=float))
    pd.set_option("display.width", 250)
    print(out.drop(columns=["why", "cap_old", "pv_old"]).round(3).to_string())


if __name__ == "__main__":
    main()
