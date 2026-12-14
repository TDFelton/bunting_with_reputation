"""Phase 8 (D268): the player-level table for all 612 hitters, and hypothesis H1.

Table (one row per hitter): real 2026 rate and PAs, advised long-run rate entering 2026 and the rolling-test average (full credit and own record),
free (uncapped) rate, cap binding, gain over never bunting and planning value (runs per 600 PAs), and the advised rate under each Phase 8
sensitivity scenario.
H1 (PLAN, "to test, not a claim"): is the planning value meaningful only for fast, low-xwOBA hitters? Meaningful = at least PLANNING_MEANINGFUL
runs per 600 PAs. Hitters are split at the median speed and median xwOBA of the 612 (and of the 361 with 200+ PAs); per group: hitters, median
planning value, share meaningful. Plus a regression of planning value on speed, xwOBA and their product (HC3 SEs). Associations in the model.
Writes results/phase8/player_table.csv, h1.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase3_final_hitters import named  # noqa: E402

VERSIONS = {"full": "depth35_full_pl200_no3", "own": "depth35_skill_pl200_no3"}


def table() -> pd.DataFrame:
    p = pd.read_csv(config.version_file(config.POLICIES_CSV, VERSIONS["full"]))
    t = p[["batter", "name", "slot", "speed", "xwoba", "b_f_start", "actual_bunt_rate_2026"]].rename(columns={"actual_bunt_rate_2026": "real_rate_2026"})
    roll = pd.read_csv(config.PHASE3_RESULTS_DIR / "rolling_test_hitters.csv", encoding="utf-8-sig").set_index("batter")
    t["pas_2026"] = t["batter"].map(roll["pas"]).fillna(0).astype(int)
    for k, v in VERSIONS.items():
        q = pd.read_csv(config.version_file(config.POLICIES_CSV, v)).set_index("batter")
        pv = pd.read_csv(config.PHASE3_RESULTS_DIR / f"planning_value_{v}.csv").set_index("batter")
        t[f"rate_{k}"] = t["batter"].map(q["cap_mix_long_run_bunt_rate"])
        t[f"free_rate_{k}"] = t["batter"].map(q["free_long_run_bunt_rate"])
        t[f"cap_binding_{k}"] = t["batter"].map(q["cap_binding"])
        t[f"gain_vs_never_{k}"] = t["batter"].map(q["v600_cap_mix"] - q["v600_never"])
        t[f"planning_value_{k}"] = t["batter"].map(pv["planning_value_v600"])
        t[f"rolling_mean_rate_{k}"] = t["batter"].map(roll[f"mean_{k}"])
    s = pd.read_csv(config.PHASE8_RESULTS_DIR / "sensitivity.csv", encoding="utf-8-sig")
    w = s.pivot_table(index="batter", columns=["version", "scenario"], values="rate")
    for (k, sc) in w.columns:
        if sc != "base":
            t[f"rate_{k}_{sc}"] = t["batter"].map(w[(k, sc)])
    t["named"] = t["batter"].isin(list(named()))
    return t


def h1(t: pd.DataFrame) -> dict:
    out = {}
    for who, d in (("all_612", t), ("regulars_200pa", t[t["pas_2026"] >= config.BUNT_CAP_MIN_PAS])):
        fast, low = d["speed"] >= d["speed"].median(), d["xwoba"] < d["xwoba"].median()
        grp = np.select([fast & low, fast & ~low, ~fast & low], ["fast, low xwOBA", "fast, high xwOBA", "slow, low xwOBA"], "slow, high xwOBA")
        r = {"medians": {"speed": d["speed"].median(), "xwoba": d["xwoba"].median()}}
        for k in VERSIONS:
            pv = d[f"planning_value_{k}"]
            g = pd.DataFrame({"pv": pv, "g": grp}).groupby("g")["pv"]
            r[k] = {"groups": pd.DataFrame({"hitters": g.size(), "median": g.median(), "mean": g.mean(),
                                            "share_meaningful": g.apply(lambda x: float((x >= config.PLANNING_MEANINGFUL).mean())),
                                            "meaningful": g.apply(lambda x: int((x >= config.PLANNING_MEANINGFUL).sum()))}).to_dict("index"),
                    "meaningful_outside_fast_low": int(((pv >= config.PLANNING_MEANINGFUL) & (grp != "fast, low xwOBA")).sum()),
                    "meaningful_total": int((pv >= config.PLANNING_MEANINGFUL).sum())}
            m = smf.ols("pv ~ speed_c * xwoba_c", data=pd.DataFrame({"pv": pv, "speed_c": d["speed"] - d["speed"].mean(),
                                                                       "xwoba_c": (d["xwoba"] - d["xwoba"].mean()) * 10})).fit(cov_type="HC3")
            r[k]["regression"] = {"note": "xwoba_c in units of 0.100", "params": m.params.to_dict(), "se": m.bse.to_dict(), "r2": m.rsquared}
        out[who] = r
    return out


def rank_stability(t: pd.DataFrame, top: int = 100) -> dict:
    """Does each sensitivity scenario keep the order of hitters? Spearman correlation of the scenario's advised rate with the approved
    model's (all 612), and, of the hitters still advised to bunt in the scenario, the share who were in the approved model's top `top`."""
    out = {}
    for k in VERSIONS:
        base = t[f"rate_{k}"]
        for c in [c for c in t.columns if c.startswith(f"rate_{k}_")]:
            x, still = t[c], t[c] > 1e-4
            out[c] = {"spearman_with_approved": base.corr(x, method="spearman"), "still_bunting": int(still.sum()),
                      f"share_of_them_in_approved_top_{top}": float(((base.rank(ascending=False) <= top) & still).sum() / max(still.sum(), 1))}
    return out


def main() -> None:
    config.PHASE8_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t = table()
    t.to_csv(config.PHASE8_RESULTS_DIR / "player_table.csv", index=False, encoding="utf-8-sig")
    r = h1(t)
    r["rank_stability"] = rank_stability(t)
    r["advised_vs_real_spearman_200pa"] = {k: t.loc[t["pas_2026"] >= config.BUNT_CAP_MIN_PAS, f"rate_{k}"].corr(
        t.loc[t["pas_2026"] >= config.BUNT_CAP_MIN_PAS, "real_rate_2026"], method="spearman") for k in VERSIONS}
    (config.PHASE8_RESULTS_DIR / "h1.json").write_text(json.dumps(jsonable(r), indent=1))
    print(pd.DataFrame(r["rank_stability"]).T.round(3).to_string(), r["advised_vs_real_spearman_200pa"])
    for who, x in ((w, r[w]) for w in ("all_612", "regulars_200pa")):
        for k in VERSIONS:
            print(who, k, "meaningful", x[k]["meaningful_total"], "outside fast-low", x[k]["meaningful_outside_fast_low"])
            print(pd.DataFrame(x[k]["groups"]).T.round(3).to_string())
            print({p: f"{x[k]['regression']['params'][p]:+.3f} ({x[k]['regression']['se'][p]:.3f})" for p in x[k]["regression"]["params"]})


if __name__ == "__main__":
    main()
