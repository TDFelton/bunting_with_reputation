"""Phase 7, feasibility (Thomas: "trained on playoff only data if possible"): what can 12,682 postseason PAs (2023-2026) pin down?

No model is fitted for the MDP here. For each memory N, the opponents' two b_f responses are estimated the same simple way on the
postseason and on the regular season, with batter-clustered SEs:
  alignment  logit of Strategic on d = b_f - b0, speed, xwOBA, base-out, inning group, season
  zones      linear probability of a Heart pitch on d, speed, xwOBA, count, season
b_f = the bunt share of the hitter's last N PAs, the postseason's own included (D075's regular-season-only rule is for the season MDP).
These specs are simpler than Tests 1 and 3 (no splines), so compare the two columns with each other, not with the saved models.
Also: bunt counts by outcome, and the run values of swing-away PAs against the regular season's table.
Writes results/phase7/postseason_data.json. Usage: python scripts/phase7_postseason_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import window_beliefs  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase3_version_compare import clustered_mean  # noqa: E402

MEMORIES = (5, 10, 25, 50, 100, 200)          # Thomas's sweep, plus the season model's 200
GROUPS = ("postseason", "regular")


def slope(d: pd.DataFrame, y: str, cats: list[str], logit: bool) -> dict:
    """The coefficient on d (per unit of b_f) and its batter-clustered SE."""
    x = pd.concat([d[["d", "speed", "xwoba"]], pd.get_dummies(d[cats].astype(str), drop_first=True, dtype=float)], axis=1)
    x[["speed", "xwoba"]] -= x[["speed", "xwoba"]].mean()
    x = sm.add_constant(x)
    fam = sm.families.Binomial() if logit else sm.families.Gaussian()
    f = sm.GLM(d[y].astype(float), x, family=fam).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["batter"])[0]})
    return {"rows": len(d), "batters": int(d["batter"].nunique()), "slope": float(f.params["d"]), "se": float(f.bse["d"])}


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE).sort_values(["batter", "play_date", "game_order", "game_pk", "at_bat_number"]).reset_index(drop=True)
    pa = pa.merge(pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"]), on=PA_KEY, how="left", validate="1:1")
    reg = pa["group"] == "regular"
    b0 = float(pa.loc[reg & pa["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    for n in MEMORIES:
        pa[f"b_{n}"] = window_beliefs(pa["batter"], pa["bunt_attempt"], n, b0)
    pa["strategic"] = pa["alignment"] == "Strategic"
    pa["inning_group"] = pa["inning"].clip(upper=10)
    out = {"b0": b0, "counts": {}, "memories": {}}
    for g in GROUPS:
        p = pa[pa["group"] == g]
        b, sw = p[p["bunt_attempt"].astype(bool)], p[~p["bunt_attempt"].astype(bool) & p["pa_run_value"].notna()]
        out["counts"][g] = {"pas": len(p), "batters": int(p["batter"].nunique()), "batters_with_a_bunt": int(b["batter"].nunique()), "bunt_pas": len(b),
                            "bunt_rate": float(p["bunt_attempt"].mean()), "bunt_classes": b["bunt_class"].astype(str).value_counts().to_dict(),
                            "no_speed": int(p["speed"].isna().sum()), "median_pas_per_batter": float(p.groupby("batter").size().median()),
                            "strategic_share": float(p.loc[p["alignment"].notna(), "strategic"].mean()),
                            "smallest_base_out_count": int(p.groupby("base_out").size().min()),
                            "swing_run_value": clustered_mean(sw["pa_run_value"], sw["batter"]),
                            "bunt_run_value": clustered_mean(b["pa_run_value"].dropna(), b.loc[b["pa_run_value"].notna(), "batter"])}
    al = pa[pa["alignment"].notna() & pa["speed"].notna() & pa["xwoba"].notna()]
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, columns=PA_KEY + ["count", "zone"]).dropna(subset=["zone"])
    pt = pt.merge(al[PA_KEY + ["batter", "group", "season", "speed", "xwoba"] + [f"b_{n}" for n in MEMORIES]], on=PA_KEY)
    pt["heart"] = pt["zone"].astype(str) == "Heart"
    for n in MEMORIES:
        r = {}
        for g in GROUPS:
            a, z = al[al["group"] == g], pt[pt["group"] == g]
            r[g] = {"share_pas_b_f_above_0.1": float((a[f"b_{n}"] >= 0.1).mean()), "batters_with_b_f_above_0.1": int(a.loc[a[f"b_{n}"] >= 0.1, "batter"].nunique()),
                    "max_b_f": float(a[f"b_{n}"].max()),
                    "alignment": slope(a.assign(d=a[f"b_{n}"] - b0), "strategic", ["base_out", "inning_group", "season"], True),
                    "heart": slope(z.assign(d=z[f"b_{n}"] - b0), "heart", ["count", "season"], False)}
        for k in ("alignment", "heart"):
            p, q = r["postseason"][k], r["regular"][k]
            r[f"{k}_difference_z"] = (p["slope"] - q["slope"]) / float(np.hypot(p["se"], q["se"]))
            r[f"{k}_se_ratio"] = p["se"] / q["se"]
        out["memories"][n] = r
        print(n, {k: [f"{r[g][k]['slope']:+.3f} ({r[g][k]['se']:.3f})" for g in GROUPS] + [round(r[f'{k}_difference_z'], 2)] for k in ("alignment", "heart")},
              {g: (round(r[g]["share_pas_b_f_above_0.1"], 4), r[g]["batters_with_b_f_above_0.1"], round(r[g]["max_b_f"], 2)) for g in GROUPS}, flush=True)
    d = config.RESULTS_DIR / "phase7"
    d.mkdir(exist_ok=True)
    (d / "postseason_data.json").write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out["counts"])))


if __name__ == "__main__":
    main()
