"""Phase 3, D238 (Thomas): P(safe | fair bunt) that responds to third-base depth, which responds to the bunt rate b_f.

Loop in the MDP: bunt -> b_f rises -> the third baseman plays closer -> P(safe) falls -> bunting pays less; b_f fades back
when the hitter swings away. Pieces, all fitted on 2023-25:
  depth   hitter-driven part of D237's third-base depth fit: speed, xwOBA and sqrt(b_f) by runner group (no safe rate: it
          added nothing). Situation terms are left out; they are controls here and in the slope's fit.
  per_ft  log-odds of safe per foot deeper, from grounders under 60 mph in the third-base lane (batters don't choose those),
          controls speed, Strategic, bat side, runners, outs, season.
  beta    0.189 per ft/s (D236).
  levels  sacrifices: level and Strategic effect fitted on real sacrifices with the rest as an offset (as D226). Bunts for a
          hit: the level whose average over the real bunts for a hit equals midpoint_safe's (D227, D230), so only how P(safe)
          varies between hitters and with b_f changes, not its average.
Writes results/phase3/bunt_depth_safe.json; with --strong, per_ft is 0.035 instead of the fitted value (bunt_depth35_safe.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from statsmodels.genmod import families as sm_families  # direct imports: statsmodels.api's tsa is blocked (D223)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_corner_depth as cd  # noqa: E402
from buntrl import config  # noqa: E402
from buntrl.bunt_model import pooled_outcomes, pooled_safe, third_base_depth  # noqa: E402
from buntrl.bunts import BUNT_CLASSES, bunt_class  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

B_F_SHOWN = (0.0, 0.015, 0.05, 0.10, 0.17)


def main() -> None:
    pa, _ = cd.load_pas()
    fit = json.loads((config.PHASE3_RESULTS_DIR / "corner_depth.json").read_text())["depth"]["3b"]
    assert fit["form"] == "sqrt x runners"
    c = {k: v["coef"] for k, v in fit["levels"][2]["coefs"].items()}          # "+ bunt rate": no safe rate
    dep = dict(speed=c["speed"], xwoba=c["xwoba"], sqrt_b_f={g: c[f"sqrt_b_f|{g}"] for g in ("0", "1", "27")},
               speed0=cd.SPEED0, xwoba0=cd.XWOBA0)
    ev = pd.concat([pd.read_parquet(config.DATA_DIR / f"statcast_{y}.parquet", columns=PA_KEY + ["pitch_number", "launch_speed"])
                    for y in cd.FIT + [cd.TEST]])
    g = pd.read_parquet(config.DERIVED_DIR / "test2_grounders.parquet").dropna(subset=["speed", "alignment"])
    g = g.merge(pa[PA_KEY + ["g", "bases", "xwoba", "b_f", *cd.SITUATION]], on=PA_KEY).merge(ev, on=PA_KEY + ["pitch_number"])
    g = g[(g["launch_speed"] < cd.EV_SLOW) & (g["lane"] == "3b")].copy()
    g["depth"] = [third_base_depth(s, v, x, b, dep) for s, v, x, b in zip(g["bases"], g["speed"], g["xwoba"], g["b_f"])]
    slope = cd.safe_test(g, ["depth"], bunts=False)
    dep["per_ft"] = slope["2023-25"]["depth"]["coef"] / 10
    strong = "--strong" in sys.argv
    if strong:
        dep["per_ft"] = config.BUNT_DEPTH_STRONG_PER_10FT / 10

    bt = pd.read_parquet(config.DERIVED_DIR / "bunt_table.parquet")
    f = bt[bt["situation"].isin(["sacrifice", "bunt_for_hit"]) & (bt["bunt_class"] == "bunt_in_play")].dropna(subset=["speed", "alignment"])
    f = f.drop(columns="xwoba").merge(pa[PA_KEY + ["xwoba", "b_f"]], on=PA_KEY)
    f["safe"] = (bunt_class(f["events"].to_numpy()) == "safe").astype(int)
    f["depth"] = [third_base_depth(s, v, x, b, dep) for s, v, x, b in zip(f["base_out_start"], f["speed"], f["xwoba"], f["b_f"])]
    # the same slope on the bunts themselves, for comparison only (bunts for a hit are selected)
    fb = f.merge(pa[PA_KEY + ["g", "stand", *cd.SITUATION]], on=PA_KEY).assign(strategic=lambda t: (t["alignment"] == "Strategic").astype(float))
    own = {k: cd.safe_test(fb[fb["situation"].isin(v)], ["depth"], bunts=True) for k, v in
           {"bunt_for_hit": ["bunt_for_hit"], "sacrifice": ["sacrifice"], "both": ["bunt_for_hit", "sacrifice"]}.items()}
    tr = f[f["season"].isin(config.SIM_FIT_SEASONS)]
    beta, m = config.BUNT_SPEED_SLOPE_SLOW, float(tr["speed"].mean())
    off = beta * (tr["speed"] - m) + dep["per_ft"] * tr["depth"]
    s = tr["situation"] == "sacrifice"
    st = (tr["alignment"] == "Strategic").astype(float)
    x = pd.DataFrame({"level": 1.0, "strategic": st[s]})
    r = cd.GLM(tr["safe"][s].to_numpy(float), x.to_numpy(float), family=sm_families.Binomial(), offset=off[s].to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": tr["batter"][s].to_numpy()})
    mid = json.loads(config.BUNT_MIDPOINT_SAFE_JSON.read_text())
    target = {q["situation"]: q["predicted"] for q in mid["by_situation"]}["bunt_for_hit"]
    base = (off + r.params[1] * st)[~s].to_numpy()
    level = brentq(lambda a: (1 / (1 + np.exp(-(a + base)))).mean() - target, -6, 6)
    adj = dict(level=float(r.params[0]), level_by_situation={"sacrifice": float(r.params[0]), "bunt_for_hit": float(level)},
               strategic=float(r.params[1]), beta=beta, mean_speed=m, depth=dep)
    pooled, si = pooled_outcomes(), BUNT_CLASSES.index("safe")
    old = mid["adjustment"]
    rows = f.assign(new=[pooled_safe(a, b, v, pooled, adj, k, w)[si] for a, b, v, k, w in
                         zip(f["base_out_start"], f["alignment"], f["speed"], f["b_f"], f["xwoba"])],
                    midpoint=[pooled_safe(a, b, v, pooled, old)[si] for a, b, v in zip(f["base_out_start"], f["alignment"], f["speed"])],
                    period=np.where(f["season"] == cd.TEST, "2026", "2023-25"), bin=pd.cut(f["b_f"], [-0.001, 0.01, 0.03, 0.06, 1.0]).astype(str))
    agg = dict(n=("safe", "size"), observed=("safe", "mean"), new=("new", "mean"), midpoint=("midpoint", "mean"))
    out = {"decision": "D238", "adjustment": adj, "strong": strong, "slope_fit_per_10ft": slope, "slope_on_bunts_per_10ft": own, "strategic_se": float(r.bse[1]),
           "by_situation": rows.groupby(["period", "situation"]).agg(**agg).reset_index().to_dict("records"),
           "by_b_f": rows.groupby(["period", "situation", "bin"]).agg(**agg).reset_index().to_dict("records"),
           "implied_empty_normal_xwoba320": {f"{v} ft/s": {f"b_f {b}": float(pooled_safe("___ 0", "Normal", v, pooled, adj, b, 0.320)[si]) for b in B_F_SHOWN}
                                             | {"midpoint_safe": float(pooled_safe("___ 0", "Normal", v, pooled, old)[si])} for v in (25, 27, 29, 30)}}
    (config.BUNT_DEPTH35_SAFE_JSON if strong else config.BUNT_DEPTH_SAFE_JSON).write_text(json.dumps(jsonable(out), indent=1))
    pd.set_option("display.width", 200)
    print(json.dumps(jsonable(dict(adjustment=adj))))
    for k, v in {"slow grounders": slope, **own}.items():
        print(k, {p: {c: round(v[p]["depth"][c], 3) for c in ("coef", "se", "p")} for p in ("2023-25", "2026")}, "2026 gain", v["test_2026"]["gain"], v["test_2026"]["gain_ci"])
    print(pd.DataFrame(out["by_situation"]).round(3).to_string(), "\n", pd.DataFrame(out["by_b_f"]).round(3).to_string())
    print(pd.DataFrame(out["implied_empty_normal_xwoba320"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
