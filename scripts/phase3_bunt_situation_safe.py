"""Phase 3, D225 (Thomas, option 2 after the pooled_safe gate): P(safe | fair bunt) with its own level for sacrifices and
for bunts for a hit, the speed slope and the Strategic effect shared.

Why: D224's single level predicted sacrifices safe 28.5% of the time against 20.3% observed (bunts for a hit the other
way), and the pooled_safe gate found real bunts in model-says-bunt states worth -0.030 runs against +0.020 predicted.
Logit on the same 2023-25 fair bunts as D224: safe ~ 1[sacrifice] + 1[bunt for hit] + strategic + offset, offset
beta (speed - mean speed), beta fixed at the third-base-side grounder slope (D223). Batter-clustered SEs.
Reports observed vs. predicted safe rates by situation and by speed tercile, and implied rates at 25-30 ft/s.
Writes results/phase3/bunt_situation_safe.json.

--sacrifice-level (D226, Thomas option 1): fit level and Strategic on sacrifices only (bunts for a hit's outcomes are
selected, D221/D224) and use that one level for both situations; writes results/phase3/bunt_sacrifice_safe.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.genmod import families as sm_families  # direct imports: statsmodels.api's tsa is blocked (D223)
from statsmodels.genmod.generalized_linear_model import GLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bunt_model import pooled_outcomes, pooled_safe  # noqa: E402
from buntrl.bunts import BUNT_CLASSES, bunt_class  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402

GROUPS = ("sacrifice", "bunt_for_hit")


def main() -> None:
    beta = float(json.loads(config.BUNT_SPEED_SLOPES_JSON.read_text())["grounders_3b_lane"]["speed_coef"])
    bt = pd.read_parquet(config.DERIVED_DIR / "bunt_table.parquet")
    f = bt[bt["season"].isin(config.SIM_FIT_SEASONS) & bt["situation"].isin(GROUPS)
           & (bt["bunt_class"] == "bunt_in_play")].dropna(subset=["speed", "alignment"]).copy()
    f["safe"] = (bunt_class(f["events"].to_numpy()) == "safe").astype(int)
    m = float(f["speed"].mean())
    sac_only = "--sacrifice-level" in sys.argv
    fit = f[f["situation"] == "sacrifice"] if sac_only else f
    groups = ("sacrifice",) if sac_only else GROUPS
    x = np.column_stack([(fit["situation"] == g).to_numpy(float) for g in groups]
                        + [(fit["alignment"] == "Strategic").to_numpy(float)])
    r = GLM(fit["safe"].to_numpy(), x, family=sm_families.Binomial(), offset=(beta * (fit["speed"] - m)).to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": fit["batter"].to_numpy()})
    k = len(groups)
    if sac_only:   # one level for every non-squeeze fair bunt (pooled_safe reads adj["level"])
        adj = dict(level=float(r.params[0]), strategic=float(r.params[1]), beta=beta, mean_speed=m)
    else:
        adj = dict(level_by_situation={g: float(r.params[i]) for i, g in enumerate(groups)},
                   strategic=float(r.params[k]), beta=beta, mean_speed=m)
    pooled = pooled_outcomes()
    si = BUNT_CLASSES.index("safe")
    f["pred"] = [pooled_safe(s, a, v, pooled, adj)[si] for s, a, v in zip(f["base_out_start"], f["alignment"], f["speed"])]
    f["tercile"] = pd.qcut(f["speed"], 3, labels=["slow", "mid", "fast"])
    agg = dict(n=("safe", "size"), observed=("safe", "mean"), predicted=("pred", "mean"))
    by_sit_tercile = f.groupby(["situation", "tercile"], observed=True).agg(**agg).reset_index()
    out = {"decision": "D226" if sac_only else "D225", "fair_bunts": len(f), "fit_bunts": len(fit), "adjustment": adj,
           "se": dict({g: float(r.bse[i]) for i, g in enumerate(groups)}, strategic=float(r.bse[k])),
           "observed_safe": float(f["safe"].mean()),
           "by_situation": f.groupby("situation").agg(**agg).reset_index().to_dict("records"),
           "by_speed_tercile": f.groupby("tercile", observed=True).agg(**agg).reset_index().to_dict("records"),
           "by_situation_and_tercile": by_sit_tercile.to_dict("records"),
           # Normal alignment; "1__ 0" is a sacrifice state, "___ 0" a bunt-for-a-hit state
           "implied_normal": {g: {f"{v} ft/s": float(pooled_safe(s, "Normal", v, pooled, adj)[si]) for v in (25, 27, 29, 30)}
                              for g, s in (("sacrifice", "1__ 0"), ("bunt_for_hit", "___ 0"))}}
    path = config.BUNT_SACRIFICE_SAFE_JSON if sac_only else config.BUNT_SITUATION_SAFE_JSON
    if sac_only and "--midpoint" in sys.argv:
        # D227 (Thomas, after D226): bunts for a hit get a level halfway (log-odds) between the sacrifice level (all
        # selection, D226) and their own observed level (all skill), i.e. half of the observed edge is taken as
        # repeatable. Their own level: intercept-only logit on bunt-for-a-hit fair bunts with the Strategic effect and
        # speed slope fixed at the sacrifice fit's (offset), so the two levels differ only in the intercept.
        h = f[f["situation"] == "bunt_for_hit"]
        off = (beta * (h["speed"] - m) + adj["strategic"] * (h["alignment"] == "Strategic")).to_numpy()
        rh = GLM(h["safe"].to_numpy(), np.ones((len(h), 1)), family=sm_families.Binomial(), offset=off).fit(
            cov_type="cluster", cov_kwds={"groups": h["batter"].to_numpy()})
        own = float(rh.params[0])
        w = 0.5
        if "--target" in sys.argv:
            # D229 (Thomas, sweep): the weight w on the own level (0 = sacrifice level, 1 = own level) whose average
            # predicted safe rate over the real bunt-for-a-hit fair bunts equals the target (bisection; the average
            # rises with w).
            target = float(sys.argv[sys.argv.index("--target") + 1])
            def avg(wt):
                a = dict(adj, level_by_situation={"sacrifice": adj["level"], "bunt_for_hit": (1 - wt) * adj["level"] + wt * own})
                return float(np.mean([pooled_safe(s, al, v, pooled, a)[si] for s, al, v in
                                      zip(h["base_out_start"], h["alignment"], h["speed"])]))
            lo_w, hi_w = 0.0, 1.0
            for _ in range(40):
                w = (lo_w + hi_w) / 2
                lo_w, hi_w = (w, hi_w) if avg(w) < target else (lo_w, w)
            w = (lo_w + hi_w) / 2
        mid = (1 - w) * adj["level"] + w * own
        adj = dict(adj, level_by_situation={"sacrifice": adj["level"], "bunt_for_hit": mid})
        f["pred"] = [pooled_safe(s, a, v, pooled, adj)[si] for s, a, v in zip(f["base_out_start"], f["alignment"], f["speed"])]
        out.update(decision="D229" if "--target" in sys.argv else "D227", weight_on_own_level=w, adjustment=adj,
                   bunt_for_hit_own_level=own, bunt_for_hit_own_level_se=float(rh.bse[0]),
                   by_situation=f.groupby("situation").agg(**agg).reset_index().to_dict("records"),
                   implied_normal={g: {f"{v} ft/s": float(pooled_safe(s, "Normal", v, pooled, adj)[si]) for v in (25, 27, 29, 30)}
                                   for g, s in (("sacrifice", "1__ 0"), ("bunt_for_hit", "___ 0"))})
        out.pop("by_situation_and_tercile", None)
        path = config.BUNT_MIDPOINT_SAFE_JSON
        if "--target" in sys.argv:
            path = config.bunt_target_safe_json(float(sys.argv[sys.argv.index("--target") + 1]))
    path.write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
