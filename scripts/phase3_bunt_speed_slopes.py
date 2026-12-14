"""Phase 3, D223 (Thomas, D221 option 2): how P(safe) rises with speed, for fair bunts for a hit and for ground balls.

Batter-clustered logits on 2023-25 regular-season rows from Test 2's tables (D176, D180):
  bunts     : fair bunts in bunt-for-a-hit situations, safe ~ speed + outs + Strategic + batter hand
  grounders : all ground balls, safe ~ speed + Strategic + batter hand + season (pre-swing controls only, D180)
  grounders, third-base lane : the same on grounders in the 3B lane (spray below -30 degrees, D156), closest to bunts
Speed in ft/s, centered at each table's mean; the coefficient is the change in log-odds of safe per ft/s.
Writes results/phase3/bunt_speed_slopes.json.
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


def fit(d: pd.DataFrame, formula: str) -> dict:
    d = d.assign(speed_c=d["speed"] - d["speed"].mean())
    m = smf.logit(formula, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["batter"]})
    p = d["safe"].mean()
    return dict(n=int(m.nobs), batters=int(d["batter"].nunique()), safe_rate=float(p), mean_speed=float(d["speed"].mean()),
                speed_coef=float(m.params["speed_c"]), speed_se=float(m.bse["speed_c"]), speed_p=float(m.pvalues["speed_c"]),
                # change in P(safe) per ft/s at the sample's mean rate (inferred approximation p (1 - p) beta)
                per_ft_s_at_mean=float(p * (1 - p) * m.params["speed_c"]))


def main() -> None:
    seasons = list(config.SIM_FIT_SEASONS)
    b = pd.read_parquet(config.DERIVED_DIR / "test2_bunts.parquet")
    b = b[b["season"].isin(seasons) & (b["situation"] == "bunt_for_hit") & b["speed"].notna()]
    g = pd.read_parquet(config.DERIVED_DIR / "test2_grounders.parquet")
    g = g[g["season"].isin(seasons) & g["speed"].notna()]
    out = {"decision": "D223", "seasons": seasons,
           "bunts_for_hit": fit(b, "safe ~ speed_c + C(outs) + strategic + C(stand)"),
           "grounders_all": fit(g, "safe ~ speed_c + strategic + C(stand) + C(season)"),
           "grounders_3b_lane": fit(g[g["lane"] == "3b"], "safe ~ speed_c + strategic + C(stand) + C(season)")}
    config.BUNT_SPEED_SLOPES_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
