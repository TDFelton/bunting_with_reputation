"""D288: is the pitch-zone model calibrated on the seasons it was fit on (2023-25), and how far off is it in 2026?

The model is the final one (results/phase3/w200/zone_mix_one_belief_2023_2025.pkl, D212 with the 200-PA belief, D257): fitted on
every located 2023-25 regular-season pitch, zones on 2026's definition (2023-25 re-labeled, D059), season dummies with 2026 coded
as 2025. For each b_f bin (config.TEST1_BIN_EDGES), real minus predicted Heart share in percentage points, for:
  2023-25 on the 2026 definition (what the model was fit on), 2026 (held out), and 2023-25 with Savant's original labels
  (what the gap would have been without re-labeling: the definition change).
Writes results/final/zone_calibration.json (also per season). The figure panel is drawn by phase8_figures.py.
Usage: python scripts/phase8_zone_calibration.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import load  # noqa: E402
from phase1_batter_shifts import jsonable  # noqa: E402
from phase2_test3_one_belief import load_rows  # noqa: E402

OUT = config.RESULTS_DIR / "final" / "zone_calibration.json"
WINDOW = 200                       # the final model's belief window (D257), as the zone model was fitted (phase3_window200_fits.py)


def heart(zone) -> np.ndarray:
    return (np.asarray(zone) == "Heart").astype(float)


def main() -> None:
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    d = load_rows(WINDOW, b0)
    z = pd.read_parquet(config.PITCH_ZONES_FILE, columns=PA_KEY + ["pitch_number", "savant_zone"])
    d = d.merge(z, on=PA_KEY + ["pitch_number"], how="left")
    m = load(config.TEST3_ONE_BELIEF_W200_PKL)
    heart_col = list(config.ZONES).index("Heart")
    d["pred"] = m.predict_proba(d)[:, heart_col]
    d["real"], d["real_savant"] = heart(d["zone"]), heart(d["savant_zone"])
    d["bin"] = pd.cut(d["b_f"], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    groups = {"2023-2025 (fit seasons, 2026 definition)": (d["season"] < 2026, "real"),
              "2026 (held out)": (d["season"] == 2026, "real"),
              "2023-2025 with Savant's original labels": (d["season"] < 2026, "real_savant")}
    out = {"decision": "D288", "model": str(config.TEST3_ONE_BELIEF_W200_PKL.relative_to(config.ROOT)), "belief_window_pas": WINDOW,
           "b0": b0, "bins": list(dict.fromkeys(sorted(d["bin"].unique(), key=lambda s: float(s.strip("(").split(",")[0]))))}
    for name, (rows, col) in groups.items():
        g = d[rows].groupby("bin")
        t = pd.DataFrame({"pitches": g.size(), "real": g[col].mean() * 100, "model": g["pred"].mean() * 100}).loc[out["bins"]]
        out[name] = {"overall": {"pitches": int(rows.sum()), "real": float(d.loc[rows, col].mean() * 100),
                                 "model": float(d.loc[rows, "pred"].mean() * 100)},
                     "by_bin": [dict(bin=b, pitches=int(r.pitches), real=r.real, model=r.model, gap=r.real - r.model) for b, r in t.iterrows()]}
    out["by_season"] = [dict(season=int(s), pitches=len(x), real=x["real"].mean() * 100, real_savant=x["real_savant"].mean() * 100,
                             model=x["pred"].mean() * 100) for s, x in d.groupby("season")]
    OUT.write_text(json.dumps(jsonable(out), indent=1))
    for name in groups:
        print(name, [round(x["gap"], 2) for x in out[name]["by_bin"]], {k: round(v, 2) for k, v in out[name]["overall"].items()})
    for x in out["by_season"]:
        print({k: round(v, 2) for k, v in x.items()})


if __name__ == "__main__":
    main()
