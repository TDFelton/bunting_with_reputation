"""PLAN 1.5c-4: in-sample checks of the three swing-away pitch models together, on 2023-2025 (D107).

The models are loaded through buntrl.swing_away, as the simulator will load them, with each hitter's
similar-hitters posterior shifts (the main version, D107 Q8). For every 2023-2025 fitting pitch (D081's selection,
no-speed pitches dropped as in the shift fits) the predicted class probabilities are compared with what happened:
  swing model   P(swing) on every pitch
  result model  P(whiff, foul, in play) on swings
  take model    P(ball, called strike, hit-by-pitch) on takes
grouped by zone, by count, and (swing and result models) by decile of the hitter's shift in the pitch's zone: the
swing shift, or the whiff shift for the result model. Deciles are over the 2023-2025 hitters, zone by zone.
A shift that fails to reproduce its own fitting data shows up as a gap; in sample, shrinkage should leave small
gaps, largest at the extreme deciles. se is the binomial SE of the actual rate at the predicted rate, ignoring that
a hitter's pitches are correlated, so |z| is a scale, not a test. 2026 is never read.

Writes results/phase1/swing_away_calibration.csv and swing_away_checks.json.
Usage: python scripts/phase1_swing_away_checks.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.pitch_models import COUNTS  # noqa: E402
from buntrl.swing_away import CLASSES, TAKE_CLASSES, batter_thetas, load as load_model  # noqa: E402
from phase1_batter_shifts import jsonable, load  # noqa: E402


def table(model: str, classes, y: np.ndarray, pred: np.ndarray, groups: dict) -> pd.DataFrame:
    """Actual vs. predicted rate of each class within each group. y: class index per pitch; pred: (pitches, K)."""
    rows = []
    for grouping, g in groups.items():
        for k, c in enumerate(classes):
            df = pd.DataFrame({"g": g, "actual": (y == k).astype(float), "pred": pred[:, k]})
            agg = df.groupby("g", observed=True).agg(pitches=("actual", "size"), actual=("actual", "mean"),
                                                    predicted=("pred", "mean")).reset_index()
            rows.append(agg.rename(columns={"g": "group"}).assign(model=model, **{"class": c}, grouping=grouping))
    out = pd.concat(rows, ignore_index=True)
    out["diff"] = out["actual"] - out["predicted"]
    out["se"] = np.sqrt(out["predicted"] * (1 - out["predicted"]) / out["pitches"])
    out["z"] = np.where(out["se"] > 0, out["diff"] / out["se"].where(out["se"] > 0, 1), 0.0)
    return out[["model", "class", "grouping", "group", "pitches", "actual", "predicted", "diff", "se", "z"]]


def main() -> None:
    p = load(False)
    model = load_model()
    th = batter_thetas("similar")
    assert th["swing"].index.equals(th["result"].index)
    batters = th["swing"].index.to_numpy()
    probs = model.probs(th["swing"].to_numpy(), th["result"].to_numpy())
    b = np.searchsorted(batters, p["batter"].to_numpy())
    assert (batters[b] == p["batter"].to_numpy()).all(), "a fitting pitch's hitter has no shift"
    cell = p["cell"].to_numpy()
    zone_i = cell // len(COUNTS)
    zone = pd.Categorical(np.asarray(config.ZONES)[zone_i], categories=config.ZONES)

    def decile(theta: np.ndarray, j: int) -> np.ndarray:
        """Each pitch's decile (1-10) of its hitter's shift in the pitch's zone; deciles over hitters, per zone."""
        n_zones = len(config.ZONES)
        d = np.column_stack([pd.qcut(theta[:, z * j], 10, labels=False) + 1 for z in range(n_zones)])
        return d[b, zone_i]

    parts, checks = [], {"pitches": len(p), "batters": len(batters)}
    is_swing = (p["action"] == "swing").to_numpy()
    y = (~is_swing).astype(int)                                     # 0 = swing, 1 = take
    pred = np.column_stack([probs["swing"][b, cell], 1 - probs["swing"][b, cell]])
    parts.append(table("swing", CLASSES["swing"], y, pred, {"zone": zone, "count": p["count"].to_numpy(),
                                                            "shift_decile": decile(th["swing"].to_numpy(), 1)}))

    s = p[is_swing]
    y = s["result"].map({c: i for i, c in enumerate(CLASSES["result"])}).to_numpy()
    assert not np.isnan(y.astype(float)).any()
    pred = probs["result"][b[is_swing], cell[is_swing]]
    parts.append(table("result", CLASSES["result"], y, pred,
                       {"zone": zone[is_swing], "count": s["count"].to_numpy(),
                        "whiff_shift_decile": decile(th["result"].to_numpy(), 2)[is_swing]}))

    t = p[~is_swing]
    y = t["result"].map({c: i for i, c in enumerate(TAKE_CLASSES)}).to_numpy()
    assert not np.isnan(y.astype(float)).any()
    parts.append(table("take", TAKE_CLASSES, y, model.take_rates[cell[~is_swing]],
                       {"zone": zone[~is_swing], "count": t["count"].to_numpy()}))

    cal = pd.concat(parts, ignore_index=True)
    checks["largest_gaps"] = {f"{m}/{g}": {"max_abs_diff": d["diff"].abs().max(), "max_abs_z": d["z"].abs().max(),
                                           "at": d.loc[d["diff"].abs().idxmax(), ["class", "group"]].astype(str).tolist()}
                              for (m, g), d in cal.groupby(["model", "grouping"])}
    checks["overall"] = {f"{m}/{c}": {v: float(np.average(d[v], weights=d["pitches"])) for v in ("actual", "predicted")}
                         for (m, c), d in cal[cal["grouping"] == "zone"].groupby(["model", "class"])}
    checks["probabilities"] = {"swing_in_0_1": bool(((probs["swing"] > 0) & (probs["swing"] < 1)).all()),
                               "result_rows_sum_max_error": float(np.abs(probs["result"].sum(axis=-1) - 1).max()),
                               "take_rows_sum_max_error": float(np.abs(model.take_rates.sum(axis=1) - 1).max())}
    assert checks["probabilities"]["swing_in_0_1"]
    assert max(checks["probabilities"]["result_rows_sum_max_error"], checks["probabilities"]["take_rows_sum_max_error"]) < config.ROW_SUM_TOL

    cal.to_csv(config.SWING_AWAY_CALIBRATION_FILE, index=False)
    config.SWING_AWAY_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1))
    print(json.dumps(jsonable(checks), indent=1))


if __name__ == "__main__":
    main()
