"""PLAN 1.5c-1: the take model, P(ball, called strike, hit-by-pitch | zone, count), fitted on 2023-2025 (A9).

Zone x count cell rates with no batter features (D082), each cell shrunk toward its zone's rates by D084's empirical
Bayes rule (pitch_models.CellRates). A class with no pitches anywhere in a zone is impossible there and its rate is
exactly 0: in 2023-2025 that is only a hit-by-pitch on a Heart take (D102). Data: the takes among D081's pitches,
including the 3,051 without a speed, since the model uses no batter features (D102). 2026 is never read.

Checks, written to the JSON:
  - the takes and their class totals match 1.5a's data summary
  - every cell's rates sum to 1, and which (zone, class) rates are exactly 0
  - the fitted strength k and whether it sits on a search bound; how far shrinkage moves each cell from its raw rates
  - Fringe's called-strike share by season (the gap PLAN's A4 note flags; 1.8 compares it with 2026, D101)
  - in-sample log loss against zone-only rates
  - regression: the 1.5b swing and swing-result cell tables, refitted on 2023-24 with today's CellRates, give the
    prior strength stored in batter_shifts_v2.json (the impossible-class change must not touch them)

Writes results/phase1/take_model.json and take_model_rates.csv.
Usage: python scripts/phase1_take_model.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.pitch_models import COUNTS, CellRates, cell_index, pitch_log_loss, swing_away_pitches  # noqa: E402
from phase1_batter_shifts import MODELS, batter_features, jsonable, load, model_inputs  # noqa: E402

CLASSES = list(config.TAKE_RESULT_CLASSES)


def main() -> None:
    p = swing_away_pitches(config.SIM_FIT_SEASONS)
    summary = json.loads(config.SWING_AWAY_DATA_SUMMARY_FILE.read_text())["fit_set"]
    assert len(p) == summary["pitches"] and p["action"].value_counts().to_dict() == summary["actions"], "not 1.5a's pitches"
    t = p[p["action"] == "take"].reset_index(drop=True)
    assert t["result"].value_counts().to_dict() == summary["take_results"], "not 1.5a's takes"
    t["cell"] = cell_index(t["zone"], t["count"])
    y = t["result"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    m = CellRates(len(CLASSES)).fit(t, y)
    n = m.counts.sum(axis=1)
    raw = m.counts / n[:, None]
    zones = np.repeat(config.ZONES, len(COUNTS))
    table = pd.DataFrame({"zone": zones, "count": COUNTS * len(config.ZONES), "takes": n.astype(int)})
    for j, c in enumerate(CLASSES):
        table[f"n_{c}"] = m.counts[:, j].astype(int)
        table[f"raw_{c}"] = raw[:, j]
        table[f"p_{c}"] = m.rates[:, j]

    move = np.abs(m.rates - raw).max(axis=1)
    zone_idx = t["cell"].to_numpy() // len(COUNTS)
    zone_rates = np.vstack([m.counts[np.repeat(np.arange(len(config.ZONES)), len(COUNTS)) == z].sum(axis=0)
                            for z in range(len(config.ZONES))])
    zone_rates = zone_rates / zone_rates.sum(axis=1, keepdims=True)
    fringe = t[t["zone"] == "Fringe"]

    # Regression: 1.5b's cell tables (2023-24, no-speed pitches dropped) refitted with today's CellRates.
    stored = json.loads(config.BATTER_SHIFTS_FILE.read_text())["models"]
    q = load(False)
    feats, _ = batter_features(q)
    train_pitches = q[~q["test"]].groupby("batter").size()
    regression = {}
    for name in MODELS:
        k_now = model_inputs(name, q, feats, train_pitches).base.k
        regression[name] = {"k_now": k_now, "k_stored": stored[name]["base"]["prior_strength_k"],
                            "abs_difference": abs(k_now - stored[name]["base"]["prior_strength_k"])}

    out = {"data": {"takes": len(t), "takes_without_speed": int(t["speed"].isna().sum()),
                    "batters": int(t["batter"].nunique()), "seasons": list(config.SIM_FIT_SEASONS),
                    "class_totals": dict(zip(CLASSES, m.counts.sum(axis=0).astype(int)))},
           "prior_strength_k": m.k, "k_at_search_bound": m.k_at_bound,
           "rows_sum_to_one_max_error": np.abs(m.rates.sum(axis=1) - 1).max(),
           "rates_exactly_zero": sorted({(z, c) for z, row in zip(zones, m.rates) for c, r in zip(CLASSES, row) if r == 0}),
           "shrinkage": {"largest_move_from_raw": move.max(),
                         "largest_move_cell": f"{zones[move.argmax()]} {COUNTS[move.argmax() % len(COUNTS)]}",
                         "smallest_cells": table.nsmallest(5, "takes")[["zone", "count", "takes"]].to_dict("records")},
           "fringe_called_strike_share_by_season": fringe.groupby("season")["result"]
                                                         .apply(lambda s: (s == "called_strike").mean()).to_dict(),
           "in_sample_mean_log_loss": {"cells": pitch_log_loss(m.rates[t["cell"].to_numpy()], y).mean(),
                                       "zone_only": pitch_log_loss(zone_rates[zone_idx], y).mean()},
           "regression_1_5b_cell_tables": regression}
    assert out["rows_sum_to_one_max_error"] < 1e-12
    assert out["rates_exactly_zero"] == [("Heart", "hit_by_pitch")], out["rates_exactly_zero"]
    assert all(r["abs_difference"] < 1e-3 for r in regression.values()), regression

    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TAKE_MODEL_RATES_FILE, index=False)
    config.TAKE_MODEL_FILE.write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
