"""Phase 2, substep 2.1d (D174): save Test 1's alignment piece, the MDP's p(f' | b_f', b_s, x, base-out').

Rebuilds D173's 2023-25 center model at the chosen rho_f (read from TEST1_SELECT_JSON), wraps it in
opponent.AlignmentDraw (raw b_f and b_s in; b = b_s - b0 and d = b_f - b_s built inside) and saves it. Checks:
the saved piece reproduces D173's 2026 log loss, and reloads to identical predictions. This is the validation version;
Phase 3 refits it on 2023-26 (A1, D171).
Writes results/phase2/alignment_model_2023_2025.pkl and .json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.opponent import AlignmentDraw, load, save  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_profile import add_extension_columns  # noqa: E402
from phase2_test1_select import centered_fit  # noqa: E402


def main() -> None:
    sel = json.loads(config.TEST1_SELECT_JSON.read_text())
    rho_f = float(sel["selection"]["chosen_rho_f"])
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), [rho_f, config.RHO_S])
    d, _ = test1_rows(bel)
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    seasons = tuple(config.TEST1_FIT_SEASONS)
    fit = d[d["season"].isin(seasons)].reset_index(drop=True)
    _, sh, cm = centered_fit(fit, rho_f, seasons, b0)
    draw = AlignmentDraw(cm, b0=b0, rho_f=rho_f, rho_s=config.RHO_S, fit_seasons=seasons)

    chk = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    chk = chk.assign(b_f=chk[rho_col(rho_f)], b_s=chk[rho_col(config.RHO_S)])
    p = np.clip(draw.p_strategic(chk), config.PROB_CLIP, 1 - config.PROB_CLIP)
    y = chk["strategic"].to_numpy(float)
    loss = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    save(draw, config.ALIGNMENT_MODEL_VALIDATION_FILE)
    again = load(config.ALIGNMENT_MODEL_VALIDATION_FILE)
    reload_max_diff = float(np.abs(again.p_strategic(chk) - draw.p_strategic(chk)).max())
    out = {"rho_f": rho_f, "rho_s": config.RHO_S, "b0": b0, "fit_seasons": list(seasons), "fit_rows": len(fit),
           "belief_centers": {k: dict(center=v["center"], center_se=v["center_se"], tau2=v["tau2"]) for k, v in sh.items()},
           "parameters": len(cm.params),
           "check_2026_log_loss": loss, "d173_2026_log_loss": float(sel["test_2026"]["log_loss"]),
           "reproduces_d173": abs(loss - float(sel["test_2026"]["log_loss"])) < 1e-6,
           "reload_max_abs_diff": reload_max_diff,
           "inputs": "b_f, b_s (shares of PAs), speed (ft/s), xwoba, stand, lineup_slot, base_out, inning, score_diff, season",
           "note": "validation version (2023-25); Phase 3 refits on 2023-26 (A1) and averages inning, score and "
                   "lineup-slot situations as PLAN Test 1 step 6 says"}
    config.ALIGNMENT_MODEL_CHECKS_JSON.write_text(json.dumps(jsonable(out), indent=1))
    log("saved")
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
