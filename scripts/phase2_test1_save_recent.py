"""Phase 2 redo, D211: save the MDP's alignment piece, the recent-window defense response as of the end of 2026.

One logit on all regular-season PAs 2023-2026 with the belief pair split by recency (D209): d x 1[PA in the last
TEST1_RESPONSE_CHOSEN_W days with games of 2026] and d x 1[older], each with x speed; b_f = the batter's bunt share over
his last 300 PAs (D208), d = b_f - b0. The saved model keeps only the recent pair, renamed to the single gap term, and
is wrapped in opponent.AlignmentDraw (call with b_s = b0, rho_f = 1/300), so mdp.py uses it unchanged. Checks: the saved
piece reproduces the fitted model's predictions with the recent pair switched on, and reloads identically.
Writes results/phase2/alignment_model_recent_2026.pkl and .json.
"""
import copy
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
from phase2_test1_check import GAP  # noqa: E402
from phase2_test1_data import rho_col  # noqa: E402
from phase2_test1_response_window import OLDER, RECENT, load_rows, recent_fit, recent_predict  # noqa: E402


def main() -> None:
    d, r = load_rows(config.TEST1_RESPONSE_BELIEF_WINDOW)
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    w = config.TEST1_RESPONSE_CHOSEN_W
    m = recent_fit(d.reset_index(drop=True), r, b0, w)
    days = np.sort(d["play_date"].unique())
    cm = copy.copy(m)
    cm.extra, cm.res = (GAP,), None
    cm.names = cm._names()
    by = dict(zip(m.names, m.params))
    ren = {GAP: RECENT, f"{GAP}_x_speed_c": f"{RECENT}_x_speed_c"}
    cm.params = np.array([by[ren.get(n, n)] for n in cm.names])
    draw = AlignmentDraw(cm, b0=b0, rho_f=r, rho_s=None, fit_seasons=m.seasons)
    s26 = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    direct = recent_predict(m, s26, r, b0)
    via = np.clip(draw.p_strategic(s26.assign(b_f=s26[rho_col(r)], b_s=b0)), config.PROB_CLIP, 1 - config.PROB_CLIP)
    save(draw, config.ALIGNMENT_MODEL_RECENT_FILE)
    again = load(config.ALIGNMENT_MODEL_RECENT_FILE)
    out = {"decision": "D211", "belief_window_pas": config.TEST1_RESPONSE_BELIEF_WINDOW, "rho_f_mdp": r, "b0": b0,
           "recent_days_with_games": w, "recent_from": str(pd.Timestamp(days[-w]).date()),
           "recent_to": str(pd.Timestamp(days[-1]).date()), "rows": len(d), "converged": m.converged,
           "recent_pair": {"d": by[RECENT], "d_x_speed_c": by[f"{RECENT}_x_speed_c"]},
           "older_pair": {"d": by[OLDER], "d_x_speed_c": by[f"{OLDER}_x_speed_c"]},
           "speed_mean": m.speed_mean,
           "reproduces_fit_max_abs_diff": float(np.abs(direct - via).max()),
           "reload_max_abs_diff": float(np.abs(again.p_strategic(s26.assign(b_f=s26[rho_col(r)], b_s=b0))
                                               - draw.p_strategic(s26.assign(b_f=s26[rho_col(r)], b_s=b0))).max()),
           "call_with": "b_f = last-300-PA bunt share, b_s = b0"}
    config.ALIGNMENT_MODEL_RECENT_JSON.write_text(json.dumps(jsonable(out), indent=1))
    log("saved")
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
