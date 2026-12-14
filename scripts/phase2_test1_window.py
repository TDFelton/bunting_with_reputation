"""Phase 2 redo, D207 (Thomas): beliefs from each batter's most recent N PAs (a rolling window, across seasons).

Compares window lengths TEST1_WINDOW_GRID (and the exponential beliefs at TEST1_WINDOW_EXP_REF for reference) on the
same test as D173 / D200: the one-belief alignment model (gap d = b - b0, d x speed, season coefficients shrunk to their
center) fit on 2023-24 and scored on 2025 (2026 not read). Reports overall 2025 log loss per PA (nats) and predicted vs.
actual Strategic by recent-bunting band (bins on b_f at TEST1_CALIB_REF_RHO, one common measure, D201).
Writes data/derived/beliefs_window.parquet (window beliefs entering every regular-season PA) and
results/phase2/test1_window_select.csv.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import AlignmentModel, window_beliefs  # noqa: E402
from phase1_batter_shifts import log  # noqa: E402
from phase2_test1_check import GAP  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_one_belief import shrink  # noqa: E402
from phase2_test1_profile import add_extension_columns  # noqa: E402


def win_col(n: int) -> str:
    return f"bw_{n}"


def build_window_beliefs(b0: float) -> pd.DataFrame:
    h = pd.read_parquet(config.BUNT_HISTORY_FILE).sort_values(["batter", "seq"]).reset_index(drop=True)
    out = h[PA_KEY].copy()
    for n in config.TEST1_WINDOW_GRID:
        out[win_col(n)] = window_beliefs(h["batter"].to_numpy(), h["bunt_attempt"].to_numpy(), n, b0)
    out.to_parquet(config.BELIEFS_WINDOW_FILE)
    return out


def fit_col(fit: pd.DataFrame, col: str, seasons, b0: float):
    x = fit.assign(**{GAP: fit[col].to_numpy(float) - b0})
    cols = {f"{GAP}_{t}": np.where(x["season"].to_numpy() == t, x[GAP].to_numpy(float), 0.0) for t in seasons}
    m = AlignmentModel(with_b=False, extra=tuple(cols))
    m.fit(x.assign(**cols), groups=x["batter"])
    sh = shrink(m, seasons)
    cm = copy.copy(m)
    cm.with_b, cm.extra, cm.res = False, (GAP,), None
    cm.names = cm._names()
    by = dict(zip(m.names, m.params))
    cm.params = np.array([sh[n]["center"] if n in sh else by[n] for n in cm.names])
    return m, sh, cm


def main() -> None:
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    win = build_window_beliefs(b0)
    exp_refs = sorted(set(config.TEST1_WINDOW_EXP_REF) | {config.TEST1_CALIB_REF_RHO})
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), exp_refs).merge(win, on=PA_KEY, how="left")
    d, _ = test1_rows(bel)
    seasons = tuple(config.TEST1_SELECT_FIT_SEASONS)
    fit = d[d["season"].isin(seasons)].reset_index(drop=True)
    val = d[d["season"] == config.TEST1_SELECT_SEASON].reset_index(drop=True)
    y = val["strategic"].to_numpy(float)
    bins = pd.cut(val[rho_col(config.TEST1_CALIB_REF_RHO)], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    cands = [("window", n, win_col(n)) for n in config.TEST1_WINDOW_GRID] + \
            [("exponential", r, rho_col(r)) for r in config.TEST1_WINDOW_EXP_REF]
    rows = []
    for kind, val_, col in cands:
        m, sh, cm = fit_col(fit, col, seasons, b0)
        p = np.clip(cm.predict_proba(val.assign(**{GAP: val[col].to_numpy(float) - b0})), config.PROB_CLIP, 1 - config.PROB_CLIP)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        row = dict(kind=kind, n_or_rho=val_, converged=m.converged, log_loss_2025=float(ll.mean()),
                   center_d=sh[GAP]["center"], center_d_x_speed=sh[f"{GAP}_x_speed_c"]["center"])
        for b, g in pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin"):
            row[f"pred {b}"], row[f"actual {b}"] = g["p"].mean(), g["y"].mean()
        rows.append(row)
        log(f"{kind} {val_}: 2025 log loss {row['log_loss_2025']:.6f}")
    t = pd.DataFrame(rows)
    t.to_csv(config.TEST1_WINDOW_CSV, index=False)
    print(t.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
