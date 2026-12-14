"""Phase 2 redo, D199 (Thomas, option A): Test 1 with one belief b_f (b_s and rho_s removed).

Same model and protocol as D173 (phase2_test1_select.py), with one belief term instead of two: d = b_f - b0 and
d x speed, one coefficient per season, DerSimonian-Laird shrinkage, belief terms at their centers to predict a later
season. b0 = the 2023-25 league bunt-attempt rate (D136). This equals the two-belief code with b_s = b0 for every hitter
(the b_s term is then identically 0 and is dropped), so the saved AlignmentDraw is called with b_s = b0.
1. Selection: for each rho_f in TEST1_RHO_GRID_EXTENDED (0.0005 up), fit on 2023-24, score 2025 with the center model,
   pick the lowest 2025 log loss per PA (nats). 2026 is not read in this step.
2. Test (once): refit on 2023-25 at the chosen rho_f, score 2026: log loss, calibration by b_f bin.
3. Save the 2023-25 center model as opponent.AlignmentDraw (b0, rho_f; rho_s = None) and check it reproduces step 2.
Writes results/phase2/test1_one_belief_select.csv / .json and alignment_model_one_belief_2023_2025.pkl.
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
from buntrl.opponent import AlignmentDraw, AlignmentModel, dl_shrink, load, save  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402
from phase2_test1_check import GAP  # noqa: E402
from phase2_test1_data import rho_col, test1_rows  # noqa: E402
from phase2_test1_profile import add_extension_columns, per_pa_log_loss  # noqa: E402

TERMS = (GAP, f"{GAP}_x_speed_c")


def with_gap(x: pd.DataFrame, r: float, b0: float) -> pd.DataFrame:
    return x.assign(**{GAP: x[rho_col(r)].to_numpy(float) - b0})


def fit_one(fit: pd.DataFrame, r: float, seasons, b0: float) -> AlignmentModel:
    x = with_gap(fit, r, b0)
    cols = {f"{GAP}_{t}": np.where(x["season"].to_numpy() == t, x[GAP].to_numpy(float), 0.0) for t in seasons}
    m = AlignmentModel(with_b=False, extra=tuple(cols))
    m.fit(x.assign(**cols), groups=x["batter"])
    return m


def shrink(m: AlignmentModel, seasons) -> dict:
    v = np.diag(np.asarray(m.res.cov_params()))
    out = {}
    for term in TERMS:
        suffix = "_x_speed_c" if term.endswith("_x_speed_c") else ""
        idx = [m.names.index(f"{GAP}_{t}{suffix}") for t in seasons]
        r = dl_shrink(m.params[idx], v[idx])
        out[term] = dict(by_season={str(t): dict(est=float(m.params[i]), se=float(np.sqrt(v[i])), shrunk=s)
                                    for t, i, s in zip(seasons, idx, r["shrunk"])},
                         tau2=r["tau2"], q=r["q"], center=r["center"], center_se=r["center_se"])
    return out


def center_model(m: AlignmentModel, sh: dict) -> AlignmentModel:
    cm = copy.copy(m)
    cm.with_b, cm.extra, cm.res = False, (GAP,), None
    cm.names = cm._names()
    by_name = dict(zip(m.names, m.params))
    cm.params = np.array([sh[n]["center"] if n in sh else by_name[n] for n in cm.names])
    return cm


def main() -> None:
    keep_awake()
    rates = sorted(config.TEST1_RHO_GRID_EXTENDED)
    bel = add_extension_columns(pd.read_parquet(config.BELIEFS_GRID_FILE), rates)
    d, _ = test1_rows(bel)
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())

    sel_seasons = tuple(config.TEST1_SELECT_FIT_SEASONS)
    fit = d[d["season"].isin(sel_seasons)].reset_index(drop=True)
    val = d[d["season"] == config.TEST1_SELECT_SEASON].reset_index(drop=True)
    rows = []
    for r in rates:
        m = fit_one(fit, r, sel_seasons, b0)
        sh = shrink(m, sel_seasons)
        cm = center_model(m, sh)
        rows.append(dict(rho_f=r, fit_log_lik=m.llf, converged=m.converged,
                         log_loss_2025_center=float(per_pa_log_loss(cm, with_gap(val, r, b0)).mean()),
                         **{f"center_{k}": v["center"] for k, v in sh.items()},
                         **{f"center_se_{k}": v["center_se"] for k, v in sh.items()},
                         **{f"tau2_{k}": v["tau2"] for k, v in sh.items()}))
        log(f"rho_f {r}: 2025 log loss {rows[-1]['log_loss_2025_center']:.6f}")
    t = pd.DataFrame(rows)
    chosen = float(t.loc[t["log_loss_2025_center"].idxmin(), "rho_f"])
    log(f"chosen on 2025: rho_f = {chosen}")

    seasons = tuple(config.TEST1_FIT_SEASONS)
    fit25 = d[d["season"].isin(seasons)].reset_index(drop=True)
    chk = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    m = fit_one(fit25, chosen, seasons, b0)
    sh = shrink(m, seasons)
    cm = center_model(m, sh)
    x26 = with_gap(chk, chosen, b0)
    p26 = cm.predict_proba(x26)
    loss26 = float(per_pa_log_loss(cm, x26).mean())
    bins = pd.cut(chk[rho_col(chosen)], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    calib = (pd.DataFrame({"bin": bins, "pred": p26, "actual": chk["strategic"]})
             .groupby("bin").agg(pas=("pred", "size"), predicted=("pred", "mean"), actual=("actual", "mean")))
    calib["gap"] = calib["actual"] - calib["predicted"]

    draw = AlignmentDraw(cm, b0=b0, rho_f=chosen, rho_s=None, fit_seasons=seasons)
    c2 = chk.assign(b_f=chk[rho_col(chosen)], b_s=b0)
    p = np.clip(draw.p_strategic(c2), config.PROB_CLIP, 1 - config.PROB_CLIP)
    y = chk["strategic"].to_numpy(float)
    draw_loss = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    save(draw, config.ALIGNMENT_MODEL_ONE_BELIEF_FILE)
    reload_diff = float(np.abs(load(config.ALIGNMENT_MODEL_ONE_BELIEF_FILE).p_strategic(c2) - draw.p_strategic(c2)).max())

    old = json.loads(config.TEST1_SELECT_JSON.read_text())["test_2026"]
    out = {"decision": "D199", "b0": b0, "grid": rates,
           "selection": dict(fit_seasons=list(sel_seasons), validation_season=config.TEST1_SELECT_SEASON,
                             fit_rows=len(fit), validation_rows=len(val), all_converged=bool(t["converged"].all()),
                             chosen_rho_f=chosen, chosen_at_grid_end=chosen in (rates[0], rates[-1])),
           "test_2026": dict(fit_seasons=list(seasons), rows=len(chk), rho_f=chosen, log_loss=loss26,
                             predicted=float(p26.mean()), actual=float(chk["strategic"].mean()),
                             by_b_f_bin=calib.reset_index().to_dict("records"), shrinkage=sh),
           "two_belief_D173_2026_log_loss": float(old["log_loss"]),
           "saved_draw": dict(file=str(config.ALIGNMENT_MODEL_ONE_BELIEF_FILE.name), log_loss_2026=draw_loss,
                              reproduces_test=abs(draw_loss - loss26) < 1e-6, reload_max_abs_diff=reload_diff,
                              call_with="b_s = b0 for every hitter")}
    t.to_csv(config.TEST1_ONE_BELIEF_CSV, index=False)
    config.TEST1_ONE_BELIEF_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(t.to_string())
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
