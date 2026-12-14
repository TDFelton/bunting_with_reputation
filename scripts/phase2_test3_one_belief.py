"""Phase 2 redo, D212: Test 3's zone mix with one belief, b_f = the batter's bunt share over his last 300 PAs (D208).

opponent.ZoneMix with its single belief column b = b_f - b0 (no extra terms; divided by its SD before the ridge
penalty; no interactions, B5), the 1.8a controls and season dummies (2026 coded as 2025), fit on every located 2023-25
regular-season pitch with an as-of speed; penalty tuned on an inner batter hold-out (as D186). Fitted on 2023-25 only:
the pitch-zone pieces stay on 2023-25 (D204). mdp.zone_by_b_f reads a model with no extra terms as b = b_f - b0.
Outputs on a seeded sample of fitting pitches: mean zone shares at b_f = 0 and at ZONE_B_REFERENCE (Delta h), the slope
per TEST3_SLOPE_STEP, and one bunt's change (b_f -> b_f + (1 - b_f) / 300). 2026 check: log loss per pitch and zone
shares by b_f bin. No jackknife here (CIs can be added for the report).
Writes results/phase2/zone_mix_one_belief_2023_2025.pkl and test3_one_belief.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import ZoneMix, save  # noqa: E402
from buntrl.pitch_models import pitch_log_loss  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402


def load_rows(n: int, b0: float) -> pd.DataFrame:
    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("group", "==", "regular")],
                         columns=PA_KEY + ["pitch_number", "season", "batter", "zone", "count", "base_out", "inning",
                                           "stand", "p_throws", "lineup_slot"])
    pt = pt[pt["zone"].notna()]
    win = pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + [f"bw_{n}"]).rename(columns={f"bw_{n}": "b_f"})
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("group", "==", "regular")], columns=PA_KEY + ["score_diff"])
    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"])
    d = pt.merge(win, on=PA_KEY, how="left").merge(pa, on=PA_KEY, how="left").merge(feats, on=PA_KEY, how="left")
    assert d["b_f"].notna().all() and d["score_diff"].notna().all() and d["xwoba"].notna().all()
    d = d[d["speed"].notna()].reset_index(drop=True)
    return d.assign(b=d["b_f"] - b0)


def shares(m: ZoneMix, s: pd.DataFrame, b_f, b0: float) -> np.ndarray:
    return m.predict_proba(s.assign(b=np.asarray(b_f, float) - b0)).mean(axis=0)


def main() -> None:
    keep_awake()
    n = config.TEST1_RESPONSE_BELIEF_WINDOW
    h = pd.read_parquet(config.BUNT_HISTORY_FILE)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    d = load_rows(n, b0)
    fit = d[d["season"].isin(config.TEST1_FIT_SEASONS)].reset_index(drop=True)
    chk = d[d["season"] == config.TEST1_CHECK_SEASON].reset_index(drop=True)
    log(f"fit {len(fit):,} pitches, 2026 {len(chk):,}")
    t0 = time.perf_counter()
    m = ZoneMix(extra=(), season=True).fit(fit)
    save(m, config.TEST3_ONE_BELIEF_PKL)
    log(f"fit: C = {m.c}, {m.n_iter} iterations, {time.perf_counter() - t0:.0f} s")
    s = fit.sample(min(config.TEST3_EFFECT_SAMPLE, len(fit)), random_state=config.CV_SEED).reset_index(drop=True)
    bf = s["b_f"].to_numpy()
    at0 = shares(m, s, np.zeros(len(s)), b0)
    atref = shares(m, s, np.full(len(s), config.ZONE_B_REFERENCE), b0)
    own = shares(m, s, bf, b0)
    eff = {"share_b_f_0": dict(zip(config.ZONES, at0)), "share_b_f_ref": dict(zip(config.ZONES, atref)),
           "change_0_to_ref": dict(zip(config.ZONES, atref - at0)),
           "slope_per_step": dict(zip(config.ZONES, shares(m, s, bf + config.TEST3_SLOPE_STEP, b0) - own)),
           "per_bunt": dict(zip(config.ZONES, shares(m, s, bf + (1 - bf) / n, b0) - own))}
    p26 = m.predict_proba(chk)
    y26 = pd.Categorical(chk["zone"], categories=config.ZONES).codes
    bins = pd.cut(chk["b_f"], list(config.TEST1_BIN_EDGES), include_lowest=True).astype(str)
    by_bin = []
    for lab, idx in chk.groupby(bins).groups.items():
        i = chk.index.get_indexer(idx)
        by_bin.append(dict(bin=lab, pitches=len(i), predicted=dict(zip(config.ZONES, p26[i].mean(axis=0))),
                           actual=dict(zip(config.ZONES, np.bincount(y26[i], minlength=4) / len(i)))))
    old = json.loads(config.TEST3_JSON.read_text()) if config.TEST3_JSON.exists() else {}
    out = {"decision": "D212", "belief_window_pas": n, "b0": b0, "fit_pitches": len(fit), "pitches_2026": len(chk),
           "fit": m.summary(), "belief_coefficients": m.b_coefficients(), "reference_b_f": config.ZONE_B_REFERENCE,
           "effects": eff, "log_loss_2026": float(pitch_log_loss(p26, y26).mean()),
           "two_belief_D186_check_2026": old.get("check_2026"), "by_b_f_bin_2026": by_bin}
    config.TEST3_ONE_BELIEF_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable({k: v for k, v in out.items() if k not in ("by_b_f_bin_2026", "fit")}), indent=1))


if __name__ == "__main__":
    main()
