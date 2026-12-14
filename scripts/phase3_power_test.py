"""Phase 3, D250 (Thomas): does a hitter's power improve the ball-in-play model? Fit 2023-24, score 2025; 2026 is never read.

Two as-of power measures, from swing-away balls in play on strictly earlier dates since 2023, shrunk to the league:
  barrel   share of balls in play that are barrels (Statcast launch_speed_angle = 6)
  xwobacon average expected wOBA on contact (estimated_woba_using_speedangle)
Shrinkage: as-of value = (total + k mu) / (n + k), mu and k = sigma2 / tau2 from features.fit_normal_prior on 2023-24 batter totals.
Models: bip_models.BipLogit (base-out, zone, alignment, splines of speed and xwOBA; C fixed at the main fit's 1.0) with a spline of
each added measure. Scores on 2025 balls in play: log loss per ball (batter-clustered SE of the gain) and the run value of the
ball in play, real class minus model (both priced by the advancement table), by power fifth and for fast hitters with power.
Writes results/phase3/power_test.json and data/derived/power_features.parquet (as-of values per ball in play, 2023-2025 rows only).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.bip import BIP_CLASSES  # noqa: E402
from buntrl.bip_models import BipLogit, indices, mask, possible_classes  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.features import as_of_totals, fit_normal_prior  # noqa: E402
from buntrl.pa_chain import SimModels  # noqa: E402
from buntrl.pitch_models import SplineLogit, pitch_log_loss  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase3_version_compare import clustered_mean  # noqa: E402

BARREL_CODE, C_FIXED = 6, 1.0                      # Statcast's barrel code; the main ball-in-play fit's C (D124)
MEASURES = {"barrel": "is_barrel", "xwobacon": "xw"}
CANDIDATES = {"base": (), "barrel": ("barrel",), "xwobacon": ("xwobacon",), "both": ("barrel", "xwobacon")}


class PowerBip(BipLogit):
    """BipLogit with a spline per extra feature column and a fixed C."""

    def __init__(self, n_classes: int, extra: tuple):
        super().__init__(n_classes, config.CV_SEED)
        self.extra = tuple(extra)

    def design(self, d: pd.DataFrame) -> sp.csr_matrix:
        x = super().design(d)
        return sp.hstack([x] + [self.bases[c].transform(d[c].to_numpy(float).reshape(-1, 1)) for c in self.extra], format="csr") if self.extra else x

    def fit(self, d: pd.DataFrame, y: np.ndarray):
        self.allowed = possible_classes(indices(d)[0], y, self.n_classes)
        self.speed_basis, self.xwoba_basis = (SplineLogit._basis(d[c].to_numpy(float)) for c in ("speed", "xwoba"))
        self.bases = {c: SplineLogit._basis(d[c].to_numpy(float)) for c in self.extra}
        self.c, self.model = C_FIXED, SplineLogit._fit(self.design(d), y, C_FIXED)
        self.n_iter = int(np.max(self.model.n_iter_))
        return self


def contact(seasons) -> pd.DataFrame:
    """Swing-away balls in play with their contact quality; a ball Statcast did not track counts toward neither measure."""
    t = pd.read_parquet(config.BIP_TABLE_FILE, filters=[("season", "in", list(seasons))])
    raw = pd.concat([pd.read_parquet(config.DATA_DIR / f"statcast_{s}.parquet",
                                     columns=PA_KEY + ["pitch_number", "launch_speed_angle", "estimated_woba_using_speedangle"]) for s in seasons])
    raw = raw.drop_duplicates(PA_KEY + ["pitch_number"])
    for d in (t, raw):
        for c in PA_KEY + ["pitch_number"]:
            d[c] = d[c].astype("int64")
    t = t.merge(raw, on=PA_KEY + ["pitch_number"], how="left", validate="1:1")
    xw, code = (pd.to_numeric(t[c], errors="coerce") for c in ("estimated_woba_using_speedangle", "launch_speed_angle"))
    ok = (xw.notna() & code.notna()).to_numpy()
    t["tracked"], t["is_barrel"], t["xw"] = ok.astype(float), np.where(ok, code == BARREL_CODE, 0.0).astype(float), np.where(ok, xw, 0.0).astype(float)
    return t


def power_priors(t: pd.DataFrame) -> dict:
    g = t.groupby("batter")[["tracked", "is_barrel", "xw"]].sum()
    g = g[g["tracked"] >= 20]                        # the prior's variance search needs averages, not single balls
    out = {}
    for m, c in MEASURES.items():
        f = fit_normal_prior((g[c] / g["tracked"]).to_numpy(), g["tracked"].to_numpy())
        out[m] = {"mu": f["mu"], "k": f["sigma2"] / f["tau2"], "sd_true": float(np.sqrt(f["tau2"])), "converged": f["converged"]}
    return out


def add_as_of(t: pd.DataFrame, pri: dict) -> pd.DataFrame:
    for m, c in MEASURES.items():
        a = as_of_totals(t, c, "tracked", date="play_date")
        t[m] = (a[c] + pri[m]["k"] * pri[m]["mu"]) / (a["tracked"] + pri[m]["k"])
    return t


def main() -> None:
    t = contact(config.SIM_FIT_SEASONS)
    pri = power_priors(t[t["season"] < 2025])
    log(f"priors {json.dumps(jsonable(pri))}; tracked {t['tracked'].mean():.4f}")
    t = add_as_of(t, pri)
    t[PA_KEY + ["pitch_number", "season", "batter", *MEASURES]].to_parquet(config.DERIVED_DIR / "power_features.parquet", index=False)
    d = t[t["in_simulator"] & t["speed"].notna()].reset_index(drop=True)
    y = d["bip_class"].map({c: i for i, c in enumerate(BIP_CLASSES)}).to_numpy()
    tr, te = (d["season"] < 2025).to_numpy(), (d["season"] == 2025).to_numpy()
    v = SimModels.load().bip_values
    s25 = d[te].reset_index(drop=True)
    V = np.array([[v.get((s, c), np.nan) for c in BIP_CLASSES] for s in s25["base_out_bip"]])
    real = V[np.arange(len(s25)), y[te]]
    keep = ~np.isnan(real)
    loss, out = {}, {"decision": "D250", "priors": pri, "balls_fit": int(tr.sum()), "balls_2025": int(te.sum()), "corr_with_xwoba": d[["xwoba", *MEASURES]].corr()["xwoba"].to_dict()}
    s25["fifth"] = pd.qcut(s25["barrel"], 5, labels=False) + 1
    s25["fast_power"] = (s25["speed"] >= s25["speed"].quantile(2 / 3)) & (s25["barrel"] >= s25["barrel"].quantile(2 / 3))
    for name, extra in CANDIDATES.items():
        t0 = time.perf_counter()
        m = PowerBip(len(BIP_CLASSES), extra).fit(d[tr], y[tr])
        p = m.predict_proba(s25)
        loss[name] = pitch_log_loss(p, y[te])
        s25[f"gap_{name}"] = real - (p * np.nan_to_num(V)).sum(1)
        r = {"log_loss": float(loss[name].mean()), "iterations": m.n_iter,
             "run_gap_all": clustered_mean(s25.loc[keep, f"gap_{name}"], s25.loc[keep, "batter"]),
             "run_gap_by_barrel_fifth": {int(q): clustered_mean(g[f"gap_{name}"], g["batter"]) for q, g in s25[keep].groupby("fifth")},
             "run_gap_fast_with_power": clustered_mean(s25.loc[keep & s25["fast_power"], f"gap_{name}"], s25.loc[keep & s25["fast_power"], "batter"])}
        if name != "base":
            r["gain_vs_base"] = clustered_mean(pd.Series(loss["base"] - loss[name]), s25["batter"])
        out[name] = r
        log(f"{name}: loss {r['log_loss']:.5f} gain {r.get('gain_vs_base', {}).get('mean', 0):.5f} ({r.get('gain_vs_base', {}).get('se', 0):.5f}); "
            f"fifths {[round(x['mean'], 4) for x in r['run_gap_by_barrel_fifth'].values()]} se {round(r['run_gap_by_barrel_fifth'][5]['se'], 4)}; "
            f"fast+power {r['run_gap_fast_with_power']['mean']:.4f} ({r['run_gap_fast_with_power']['se']:.4f}); {time.perf_counter() - t0:.0f} s")
    (config.PHASE3_RESULTS_DIR / "power_test.json").write_text(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
