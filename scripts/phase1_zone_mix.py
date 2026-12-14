"""PLAN 1.8a: beliefs at rho = 0.03 and the 2023-2025 zone mix the 1.8 validation needs (D135-D137).

1. Beliefs: b entering every 2023-2026 regular-season PA, from each hitter's PAs in MLB's play order (bunt
   history, 1.3), starting at the 2023-2025 league bunt-attempt rate (D136 Q21), forget rate VALIDATION_RHO.
2. Zone mix: opponent.ZoneMix on every located 2023-2025 regular-season pitch with an as-of speed (no-speed pitches
   dropped, as in 1.5), all PAs including bunt PAs; the pitch's own count and base-out state, the PA's inning,
   score differential, lineup slot and handedness. Phase 2 refits it at rho-hat (D136 Q20).
3. Delta h and the other zones' changes (PLAN Test 3), point estimates on a seeded sample of fitting pitches: the
   mean predicted share with b set to 0 and to ZONE_B_REFERENCE, and the average slope (change per 0.01 of b at
   each pitch's own b). Their CIs are Phase 2's. Also raw zone shares by b bin.
Writes data/derived/beliefs_rho_0.03.parquet, results/phase1/zone_mix_2023_2025.pkl and zone_mix_2023_2025.json.
2026 is used only for its beliefs (each from earlier PAs, D054).
Usage: python scripts/phase1_zone_mix.py [--quick]   (--quick: PITCH_MODELS_QUICK_SHARE of batters; nothing written)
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
from buntrl.opponent import ZoneMix, beliefs, save  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402
from phase1_batter_shifts_refit import keep_awake  # noqa: E402

EFFECT_SAMPLE = 200_000      # pitches used for the Delta h point estimates
SLOPE_STEP = 0.01            # b step for the average slope
B_BINS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 1.0]


def main(quick: bool) -> None:
    keep_awake()
    h = pd.read_parquet(config.BUNT_HISTORY_FILE).sort_values(["batter", "seq"]).reset_index(drop=True)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    h["b"] = beliefs(h["batter"].to_numpy(), h["bunt_attempt"].to_numpy(), config.VALIDATION_RHO, b0)
    bel = h[PA_KEY + ["batter", "season", "seq", "b"]]
    log(f"beliefs: {len(bel):,} PAs, b0 = {b0:.5f}")

    pt = pd.read_parquet(config.PITCH_TABLE_FILE, filters=[("season", "in", list(config.SIM_FIT_SEASONS)),
                                                           ("group", "==", "regular")],
                         columns=PA_KEY + ["batter", "zone", "count", "base_out", "inning", "stand", "p_throws", "lineup_slot"])
    pt = pt[pt["zone"].notna()]
    pa = pd.read_parquet(config.PA_TABLE_FILE, filters=[("season", "in", list(config.SIM_FIT_SEASONS)),
                                                        ("group", "==", "regular")], columns=PA_KEY + ["score_diff"])
    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"])
    d = (pt.merge(bel[PA_KEY + ["b"]], on=PA_KEY, how="left").merge(pa, on=PA_KEY, how="left")
           .merge(feats, on=PA_KEY, how="left"))
    n_located = len(d)
    assert d["b"].notna().all() and d["score_diff"].notna().all() and d["xwoba"].notna().all()
    d = d[d["speed"].notna()].reset_index(drop=True)
    if quick:
        keep = np.random.default_rng(config.CV_SEED).permutation(d["batter"].unique())
        d = d[d["batter"].isin(keep[: int(len(keep) * config.PITCH_MODELS_QUICK_SHARE)])].reset_index(drop=True)
    log(f"zone fit: {len(d):,} pitches ({n_located - len(d) if not quick else 'quick'} dropped for no speed)")

    t0 = time.perf_counter()
    m = ZoneMix().fit(d)
    log(f"fit: C = {m.c}, {m.n_iter} iterations, {time.perf_counter() - t0:.0f} s")

    s = d.sample(min(EFFECT_SAMPLE, len(d)), random_state=config.CV_SEED)
    at = {lab: m.predict_proba(s.assign(b=v)).mean(axis=0) for lab, v in
          (("b_0", 0.0), ("b_league", b0), (f"b_{config.ZONE_B_REFERENCE}", config.ZONE_B_REFERENCE))}
    slope = (m.predict_proba(s.assign(b=s["b"] + SLOPE_STEP)) - m.predict_proba(s)).mean(axis=0)
    ref = f"b_{config.ZONE_B_REFERENCE}"
    raw = (d.assign(bin=pd.cut(d["b"], B_BINS, include_lowest=True).astype(str))
            .groupby("bin")["zone"].value_counts(normalize=True).unstack().reindex(columns=config.ZONES))
    raw["pitches"] = d.assign(bin=pd.cut(d["b"], B_BINS, include_lowest=True).astype(str)).groupby("bin").size()
    pa_b = bel[bel["season"].isin(config.SIM_FIT_SEASONS)]["b"]
    checks = {
        "rho": config.VALIDATION_RHO, "b0_league_rate_2023_2025": b0, "pas_with_beliefs": len(bel),
        "b_quantiles_2023_2025_pas": pa_b.quantile([0.5, 0.9, 0.99, 0.999, 1.0]).to_dict(),
        "share_of_pas_b_above": {str(v): float((pa_b > v).mean()) for v in (0.02, 0.05, 0.1, 0.2)},
        "fit_pitches": len(d), "dropped_no_speed": n_located - len(d) if not quick else None, "fit": m.summary(),
        "b_coefficients_per_unit_b": m.b_coefficients(), "b_scale_sd": m.b_scale,
        "mean_zone_share": {k: dict(zip(config.ZONES, v)) for k, v in at.items()},
        "change_b_0_to_reference": dict(zip(config.ZONES, at[ref] - at["b_0"])),
        "delta_h_change_b_0_to_reference": float(at[ref][0] - at["b_0"][0]),
        "average_slope_per_0.01_b": dict(zip(config.ZONES, slope)),
        "raw_zone_share_by_b_bin": raw.reset_index().to_dict("records"),
        "effect_sample_pitches": len(s)}
    print(json.dumps(jsonable(checks), indent=1, default=str))
    if quick:
        log("quick run done; nothing written")
        return
    bel.to_parquet(config.BELIEFS_VALIDATION_FILE, index=False)
    save(m, config.ZONE_MIX_VALIDATION_FILE)
    config.ZONE_MIX_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1, default=str))
    log("written")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
