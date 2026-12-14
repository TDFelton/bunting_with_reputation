"""PLAN 1.5c-3: each 2026 regular-season PA's swing and swing-result shifts, for the simulator's 2026 check (1.8).

From the 1.5c-2 fits (D103-D104), for both targets (similar hitters, the main version; league, the sensitivity):
  - a hitter with 2023-2025 pitches keeps his posterior shift through 2026 (D101, D105 assumption 1)
  - a hitter new in 2026 gets the prior mean: under the similar-hitters target mu + beta (nbr - mu), recomputed at
    every PA from that PA's as-of speed and xwOBA (D105 Q5, D054); under the league target mu
  - a new hitter's PA with no as-of speed gets no shift and is marked for 1.8 to leave out (D105 Q6)
The neighbors and standardization are the fit's: the k nearest 2023-2025 hitters (features at their last 2023-2025
pitch, standardized over them), pooled under the league fit's prior. Before using them, the script rebuilds every
2023-2025 hitter's stored similar-hitters prior mean from the stored settings (SHIFT_REPRODUCE_TOL). Only 2026's
as-of features are read from 2026; no 2026 pitch outcome is used.

Writes data/derived/batter_shifts_2026.parquet (one row per PA: ids, source, and one column per model, target,
zone and class, in log-odds) and results/phase1/batter_shifts_2026_checks.json (coverage and checks).
Usage: python scripts/phase1_shifts_2026.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.batter_shifts import design, similar_prior_means  # noqa: E402
from buntrl.pitch_models import COUNTS, N_CELLS  # noqa: E402
from buntrl.swing_away import param_names  # noqa: E402
from phase1_batter_shifts import MODELS, batter_features, jsonable, load, log, model_inputs  # noqa: E402

FEATURES = ["speed", "xwoba"]


def main() -> None:
    fits = json.loads(config.SHIFT_MODELS_FILE.read_text())
    est = pd.read_csv(config.SHIFT_MODELS_ESTIMATES_FILE)
    p = load(False)
    p["test"] = False                      # as in 1.5c-2: features at each hitter's last 2023-2025 pitch
    feats, scale = batter_features(p)
    for f in FEATURES:                     # the standardization must be the fit's
        assert abs(scale["mean"][f] - fits["feature_standardization"]["mean"][f]) < 1e-6
        assert abs(scale["sd"][f] - fits["feature_standardization"]["sd"][f]) < 1e-6
    train_pitches = p.groupby("batter").size()

    bf = pd.read_parquet(config.BATTER_FEATURES_FILE,
                         columns=["game_pk", "at_bat_number", "season", "group", "play_date", "batter"] + FEATURES)
    pa = bf[(bf["season"] == config.SHIFT_VALIDATION_SEASON) & (bf["group"] == "regular")].drop(columns=["season", "group"])
    pa = pa.sort_values(["play_date", "game_pk", "at_bat_number"]).reset_index(drop=True)
    out, checks = pa[["game_pk", "at_bat_number", "play_date", "batter"]].copy(), {"models": {}}

    train_sets = []
    for name, classes in MODELS.items():
        m = model_inputs(name, p, feats, train_pitches)
        mf = fits["models"][name]
        a = design(np.arange(N_CELLS) // len(COUNTS), len(config.ZONES), m.j)
        league, sim = mf["fits"]["league"], mf["fits"]["similar"]
        args = (m.f_tr, m.counts, m.eta, a, mf["k"], np.array(league["mu"]), np.array(league["cov"]))
        smu, beta = np.array(sim["mu"]), sim["beta"]
        n_d = a.shape[2]
        cols = {t: param_names(name, t) for t in config.SHIFT_TARGETS}
        assert len(cols["similar"]) == n_d
        train_sets.append(set(m.tr_batters))

        # Check: rebuild the stored similar-hitters prior means of the 2023-2025 hitters.
        e = est[est["model"] == name]
        stored_prior = e[e["target"] == "similar"].pivot(index="batter", columns="param", values="prior_mean")
        rebuilt = similar_prior_means(m.f_tr, *args, mu=smu, beta=beta, self_pos=np.arange(len(m.tr_batters)))
        diff = float(np.abs(rebuilt - stored_prior.loc[m.tr_batters].to_numpy()).max())
        log(f"{name}: stored similar-hitters prior means rebuilt, largest difference {diff:.1e}")
        assert diff < config.SHIFT_REPRODUCE_TOL, diff

        # Returning hitters: their stored posterior shifts.
        own = pa["batter"].isin(m.tr_batters).to_numpy()
        for t in config.SHIFT_TARGETS:
            post = e[e["target"] == t].pivot(index="batter", columns="param", values="shift")
            vals = np.full((len(pa), n_d), np.nan)
            vals[own] = post.loc[pa.loc[own, "batter"]].to_numpy()
            out[cols[t]] = vals

        # New hitters with an as-of speed and xwOBA: the prior mean at each PA (computed once per distinct value).
        new = ~own & pa[FEATURES].notna().all(axis=1).to_numpy()
        x = pa.loc[new, FEATURES].drop_duplicates()
        z = ((x - pd.Series(scale["mean"])) / pd.Series(scale["sd"]))[FEATURES].to_numpy()
        prior = pd.DataFrame(similar_prior_means(z, *args, mu=smu, beta=beta), index=pd.MultiIndex.from_frame(x))
        keys = pd.MultiIndex.from_frame(pa.loc[new, FEATURES])
        out.loc[new, cols["similar"]] = prior.loc[keys].to_numpy()
        out.loc[new, cols["league"]] = np.tile(np.array(league["mu"]), (int(new.sum()), 1))

        moved = out.loc[new].assign(batter=pa.loc[new, "batter"]).groupby("batter")[cols["similar"]].agg(lambda s: s.max() - s.min())
        checks["models"][name] = {
            "stored_prior_mean_rebuilt_max_abs_difference": f"{diff:.1e}",   # a string: jsonable rounds to 6 places "distinct_new_feature_values": len(x),
            "new_hitters_shift_range_over_2026": {"median": float(moved.max(axis=1).median()),
                                                  "max": float(moved.max(axis=1).max())},
            "shift_sd_by_source": {src: out.loc[mask, cols["similar"]].std().round(4).to_dict()
                                   for src, mask in (("2023_25", own), ("new", new))}}

    assert train_sets[0] == train_sets[1], "a hitter with 2023-2025 pitches but no swings: decide his result shift"
    own = pa["batter"].isin(train_sets[0]).to_numpy()
    no_speed = ~own & pa["speed"].isna().to_numpy()
    assert (~own & ~no_speed & pa["xwoba"].isna().to_numpy()).sum() == 0, "a new hitter with a speed but no xwOBA"
    out.insert(4, "source", np.select([own, no_speed], ["2023_25", "new_no_speed"], "new"))
    shift_cols = [c for c in out.columns if c.startswith(tuple(MODELS))]
    assert out.loc[out["source"] != "new_no_speed", shift_cols].notna().all().all()
    assert out.loc[out["source"] == "new_no_speed", shift_cols].isna().all().all()

    rec = pd.read_csv(config.PHASE1_RESULTS_DIR / "batter_records_2026.csv")
    mdp = out["batter"].isin(rec.loc[rec["has_mdp"], "batter"])

    def coverage(rows):
        g = out[rows].groupby("source")
        return {"pas": g.size().to_dict(), "batters": g["batter"].nunique().to_dict(),
                "total_pas": int(rows.sum()), "total_batters": int(out.loc[rows, "batter"].nunique())}

    checks.update({"pas_2026": len(out), "coverage_all": coverage(np.ones(len(out), bool)), "coverage_mdp": coverage(mdp),
                   "mdp_hitters": int(rec["has_mdp"].sum()),
                   "mdp_hitters_with_2023_25_shifts": int(rec.loc[rec["has_mdp"], "batter"].isin(train_sets[0]).sum()),
                   "mdp_hitters_with_a_no_speed_pa": int(out.loc[mdp & (out["source"] == "new_no_speed"), "batter"].nunique())})
    config.SHIFTS_2026_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(config.SHIFTS_2026_FILE, index=False)
    config.SHIFTS_2026_CHECKS_FILE.write_text(json.dumps(jsonable(checks), indent=1))
    print(json.dumps(jsonable(checks), indent=1))


if __name__ == "__main__":
    main()
