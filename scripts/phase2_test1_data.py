"""Phase 2, substep 2.1a (D159): beliefs on Test 1's rho grid, the Test 1 rows, and one timed fit.

1. Beliefs: b entering every 2023-2026 regular-season PA at each rho in config.TEST1_RHO_GRID, from each hitter's
   PAs in MLB's play order (bunt history, 1.3), starting at the 2023-2025 league bunt-attempt rate (D136, D156).
   Check: the rho = VALIDATION_RHO column reproduces data/derived/beliefs_rho_0.03.parquet.
2. Rows: regular-season PAs with a first-pitch alignment (pa_table.alignment) and an as-of speed (D159 assumption 1),
   with b, as-of speed and xwOBA, and the Test 1 controls. Counts by season.
3. One fit at rho = VALIDATION_RHO on TEST1_FIT_SEASONS, with and without batter-clustered SEs, timed, so the
   bootstrap's cost can be set (D159). The no-b baseline is timed too. No result is interpreted here.
Writes data/derived/beliefs_rho_grid.parquet and results/phase2/test1_data_checks.json.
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
from buntrl.opponent import AlignmentModel, belief_grid  # noqa: E402
from phase1_batter_shifts import jsonable, log  # noqa: E402

PA_COLS = PA_KEY + ["season", "group", "batter", "alignment", "stand", "lineup_slot", "base_out", "inning", "score_diff"]


def rho_col(r: float) -> str:
    return f"b_{r:.6f}"


def test1_rows(bel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Regular-season PAs with alignment and an as-of speed, joined to beliefs and features; drop counts by season."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=PA_COLS)
    pa = pa[pa["group"] == "regular"]
    feats = pd.read_parquet(config.BATTER_FEATURES_FILE, columns=PA_KEY + ["speed", "xwoba"])
    d = pa.merge(bel, on=PA_KEY + ["batter", "season"], how="left").merge(feats, on=PA_KEY, how="left")
    assert d[rho_col(config.TEST1_RHO_GRID[0])].notna().all(), "a regular-season PA has no belief"
    counts = {}
    for s, g in d.groupby("season"):
        aligned = g["alignment"].notna()
        kept = aligned & g["speed"].notna()
        counts[s] = dict(regular_pas=len(g), no_alignment=int((~aligned).sum()),
                         aligned_no_speed=int((aligned & g["speed"].isna()).sum()), kept=int(kept.sum()),
                         strategic_share_kept=float((g.loc[kept, "alignment"] == "Strategic").mean()))
    d = d[d["alignment"].notna() & d["speed"].notna()].reset_index(drop=True)
    assert d["xwoba"].notna().all()
    d["strategic"] = (d["alignment"] == "Strategic").astype(int)
    return d, counts


def main() -> None:
    h = pd.read_parquet(config.BUNT_HISTORY_FILE).sort_values(["batter", "seq"]).reset_index(drop=True)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    t0 = time.perf_counter()
    grid = belief_grid(h["batter"].to_numpy(), h["bunt_attempt"].to_numpy(), config.TEST1_RHO_GRID, b0)
    log(f"beliefs: {len(h):,} PAs x {len(config.TEST1_RHO_GRID)} rho, {time.perf_counter() - t0:.0f} s, b0 = {b0:.5f}")
    bel = pd.concat([h[PA_KEY + ["batter", "season", "seq"]],
                     pd.DataFrame(grid, columns=[rho_col(r) for r in config.TEST1_RHO_GRID])], axis=1)

    old = pd.read_parquet(config.BELIEFS_VALIDATION_FILE)
    cmp = old.merge(bel[PA_KEY + [rho_col(config.VALIDATION_RHO)]], on=PA_KEY, how="outer", indicator=True)
    reproduces = dict(rows_matched=int((cmp["_merge"] == "both").sum()), rows_unmatched=int((cmp["_merge"] != "both").sum()),
                      max_abs_diff=float((cmp["b"] - cmp[rho_col(config.VALIDATION_RHO)]).abs().max()))

    d, counts = test1_rows(bel)
    fit = d[d["season"].isin(config.TEST1_FIT_SEASONS)].reset_index(drop=True)
    fit = fit.assign(b=fit[rho_col(config.VALIDATION_RHO)])
    log(f"Test 1 rows: {len(d):,} ({len(fit):,} in fitting seasons)")

    timing = {}
    for label, kw, model in (("with_b_clustered", dict(groups=fit["batter"]), AlignmentModel()),
                             ("with_b_no_cov", dict(cov=False), AlignmentModel()),
                             ("no_b_no_cov", dict(cov=False), AlignmentModel(with_b=False))):
        t0 = time.perf_counter()
        model.fit(fit, **kw)
        timing[label] = dict(seconds=time.perf_counter() - t0, iterations=model.n_iter, converged=model.converged,
                             parameters=len(model.params), log_lik=model.llf)
        log(f"{label}: {timing[label]['seconds']:.1f} s, {model.n_iter} iterations, converged {model.converged}")
    n_fits = len(config.TEST1_RHO_GRID) + 1
    per_fit = timing["with_b_no_cov"]["seconds"]
    out = {"b0_league_rate_2023_2025": b0, "rho_grid": list(config.TEST1_RHO_GRID), "rho_grid_size": len(config.TEST1_RHO_GRID),
           "beliefs_pas": len(bel), "reproduces_beliefs_rho_0.03": reproduces, "rows_by_season": counts,
           "fit_rows": len(fit), "fit_batters": int(fit["batter"].nunique()), "timing_rho_0.03": timing,
           "bootstrap_estimate": dict(fits_per_replicate=n_fits, replicates=config.TEST1_BOOTSTRAP_REPS,
                                      hours=per_fit * n_fits * config.TEST1_BOOTSTRAP_REPS / 3600)}
    config.PHASE2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bel.to_parquet(config.BELIEFS_GRID_FILE, index=False)
    config.TEST1_DATA_CHECKS_JSON.write_text(json.dumps(jsonable(out), indent=1))
    print(json.dumps(jsonable(out), indent=1))


if __name__ == "__main__":
    main()
