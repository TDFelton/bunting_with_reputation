"""PLAN Phase 0 extra checks on `delta_run_exp` (not in the brief).

1. Coverage: non-missing share by season, regular season vs. postseason.
2. Sign: mean value on the final pitch by `events` and by half-inning. Home runs should be
   positive and strikeouts negative if it is from the batting team's view. Also compared with
   `delta_pitcher_run_exp`.
3. PA run value: a 2026 run-expectancy table (RE24: expected runs from a base-out state to the
   end of the half-inning) computed from the data, then for each PA:
       RE(state at the next PA) - RE(state at this PA) + runs scored during the PA
   vs. the PA's summed `delta_run_exp`. Reported for all PAs and for 20 sampled PAs.

PAs are defined as in Step 0. Writes results/phase0/extra1_*.csv and extra1_summary.json.
Usage: python checks/extra1_delta_run_exp.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import base_out_state  # noqa: E402

PA_KEY = ["game_pk", "at_bat_number"]
HALF = ["game_pk", "inning", "inning_topbot"]
COLS = PA_KEY + ["game_type", "pitch_number", "inning", "inning_topbot", "outs_when_up", "on_1b", "on_2b",
                 "on_3b", "bat_score", "post_bat_score", "events", "des", "delta_run_exp", "delta_pitcher_run_exp"]
SIGN_EVENTS = ["home_run", "triple", "double", "single", "walk", "hit_by_pitch", "sac_bunt", "sac_fly",
               "field_out", "strikeout", "grounded_into_double_play"]


def pa_frame(reg: pd.DataFrame) -> pd.DataFrame:
    """One row per PA key with start state, runs scored, summed delta_run_exp, next state."""
    reg = reg.sort_values(PA_KEY + ["pitch_number"])
    g = reg.groupby(PA_KEY, sort=False)
    first, last = g.head(1).set_index(PA_KEY), g.tail(1).set_index(PA_KEY)
    pa = pd.DataFrame({
        "inning": first["inning"], "inning_topbot": first["inning_topbot"],
        "state": base_out_state(first),
        "bat_score_start": first["bat_score"], "post_bat_score_end": last["post_bat_score"],
        "events": last["events"], "des": last["des"],
        "sum_delta_run_exp": g["delta_run_exp"].sum(min_count=1),
        "n_missing_delta": reg["delta_run_exp"].isna().groupby([reg[k] for k in PA_KEY]).sum(),
    }).reset_index()
    pa["runs_in_pa"] = pa["post_bat_score_end"] - pa["bat_score_start"]
    half_end = reg.groupby(HALF)["post_bat_score"].max().rename("half_end_score")
    pa = pa.join(half_end, on=HALF)
    pa["runs_to_end_of_half"] = pa["half_end_score"] - pa["bat_score_start"]
    # Next PA key in the same half-inning; none means the half-inning ended (RE = 0).
    pa = pa.sort_values(PA_KEY)
    same_half = (pa[HALF].shift(-1) == pa[HALF]).all(axis=1)
    pa["next_state"] = pa["state"].shift(-1).where(same_half)
    pa["is_pa"] = pa["events"].notna() & ~pa["events"].isin(config.NON_PA_EVENTS)
    return pa


def re24_comparison(pa: pd.DataFrame) -> pd.DataFrame:
    """PAs from innings 1-8 with their RE24 run value (this season's own table) and summed delta."""
    real = pa[pa["is_pa"] & (pa["inning"] <= config.RE_TABLE_MAX_INNING)]
    re = real.groupby("state")["runs_to_end_of_half"].mean()
    chk = real.assign(re_start=real["state"].map(re), re_next=real["next_state"].map(re).fillna(0.0))
    chk["re24_run_value"] = chk["re_next"] - chk["re_start"] + chk["runs_in_pa"]
    return chk[chk["sum_delta_run_exp"].notna()]


def main() -> None:
    out_dir = config.PHASE0_RESULTS_DIR
    coverage, summary, by_season, by_state, by_event = [], {}, {}, [], []
    pa26 = None
    for season in config.SEASONS:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=COLS)
        for group, types in (("regular", config.REGULAR_SEASON_TYPES), ("postseason", config.POSTSEASON_TYPES)):
            p = df[df["game_type"].isin(types)]
            coverage.append(dict(season=season, group=group, pitches=int(len(p)),
                                 pct_non_missing=round(100 * p["delta_run_exp"].notna().mean(), 3),
                                 pct_pitcher_col_equals_minus=round(100 * float(np.isclose(
                                     p["delta_pitcher_run_exp"], -p["delta_run_exp"]).mean()), 3)))
        pa = pa_frame(df[df["game_type"].isin(config.REGULAR_SEASON_TYPES)])
        c = re24_comparison(pa)
        d = c["sum_delta_run_exp"] - c["re24_run_value"]
        by_season[season] = {"pas": int(len(c)), "corr": round(float(c["sum_delta_run_exp"].corr(c["re24_run_value"])), 4),
                             "mean_abs_diff": round(float(d.abs().mean()), 4)}
        # Mean value by event and base-out state: does the delta sum follow the base-out state
        # the way an RE24 change does?
        t = c[c["events"].isin(SIGN_EVENTS)].groupby(["events", "state"]).agg(
            pas=("sum_delta_run_exp", "size"), mean_sum_delta=("sum_delta_run_exp", "mean"),
            mean_re24_run_value=("re24_run_value", "mean")).round(3).reset_index()
        by_state.append(t.assign(season=season))
        e = c[c["events"].isin(SIGN_EVENTS)].groupby("events").agg(
            pas=("sum_delta_run_exp", "size"), mean_sum_delta=("sum_delta_run_exp", "mean"),
            mean_re24_run_value=("re24_run_value", "mean")).round(3).reset_index()
        by_event.append(e.assign(season=season))
        if season == config.RE_TABLE_SEASON:
            pa26 = pa
        print(season, by_season[season], flush=True)

    # 2. Sign check on 2026 regular-season PAs
    real = pa26[pa26["is_pa"]]
    sign = real[real["events"].isin(SIGN_EVENTS)].groupby(["events", "inning_topbot"])["sum_delta_run_exp"] \
        .agg(["count", "mean"]).round(4).reset_index()
    summary["sign"] = {e: round(float(real.loc[real["events"] == e, "sum_delta_run_exp"].mean()), 4)
                       for e in SIGN_EVENTS}

    # 3. RE24 from innings 1-8, then each PA's RE change + runs vs. summed delta_run_exp
    early = real[real["inning"] <= config.RE_TABLE_MAX_INNING]
    re24 = early.groupby("state")["runs_to_end_of_half"].agg(["count", "mean"])
    re = re24["mean"].to_dict()
    chk = early.copy()
    chk["re_start"] = chk["state"].map(re)
    chk["re_next"] = chk["next_state"].map(re).fillna(0.0)
    chk["re24_run_value"] = chk["re_next"] - chk["re_start"] + chk["runs_in_pa"]
    chk = chk[chk["sum_delta_run_exp"].notna()]
    diff = chk["sum_delta_run_exp"] - chk["re24_run_value"]
    summary["pa_run_value_check"] = {
        "pas_compared": int(len(chk)),
        "corr": round(float(chk["sum_delta_run_exp"].corr(chk["re24_run_value"])), 4),
        "mean_diff": round(float(diff.mean()), 4), "mean_abs_diff": round(float(diff.abs().mean()), 4),
        "pct_abs_diff_below_0.05": round(100 * float((diff.abs() < 0.05).mean()), 2),
        "pas_with_any_missing_delta": int((pa26["n_missing_delta"] > 0).sum()),
    }
    sample = chk.sample(config.PA_RV_SAMPLE_SIZE, random_state=config.SEEDS[0])
    sample = sample[PA_KEY + ["inning", "inning_topbot", "state", "next_state", "events", "runs_in_pa",
                              "re_start", "re_next", "re24_run_value", "sum_delta_run_exp", "des"]].round(3)

    summary["re24_comparison_by_season"] = by_season
    pd.concat(by_state).to_csv(out_dir / "extra1_by_event_state.csv", index=False)
    pd.concat(by_event).to_csv(out_dir / "extra1_by_event.csv", index=False)
    pd.DataFrame(coverage).to_csv(out_dir / "extra1_delta_run_exp_coverage.csv", index=False)
    sign.to_csv(out_dir / "extra1_sign_by_event_half.csv", index=False)
    re24.round(4).rename_axis("base_out_state").to_csv(out_dir / "extra1_re24_2026.csv")
    sample.to_csv(out_dir / "extra1_pa_run_value_sample.csv", index=False)
    summary["coverage"] = coverage
    (out_dir / "extra1_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(re24.round(3).to_string())
    print(sample.drop(columns="des").to_string(index=False))


if __name__ == "__main__":
    main()
