"""PLAN 1.2: batter features for every PA, their shrinkage settings, and each 2026 hitter's record for his MDP.

Rules (docs/doc.md D049, D054-D056, D061, D064-D065, and Thomas's answers of 2026-11-06, D067-D070):
  - xwOBA, as of the day before: the exact posterior of a model where each hitter's true xwOBA drifts between
    seasons as a random walk. It starts from his whole history back to 2022, then updates with his PAs this
    season on earlier dates. Batters new after 2022 (rookies) start from their own fitted prior.
  - Sprint speed: his most recent earlier board season's posterior. Without one, this season's, which is missing
    on his first date; with no board at all, missing. Fits that use speed drop missing PAs.
  - Rookie flag: a rookie (no season earlier in our range) until 150 career PAs.
  - Regular season only: postseason PAs get the batter's value at the end of that regular season and feed nothing.
  - A PA's date is the day MLB says it was played (play_date in the PA table, D078), so the later part of a suspended
    game counts on the day it was finished. Run scripts/phase1_tables.py order first.

Two versions of every feature:
  - validation (no suffix): settings fitted on 2022-2025. Fit the simulator on 2023-2025 and validate on 2026 (D054).
  - final (suffix _final): settings refitted on 2022-2026, for the refit after validation and each batter's MDP (A1).

Writes data/derived/batter_features.parquet (one row per PA in the PA table), results/phase1/batter_feature_settings.json,
results/phase1/batter_records_2026.csv, results/phase1/hitters_no_sprint_speed_2026.csv and results/phase1/batter_features_checks.json.
Usage: python scripts/phase1_features.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.features import fit_normal_prior, fit_season_chain, normal_posterior, regular_season_as_of, season_chain, speed_as_of  # noqa: E402
from phase1_feature_options import board, load_pas, season_totals  # noqa: E402

FIRST = min(config.BOARD_SEASONS)
VALIDATION_LAST = max(config.RE_BUILD_SEASONS)   # settings for validation stop at 2025 (D054)
FINAL_LAST = max(config.SEASONS)
DATE = config.AS_OF_DATE_COL           # play_date (D078)


def add_as_of(pas: pd.DataFrame) -> pd.DataFrame:
    return pas.join(regular_season_as_of(pas, date=DATE))


def chain_totals(pas: pd.DataFrame, board_22: pd.DataFrame) -> pd.DataFrame:
    """Season totals for the chain, with an empty row for a batter-season seen only in the postseason, so it gets a prior."""
    reg = pas[pas["group"] == "regular"]
    totals = season_totals(reg, board_22)
    seen = pd.MultiIndex.from_frame(totals[["batter", "season"]])
    extra = pas[["batter", "season"]].drop_duplicates()
    extra = extra[~pd.MultiIndex.from_frame(extra).isin(seen)]
    return pd.concat([totals, extra.assign(total=0.0, n=0.0)], ignore_index=True)


def xwoba_features(pas: pd.DataFrame, chain: pd.DataFrame, sigma2: float) -> pd.DataFrame:
    """Posterior mean and SD as of each PA: his season prior updated with his earlier PAs that season."""
    j = pas[["batter", "season", "asof_total", "asof_n"]].join(chain.set_index(["batter", "season"])[["m0", "v0"]], on=["batter", "season"])
    mean, var = normal_posterior(j["m0"].to_numpy(), j["v0"].to_numpy(), j["asof_total"].to_numpy(), j["asof_n"].to_numpy(), sigma2)
    return pd.DataFrame({"xwoba": mean, "xwoba_sd": np.sqrt(var), "xwoba_season_prior": j["m0"].to_numpy()}, index=pas.index)


def speed_boards(last: int) -> pd.DataFrame:
    return pd.concat([board(config.RAW_SPEED_BOARD_FILE, s).assign(season=s) for s in range(FIRST, last + 1)], ignore_index=True)


def speed_posteriors(boards: pd.DataFrame, fit: dict) -> pd.DataFrame:
    """Each board row's A1b posterior mean (ft/s), n = competitive runs."""
    mean, var = normal_posterior(fit["mu"], fit["tau2"], boards["sprint_speed"] * boards["competitive_runs"], boards["competitive_runs"], fit["sigma2"])
    return pd.DataFrame({"batter": boards["player_id"], "season": boards["season"], "speed": mean, "speed_sd": np.sqrt(var)})


def build(pas: pd.DataFrame, totals: pd.DataFrame, xw: dict, speed: pd.DataFrame) -> pd.DataFrame:
    """Every feature for every PA, given fitted settings: the part the no-leak check reruns on cut-down data."""
    chain, _ = season_chain(totals, **{k: xw[k] for k in ("mu", "tau2", "sigma2", "delta2", "new_mu", "new_tau2")}, first_season=FIRST)
    return pd.concat([xwoba_features(pas, chain, xw["sigma2"]), speed_as_of(pas, speed, date=DATE)], axis=1)


def main() -> None:
    pas = load_pas(config.SEASONS).merge(pd.read_parquet(config.PA_TABLE_FILE, columns=PA_KEY + [DATE]), on=PA_KEY, how="left", validate="1:1")
    pas = add_as_of(pas)
    board_22 = board(config.RAW_XWOBA_BOARD_FILE, FIRST)
    totals = chain_totals(pas, board_22)
    # A rookie has no season earlier in our range: not on either 2022 board, and no earlier PA (D056).
    first_seen = totals.groupby("batter")["season"].min()
    for b in set(board(config.RAW_SPEED_BOARD_FILE, FIRST)["player_id"]):
        first_seen.loc[b] = FIRST
    pas["rookie"] = pas["batter"].map(first_seen) > FIRST
    pas["rookie_flag"] = pas["rookie"] & (pas["career_before"] < config.ROOKIE_FLAG_CAREER_PAS)

    # Shrinkage settings, fitted twice. The starting point is the evidence run's answer (feature_options_check.json).
    start = json.loads((config.PHASE1_RESULTS_DIR / "feature_options_check.json").read_text())["q2_xwoba"]["fit"]
    settings = {}
    for name, last in (("validation", VALIDATION_LAST), ("final", FINAL_LAST)):
        xw = fit_season_chain(totals[totals["season"] <= last], start, first_season=FIRST)
        sb = speed_boards(last)
        sp = fit_normal_prior(sb["sprint_speed"].astype(float), sb["competitive_runs"].astype(float))
        settings[name] = {"seasons": [FIRST, last], "xwoba": xw, "speed": sp}

    boards_all = speed_boards(FINAL_LAST)
    features = {}
    for name, suffix in (("validation", ""), ("final", "_final")):
        s = settings[name]
        speed = speed_posteriors(boards_all, s["speed"])
        f = build(pas, totals, s["xwoba"], speed)
        features[name] = f
        for c in f.columns:
            pas[c + suffix] = f[c]
    keep = ["season", "group", "game_date", DATE] + PA_KEY + ["batter", "rookie", "rookie_flag", "career_before", "asof_n",
            "xwoba", "xwoba_sd", "xwoba_season_prior", "xwoba_final", "xwoba_sd_final", "xwoba_season_prior_final",
            "speed", "speed_final", "speed_source", "speed_board_season"]
    out = pas[keep].rename(columns={"asof_n": "xwoba_pas_this_season_before"}).astype({"career_before": "int64"})
    pa_order = pd.read_parquet(config.PA_TABLE_FILE, columns=PA_KEY)
    out = pa_order.merge(out, on=PA_KEY, how="left", validate="1:1")
    out.to_parquet(config.BATTER_FEATURES_FILE, index=False)

    (config.PHASE1_RESULTS_DIR / "batter_feature_settings.json").write_text(json.dumps(settings, indent=1, default=str))
    records, no_speed = batter_records(pas, totals, settings["final"], boards_all)
    records.to_csv(config.BATTER_RECORDS_FILE, index=False)
    no_speed.to_csv(config.PHASE1_RESULTS_DIR / "hitters_no_sprint_speed_2026.csv", index=False)
    checks = run_checks(pas, out, settings, boards_all, records, no_speed, start)
    (config.PHASE1_RESULTS_DIR / "batter_features_checks.json").write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str))


def batter_records(pas: pd.DataFrame, totals: pd.DataFrame, final: dict, boards_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per 2026 regular-season hitter: his end-of-data values (PLAN 1.2) and the records his MDP needs."""
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "batter", "stand", "lineup_slot", "bunt_attempt"])
    now = pa[(pa["season"] == FINAL_LAST) & (pa["group"] == "regular")]
    g = now.groupby("batter")
    rec = pd.DataFrame({"pas_2026": g.size(), "bunt_attempt_pas_2026": g["bunt_attempt"].sum(), "share_pas_batting_left": g["stand"].apply(lambda s: (s == "L").mean())})
    rec["bunt_attempt_rate_2026"] = rec["bunt_attempt_pas_2026"] / rec["pas_2026"]
    rec["handedness"] = np.select([rec["share_pas_batting_left"] == 1, rec["share_pas_batting_left"] == 0], ["L", "R"], "S")
    # Most common lineup slot; a tie goes to the lower slot number.
    slots = now.groupby(["batter", "lineup_slot"]).size().rename("n").reset_index().sort_values(["batter", "n", "lineup_slot"], ascending=[True, False, True])
    top = slots.groupby("batter").head(1).set_index("batter")
    second = slots.groupby("batter").nth(1).set_index("batter")["n"]
    rec["most_common_lineup_slot"] = top["lineup_slot"]
    rec["share_pas_in_that_slot"] = top["n"] / rec["pas_2026"]
    rec["lineup_slot_tied"] = second.reindex(rec.index).eq(top["n"]).fillna(False)

    # End of the final data: his 2026 posterior after every 2026 regular-season PA, with the final settings.
    xw = final["xwoba"]
    chain, _ = season_chain(totals, **{k: xw[k] for k in ("mu", "tau2", "sigma2", "delta2", "new_mu", "new_tau2")}, first_season=FIRST)
    end = chain[chain["season"] == FINAL_LAST].set_index("batter")
    rec["xwoba_end"] = end["m_end"]
    rec["xwoba_end_sd"] = np.sqrt(end["v_end"])
    rec["xwoba_denominator_2026"] = end["n"]
    # How much his end value leans on 2026 itself rather than his history: the posterior's weight on the 2026 average.
    rec["xwoba_end_weight_on_2026"] = end["v0"] * end["n"] / (end["v0"] * end["n"] + xw["sigma2"])
    xb = board(config.RAW_XWOBA_BOARD_FILE, FINAL_LAST).set_index("player_id")
    rec["name"] = xb["last_name, first_name"]
    rec["savant_xwoba_2026"] = xb["est_woba"]
    sp = speed_posteriors(boards_all, final["speed"])
    sp = sp[sp["season"] == FINAL_LAST].set_index("batter")
    raw = boards_all[boards_all["season"] == FINAL_LAST].set_index("player_id")
    rec["speed_end"] = sp["speed"]
    rec["speed_end_sd"] = sp["speed_sd"]
    rec["savant_sprint_speed_2026"] = raw["sprint_speed"]
    rec["competitive_runs_2026"] = raw["competitive_runs"]
    rec["has_mdp"] = rec["speed_end"].notna()   # A1: every 2026 hitter with a Savant sprint speed

    reg = pas[pas["group"] == "regular"]
    career = reg.groupby("batter").size()
    rec["career_pas_2023_2026"] = career
    first_seen = totals.groupby("batter")["season"].min()
    rec["rookie_in_our_range"] = rec.index.map(first_seen) > FIRST
    rec["rookie_flag_end"] = rec["rookie_in_our_range"] & (rec["career_pas_2023_2026"] < config.ROOKIE_FLAG_CAREER_PAS)
    rec = rec.reset_index().rename(columns={"index": "batter"})
    order = ["batter", "name", "has_mdp", "pas_2026", "xwoba_end", "xwoba_end_sd", "savant_xwoba_2026", "xwoba_denominator_2026", "xwoba_end_weight_on_2026",
             "speed_end", "speed_end_sd", "savant_sprint_speed_2026", "competitive_runs_2026", "most_common_lineup_slot", "share_pas_in_that_slot",
             "lineup_slot_tied", "handedness", "share_pas_batting_left", "bunt_attempt_pas_2026", "bunt_attempt_rate_2026", "career_pas_2023_2026",
             "rookie_in_our_range", "rookie_flag_end"]
    rec = rec[order].sort_values(["has_mdp", "pas_2026"], ascending=[True, False])

    # Hitters left out of the MDPs: who they are, and whether they ever had a speed.
    no = rec[~rec["has_mdp"]][["batter", "name", "pas_2026", "rookie_in_our_range", "career_pas_2023_2026", "handedness", "most_common_lineup_slot"]].copy()
    latest = boards_all[boards_all["season"] < FINAL_LAST].sort_values("season").groupby("player_id").tail(1).set_index("player_id")
    no["latest_earlier_speed_season"] = no["batter"].map(latest["season"]).astype("Int64")
    no["latest_earlier_sprint_speed"] = no["batter"].map(latest["sprint_speed"])
    return rec.sort_values(["has_mdp", "pas_2026"], ascending=[False, False]), no.sort_values("pas_2026", ascending=False)


def run_checks(pas, out, settings, boards_all, records, no_speed, start) -> dict:
    c = {"rows": int(len(out)), "pa_table_rows": int(len(pd.read_parquet(config.PA_TABLE_FILE, columns=["batter"]))),
         "keys_unique": bool(not out.duplicated(PA_KEY).any())}
    c["missing_xwoba"] = int(out["xwoba"].isna().sum() + out["xwoba_final"].isna().sum())

    # The PLAN's cross-check: xwOBA recomputed from pitch data against Savant's board, by season.
    cross = {}
    reg = pas[pas["group"] == "regular"]
    for s in config.SEASONS:
        t = reg[reg["season"] == s].groupby("batter")[["xw_value", "xw_denom"]].sum()
        t = t[t["xw_denom"] > 0]
        b = board(config.RAW_XWOBA_BOARD_FILE, s).set_index("player_id")
        j = t.join(b[["est_woba", "pa"]], how="inner").dropna(subset=["est_woba"])
        ours = j["xw_value"] / j["xw_denom"]
        big = j["pa"] >= 100
        cross[s] = {"batters": int(len(j)), "corr_all": round(float(ours.corr(j["est_woba"])), 4), "batters_100_plus_pas": int(big.sum()),
                    "corr_100_plus": round(float(ours[big].corr(j.loc[big, "est_woba"])), 4),
                    "mean_abs_gap_100_plus": round(float((ours[big] - j.loc[big, "est_woba"]).abs().mean()), 4)}
    c["xwoba_recomputed_vs_savant"] = cross
    no_denom = reg[(reg["xw_denom"] == 0)]
    c["regular_pas_adding_nothing_to_xwoba"] = {"total": int(len(no_denom)), "share_pct": round(100 * len(no_denom) / len(reg), 3)}

    # Each PA sees only earlier dates: every PA on a batter's first date of a season has no PAs counted yet.
    first = reg[reg[DATE] == reg["first_date"]]
    c["first_date_pas_with_nothing_counted"] = bool((first["asof_n"] == 0).all())
    post = pas[pas["group"] == "postseason"]
    last_regular = reg.groupby("season")[DATE].max()
    c["postseason_after_every_regular_date"] = bool((post[DATE] > post["season"].map(last_regular)).all())
    c["pas_whose_play_date_differs_from_game_date"] = int((pas[DATE] != pas["game_date"]).sum())

    # No-leak test: scramble one 2026 date's results and drop every later date. That date's features must not move.
    test_date = config.NO_LEAK_TEST_DATE
    cut = pas[pas[DATE] <= test_date].copy()
    rng = np.random.default_rng(0)
    on = cut[DATE] == test_date
    cut.loc[on, "xw_value"] = rng.permutation(cut.loc[on, "xw_value"].to_numpy()) + 1.0
    cut = add_as_of(cut.drop(columns=["asof_total", "asof_n", "career_before", "first_date"]))  # rebuilt from the cut data alone
    board_22 = board(config.RAW_XWOBA_BOARD_FILE, FIRST)
    cut_totals = chain_totals(cut, board_22)
    val = settings["validation"]
    speed = speed_posteriors(boards_all, val["speed"])
    again = build(cut, cut_totals, val["xwoba"], speed)
    full = out.set_index(PA_KEY)
    a = again[on].join(cut.loc[on, PA_KEY]).set_index(PA_KEY)
    f = full.loc[a.index]
    c["no_leak_test"] = {"date": test_date, "pas_on_that_date": int(on.sum()),
                         "max_abs_xwoba_change": float((a["xwoba"] - f["xwoba"]).abs().max()),
                         "speed_identical": bool(a["speed"].fillna(-1).eq(f["speed"].fillna(-1)).all()),
                         "career_pas_identical": bool(cut.loc[on, "career_before"].to_numpy().astype(int).tolist() == f["career_before"].astype(int).tolist())}

    # Settings, validation against final, and against the evidence run Thomas decided on.
    c["settings"] = {}
    for name in ("validation", "final"):
        x, s = settings[name]["xwoba"], settings[name]["speed"]
        c["settings"][name] = {"xwoba_mu": round(x["mu"], 4), "xwoba_tau": round(float(np.sqrt(x["tau2"])), 4), "xwoba_sigma2": round(x["sigma2"], 4),
                               "xwoba_delta_per_season": round(float(np.sqrt(x["delta2"])), 4), "rookie_prior_mean": round(x["new_mu"], 4),
                               "rookie_prior_sd": round(float(np.sqrt(x["new_tau2"])), 4), "rookie_minus_mu": round(x["new_mu"] - x["mu"], 4),
                               "prior_strength_pas": round(x["sigma2"] / x["tau2"], 1), "loglik": round(x["loglik"], 2),
                               "loglik_before_restart": round(x["loglik_before_restart"], 2), "converged": x["converged"],
                               "speed_mu": round(s["mu"], 3), "speed_tau": round(float(np.sqrt(s["tau2"])), 3), "speed_sigma2": round(s["sigma2"], 3),
                               "speed_prior_strength_runs": round(s["sigma2"] / s["tau2"], 2)}
    c["settings"]["evidence_run_for_comparison"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in start.items()}

    # What the features look like, season by season.
    by = {}
    for (s, g), d in out.groupby(["season", "group"]):
        src = d["speed_source"].value_counts().to_dict()
        by[f"{s} {g}"] = {"pas": int(len(d)), "rookie_flag_pct": round(100 * float(d["rookie_flag"].mean()), 2),
                          "speed_missing_pct": round(100 * float(d["speed"].isna().mean()), 3), "speed_source": {k: int(v) for k, v in src.items()},
                          "mean_xwoba": round(float(d["xwoba"].mean()), 4), "mean_speed": round(float(d["speed"].mean()), 3)}
    c["by_season"] = by

    r = records
    c["records_2026"] = {"hitters": int(len(r)), "with_mdp": int(r["has_mdp"].sum()), "without_sprint_speed": int(len(no_speed)),
                         "pas_of_hitters_without_speed": int(no_speed["pas_2026"].sum()),
                         "without_speed_rookies": int(no_speed["rookie_in_our_range"].sum()),
                         "without_speed_with_an_earlier_speed": int(no_speed["latest_earlier_speed_season"].notna().sum()),
                         "lineup_slot_ties": int(r["lineup_slot_tied"].sum()), "handedness": r["handedness"].value_counts().to_dict(),
                         "switch_hitters_with_under_5pct_from_one_side": int(((r["handedness"] == "S") & (r["share_pas_batting_left"].between(0, 0.05) | r["share_pas_batting_left"].between(0.95, 1))).sum()),
                         "rookie_flag_on_at_end": int(r["rookie_flag_end"].sum()),
                         "end_xwoba_vs_savant_corr": round(float(r["xwoba_end"].corr(r["savant_xwoba_2026"])), 4),
                         "end_xwoba_vs_savant_corr_100_plus": round(float(r.loc[r["pas_2026"] >= 100, "xwoba_end"].corr(r.loc[r["pas_2026"] >= 100, "savant_xwoba_2026"])), 4),
                         "end_xwoba_weight_on_2026_hitters_500_plus": {"hitters": int((r["xwoba_denominator_2026"] >= 500).sum()),
                                                                      "median": round(float(r.loc[r["xwoba_denominator_2026"] >= 500, "xwoba_end_weight_on_2026"].median()), 3)},
                         "end_speed_vs_savant_max_abs_gap": round(float((r["speed_end"] - r["savant_sprint_speed_2026"]).abs().max()), 3),
                         "with_mdp_pas_2026_min_median": [int(r.loc[r["has_mdp"], "pas_2026"].min()), float(r.loc[r["has_mdp"], "pas_2026"].median())],
                         "bunt_attempt_rate_with_mdp": round(float(r.loc[r["has_mdp"], "bunt_attempt_pas_2026"].sum() / r.loc[r["has_mdp"], "pas_2026"].sum()), 4)}
    return c


if __name__ == "__main__":
    main()
