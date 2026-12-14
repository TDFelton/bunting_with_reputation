"""PLAN 1.3: every batter's regular-season PAs, 2023-2026, in the order he batted, with the bunt flag.

Phase 2 runs the opponent's belief b through these sequences. The order is when MLB says each PA was played
(D078, replacing D031): play_date, game_order and at_bat_number from the PA table (scripts/phase1_tables.py order).
The checks compare the result with Statcast's own order (game_date, game_pk), the order D077 measured against.

Writes data/derived/bunt_history.parquet and results/phase1/bunt_history_checks.json.
Usage: python scripts/phase1_bunt_histories.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY, PLAY_ORDER, bunt_history  # noqa: E402

STATCAST_ORDER = ["batter", "game_date", "game_pk", "at_bat_number"]   # the order before D078
BELIEF_TOL = 0.001                      # a belief change at least this large is counted as a change


def beliefs(h: pd.DataFrame, rho: float) -> pd.Series:
    """Belief entering each PA from b = 0: b <- (1 - rho) b + rho 1[bunt] after each PA (PLAN Test 1).

    Starting at 0 isolates what the bunt flags do; the starting belief is ASK B2 (Phase 2).
    lfilter gives the belief after each PA; the one entering a PA is the previous PA's.
    """
    after = h.groupby("batter", sort=False)["bunt_attempt"].transform(
        lambda x: lfilter([rho], [1.0, -(1.0 - rho)], x.to_numpy(dtype=float)))
    entering = after.groupby(h["batter"], sort=False).shift(1).fillna(0.0)
    return pd.Series(entering.to_numpy(), index=pd.MultiIndex.from_frame(h[PA_KEY]))


def order_effect(h: pd.DataFrame, alt: pd.DataFrame) -> dict:
    """How far another order of the same PAs moves each PA's history, compared with the built one."""
    a = alt.assign(seq_alt=alt.groupby("batter").cumcount())
    a["bunts_before_alt"] = a.groupby("batter")["bunt_attempt"].cumsum() - a["bunt_attempt"]
    m = h.merge(a[PA_KEY + ["seq_alt", "bunts_before_alt"]], on=PA_KEY, validate="one_to_one")
    moved = m["seq"] != m["seq_alt"]
    out = {"pas_whose_position_changes": int(moved.sum()),
           "pas_whose_bunts_before_change": int((m["bunts_before"] != m["bunts_before_alt"]).sum()),
           "bunt_attempt_pas_whose_position_changes": int((moved & (m["bunt_attempt"] == 1)).sum()),
           "belief_from_zero": {}}
    for rho in config.RHO_SWEEP:
        d = (beliefs(h, rho) - beliefs(alt, rho).reindex(pd.MultiIndex.from_frame(h[PA_KEY]))).abs()
        out["belief_from_zero"][f"rho_{rho}"] = {"pas_changed_by_at_least_0.001": int((d >= BELIEF_TOL).sum()),
                                                 "max_change": round(float(d.max()), 4)}
    return out


def schedule_checks(h: pd.DataFrame, sched: pd.DataFrame) -> dict:
    """Statcast's dates against MLB's schedule, and the two issues D077 found."""
    played = sched[sched["status"].isin(config.SCHEDULE_PLAYED_STATUSES)]
    ours = h.groupby("game_pk")["game_date"].first()
    dates = played.groupby("game_pk")["official_date"].agg(set)
    in_both = ours.index.intersection(dates.index)
    same_date = pd.Series([ours[g] in dates[g] for g in in_both], index=in_both)
    # Doubleheaders: Statcast batter-days with two games, and how often game_pk runs against MLB's game number.
    games = h[h["game_order"] > 0].drop_duplicates(["batter", "play_date", "game_pk"])
    two = games.groupby(["batter", "play_date"])["game_pk"].transform("size") > 1
    flipped = games[two].sort_values(["batter", "play_date", "game_pk"]).groupby(["batter", "play_date"])["game_order"].agg(
        lambda v: not v.is_monotonic_increasing)
    dh_pas = h.merge(games.loc[two, ["batter", "play_date"]].drop_duplicates(), on=["batter", "play_date"])
    later = h[h["play_date"] != h["game_date"]]
    by_game = later.groupby("game_pk").agg(statcast_date=("game_date", "first"), play_date=("play_date", "first"),
                                           pas=("bunt_attempt", "size"), bunt_attempts=("bunt_attempt", "sum"))
    by_game["days_later"] = (pd.to_datetime(by_game["play_date"]) - pd.to_datetime(by_game["statcast_date"])).dt.days
    return {
        "statcast_games": int(len(ours)), "mlb_played_games": int(played["game_pk"].nunique()),
        "statcast_games_not_in_mlb_schedule": int(len(ours.index.difference(dates.index))),
        "mlb_played_games_not_in_statcast": int(len(dates.index.difference(ours.index))),
        "statcast_date_differs_from_mlb_official_date": int((~same_date).sum()),
        "doubleheaders": {
            "batter_days_with_two_games": int(len(flipped)),
            "of_them_game_pk_order_differs_from_mlb_game_number": int(flipped.sum()),
            "pas_on_those_days": int(len(dh_pas)), "bunt_attempts_on_those_days": int(dh_pas["bunt_attempt"].sum())},
        "resumed_games": {
            "games_listed_as_finished_on_a_later_date": int(sched.loc[sched["resumed_from_date"].notna(), "game_pk"].nunique()),
            "games_with_pas_after_the_resumption": int(len(by_game)),
            "pas_played_after_the_resumption": int(len(later)), "bunt_attempts_among_them": int(later["bunt_attempt"].sum()),
            "batters": int(later["batter"].nunique()),
            "by_game": by_game.reset_index().to_dict("records")}}


def run_checks(h: pd.DataFrame, pa: pd.DataFrame, records: pd.DataFrame) -> dict:
    reg = pa[pa["group"] == "regular"]
    post = pa[pa["group"] == "postseason"]
    by = h.groupby("batter")
    order = h[["batter"] + PLAY_ORDER].astype({"game_order": "int64"})
    sorted_ok = pd.MultiIndex.from_frame(order).is_monotonic_increasing
    lengths = by.size()
    attempts = by["bunt_attempt"].sum()
    first_season = by["season"].min()
    mdp = records.loc[records["has_mdp"], "batter"]
    top = attempts.sort_values(ascending=False)
    return {
        "rows": int(len(h)),
        "by_season": {int(s): {"pas": int(len(g)), "pas_in_pa_table": int((reg["season"] == s).sum()),
                               "bunt_attempts": int(g["bunt_attempt"].sum()),
                               "bunt_attempts_in_pa_table": int(reg.loc[reg["season"] == s, "bunt_attempt"].sum()),
                               "from_mlb_tag": int(g["bunt_from_mlb_tag"].sum())} for s, g in h.groupby("season")},
        "postseason_left_out": {"pas": int(len(post)), "bunt_attempts": int(post["bunt_attempt"].sum())},
        "pas_with_no_alignment_kept": int(reg["alignment"].isna().sum()),
        "keys_unique": bool(not h.duplicated(PA_KEY).any()),
        "every_key_in_pa_table": bool(h[PA_KEY].merge(reg[PA_KEY], on=PA_KEY, how="left", indicator=True)["_merge"].eq("both").all()),
        "sorted_by_batter_and_play_order": bool(sorted_ok),
        "season_never_decreases_within_a_batter": bool((by["season"].diff().fillna(0) >= 0).all()),
        "seq_runs_0_to_n_minus_1": bool((by["seq"].max() == lengths - 1).all() and (by["seq"].min() == 0).all()),
        "bunts_before_last_plus_last_equals_total": bool(
            (by["bunts_before"].last() + by["bunt_attempt"].last() == attempts).all()),
        "batters": {
            "all": int(len(lengths)), "by_first_season": first_season.value_counts().sort_index().rename(int).to_dict(),
            "history_pas_quantiles": {str(q): float(lengths.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "with_at_least_one_bunt_attempt": int((attempts > 0).sum()),
            "with_10_or_more": int((attempts >= 10).sum()),
            "share_of_attempts_by_top_50": round(float(top.head(50).sum() / top.sum()), 3),
            "top_10": [{"batter": int(b), "attempts": int(n), "pas": int(lengths[b])} for b, n in top.head(10).items()]},
        "mdp_hitters_2026": {
            "hitters": int(len(mdp)), "in_histories": int(mdp.isin(lengths.index).sum()),
            "history_pas_quantiles": {str(q): float(lengths.reindex(mdp).quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "first_season": first_season.reindex(mdp).value_counts().sort_index().rename(int).to_dict(),
            "with_no_bunt_attempt_2023_2026": int((attempts.reindex(mdp) == 0).sum()),
            "with_at_least_one": int((attempts.reindex(mdp) > 0).sum()),
            "with_10_or_more": int((attempts.reindex(mdp) >= 10).sum())}}


def main() -> None:
    pa = pd.read_parquet(config.PA_TABLE_FILE, columns=["season", "group", "game_date", "game_pk", "at_bat_number", "batter", "bunt_attempt",
                                                        "bunt_from_mlb_tag", "alignment", "play_date", "game_order"])
    pa[["game_pk", "at_bat_number", "batter"]] = pa[["game_pk", "at_bat_number", "batter"]].astype("int64")
    h = bunt_history(pa)
    config.DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    h.to_parquet(config.BUNT_HISTORY_FILE, index=False)

    sched = pd.read_parquet(config.DATA_DIR / config.RAW_MLB_SCHEDULE_FILE)
    records = pd.read_csv(config.BATTER_RECORDS_FILE)
    out = run_checks(h, pa, records)
    out["against_mlb_schedule"] = schedule_checks(h, sched)
    statcast = h.sort_values(STATCAST_ORDER, kind="stable").reset_index(drop=True)
    out["change_from_statcast_order"] = order_effect(h, statcast)   # should equal D077's "both" row
    config.PHASE1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.PHASE1_RESULTS_DIR / "bunt_history_checks.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
