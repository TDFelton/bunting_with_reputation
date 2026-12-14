"""Data access helpers shared by the Phase 1 scripts.

Savant attack zones (ASK A4): each pitch's zone is Savant's own label, downloaded through the
"Attack Zones" filter of Savant's Statcast search (one request per zone and date window).
`attack_zone_pct` reproduces Tango's published definition and is used only to check that
Savant's labels really are those four zones.

PA table (PLAN 1.1): `pa_table` turns one season's pitches into one row per plate appearance,
using the Phase 0 definitions (PA, bunt classes, first-pitch alignment, lineup slots).

Bunt histories (PLAN 1.3): `bunt_history` puts each batter's regular-season PAs in order with the bunt flag.

Base-out by lineup slot (PLAN 1.4): `base_out_by_slot` gives the share of each slot's PAs that start in each
base-out state, the MDP's next-state distribution.
"""
from urllib.parse import quote

import numpy as np
import pandas as pd

from buntrl import config

PA_KEY = ["game_pk", "at_bat_number"]
HALF_INNING = ["game_pk", "inning", "inning_topbot"]
TEAM_GAME = ["game_pk", "batting_team"]
# Raw Statcast columns pa_table reads.
PA_SOURCE_COLS = PA_KEY + [
    "game_type", "game_date", "pitch_number", "batter", "pitcher", "stand", "p_throws", "inning",
    "inning_topbot", "home_team", "away_team", "outs_when_up", "on_1b", "on_2b", "on_3b", "bat_score",
    "fld_score", "post_bat_score", "description", "des", "events", config.IF_ALIGNMENT_COL, "delta_run_exp"]
BUNT_CLASSES = ["bunt_strikeout", "bunt_in_play", "other_ending"]   # Phase 0 Check 1c, in this order
# The 24 base-out labels, as base_out_state writes them: '___ 0', '1__ 0', ..., '123 2'.
BASE_OUT_STATES = [f"{a}{b}{c} {o}" for o in range(3) for c in "_3" for b in "_2" for a in "_1"]

# The request pybaseball 2.2.7 sends for a date range (pybaseball/statcast.py, _SC_SMALL_REQUEST),
# with the attack-zone filter (hfNewZones) and game types (hfGT) filled in.
_SEARCH_CSV = ("/statcast_search/csv?all=true&hfPT=&hfAB=&hfBBT=&hfPR=&hfZ=&stadium=&hfBBL="
               "&hfNewZones={zones}&hfGT={game_types}&hfSea=&hfSit=&player_type=pitcher&hfOuts=&opponent="
               "&pitcher_throws=&batter_stands=&hfSA=&game_date_gt={start}&game_date_lt={end}&team=&position="
               "&hfRO=&home_road=&hfFlag=&metric_1=&hfInn=&min_pitches=0&min_results=0&group_by=name"
               "&sort_col=pitches&player_event_sort=h_launch_speed&sort_order=desc&min_abs=0&type=details&")


def _savant_list(values) -> str:
    """Savant's multi-select format: each value followed by '|', URL-encoded ('1|2|' -> '1%7C2%7C')."""
    return quote("".join(f"{v}|" for v in values), safe="")


def attack_zone_search_path(zone: str, start: str, end: str) -> str:
    """Path (after SAVANT_ROOT_URL) of the Statcast search CSV for one Savant attack zone.

    zone: a key of config.ATTACK_ZONE_CODES. start, end: 'YYYY-MM-DD', both inclusive.
    """
    return _SEARCH_CSV.format(zones=_savant_list(config.ATTACK_ZONE_CODES[zone]),
                              game_types=_savant_list(config.SAVANT_GAME_TYPES), start=start, end=end)


def attack_zone_pct(plate_x, plate_z, sz_top, sz_bot, ball_radius_in: float) -> np.ndarray:
    """Tango's location measure: % of the way from the zone's center (0) to its border (100).

    plate_x, plate_z, sz_top, sz_bot are in feet, as in Statcast. Side to side and up and down are
    measured separately and the larger one counts, so the zones are rectangular rings.
    ball_radius_in widens the border by that many inches on every side (0 = the bare zone).
    """
    r = ball_radius_in / 12
    half_width = config.PLATE_WIDTH_IN / 24 + r
    half_height = (np.asarray(sz_top) - np.asarray(sz_bot)) / 2 + r
    center_z = (np.asarray(sz_top) + np.asarray(sz_bot)) / 2
    x_pct = np.abs(np.asarray(plate_x)) / half_width
    z_pct = np.abs(np.asarray(plate_z) - center_z) / half_height
    return 100 * np.maximum(x_pct, z_pct)


def zone_from_pct(pct) -> np.ndarray:
    """Savant zone name for each location %, using Tango's boundaries (config.ATTACK_ZONE_PCT_BOUNDS).

    A pitch exactly on a boundary goes to the inner zone. Missing locations give None.
    """
    pct = np.asarray(pct, dtype=float)
    names = np.array(list(config.ATTACK_ZONE_CODES), dtype=object)
    out = names[np.searchsorted(config.ATTACK_ZONE_PCT_BOUNDS, np.nan_to_num(pct), side="left")]
    out[np.isnan(pct)] = None
    return out


def base_out_state(df: pd.DataFrame) -> pd.Series:
    """Base-out label like '1_3 1' (runners on 1st and 3rd, 1 out); '___ 0' = bases empty, 0 out.

    A base is occupied when its on_1b / on_2b / on_3b runner id is present (Phase 0 method).
    """
    runners = (np.where(df["on_1b"].notna(), "1", "_").astype(object) + np.where(df["on_2b"].notna(), "2", "_")
               + np.where(df["on_3b"].notna(), "3", "_"))
    return pd.Series(runners, index=df.index) + " " + df["outs_when_up"].astype(int).astype(str)


def next_count(balls: int, strikes: int, result: str) -> tuple[int, int] | None:
    """The count after a pitch, or None when the pitch ended the PA. A foul with 2 strikes changes nothing."""
    if result == "ball":
        return None if balls == config.MAX_BALLS else (balls + 1, strikes)
    if result in ("called_strike", "whiff", "foul_bunt", "missed_bunt"):
        return None if strikes == config.MAX_STRIKES else (balls, strikes + 1)
    if result == "foul":
        return (balls, min(strikes + 1, config.MAX_STRIKES))
    return None     # in play, fair bunt or hit by pitch


def pitch_table(pitches: pd.DataFrame, pa: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per pitch of a real PA with its result, the batter's action and bunt phase (PLAN 1.1).

    `pitches` is one season's raw rows. `pa` is the PA table. Results come from
    config.PITCH_RESULT_MAP; an unmapped `description` is an error. bunt_phase is measured on every pitch
    of the PA, before any row is dropped, so an unlocated first attempt still counts: no_attempt, before,
    first_attempt or after. Unlocated pitches stay in this frame; the caller drops them.
    Returns the table and a check on the count: does each pitch's result give the next pitch's count?
    """
    unmapped = sorted(set(pitches["description"]) - set(config.PITCH_RESULT_MAP))
    if unmapped:
        raise ValueError(f"descriptions with no mapping: {unmapped}")
    keep = PA_KEY + ["bunt_class", "bunt_attempt", "alignment", "base_out", "events", "season", "group", "lineup_slot"]
    p = pitches.sort_values(PA_KEY + ["pitch_number"]).merge(
        pa[keep].rename(columns={"base_out": "base_out_start", "events": "pa_events", "bunt_attempt": "bunt_attempt_pa"}), on=PA_KEY)
    mapped = p["description"].map(config.PITCH_RESULT_MAP)
    p["result"], p["action"] = mapped.str[0], mapped.str[1]
    g = p.groupby(PA_KEY, sort=False)
    p["is_final_pitch"] = g.cumcount(ascending=False) == 0
    fair = p["is_final_pitch"] & (p["result"] == "in_play") & (p["bunt_class"] == "bunt_in_play")
    p.loc[fair, "result"], p.loc[fair, "action"] = "fair_bunt", "bunt"

    is_attempt = p["action"] == "bunt"
    first = p.loc[is_attempt].groupby(PA_KEY)["pitch_number"].min().rename("first_attempt_pitch")
    p = p.join(first, on=PA_KEY)
    number, first_at = p["pitch_number"].astype(float).to_numpy(), p["first_attempt_pitch"].astype(float).to_numpy()
    p["bunt_phase"] = np.select([np.isnan(first_at), number < first_at, number == first_at],
                                ["no_attempt", "before", "first_attempt"], default="after")

    # Does the mapping explain the counts? Compare each pitch's expected next count with the next row's.
    b, s, res = p["balls"].to_numpy(dtype=int), p["strikes"].to_numpy(dtype=int), p["result"].to_numpy()
    expected = [next_count(int(x), int(y), r) for x, y, r in zip(b, s, res)]
    has_next = ~p["is_final_pitch"].to_numpy()
    # As floats: on Statcast's nullable integers, comparing with a missing value would raise an error.
    nb, ns = p["balls"].astype(float).shift(-1).to_numpy(), p["strikes"].astype(float).shift(-1).to_numpy()
    same = np.array([e is not None and e == (nb[i], ns[i]) for i, e in enumerate(expected)])
    bad = has_next & ~same
    final = p[p["is_final_pitch"]]
    ended = final["result"].isin(["in_play", "fair_bunt", "hit_by_pitch"]) \
        | ((final["result"] == "ball") & (final["balls"] == config.MAX_BALLS)) \
        | (final["result"].isin(["called_strike", "whiff", "foul_bunt", "missed_bunt"]) & (final["strikes"] == config.MAX_STRIKES))
    check = {"pitch_pairs": int(has_next.sum()), "next_count_matches": int((has_next & same).sum()),
             "mismatch_examples": p.loc[bad, "description"].value_counts().head(6).to_dict(),
             "pas": int(len(final)), "final_pitch_explains_the_end": int(ended.sum()),
             "unexplained_endings_by_event": final.loc[~ended, "pa_events"].value_counts().head(8).to_dict()}
    return p, check


def apply_mlb_bunt_tags(pa: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """Mark as fair bunts the plays MLB's batted-ball tag calls bunts but `des` can't name (A4, doc.md D045).

    Errors and fielder's choices never name the batted-ball type in `des`. Adds bunt_class_text, the
    label from the text alone, and bunt_from_mlb_tag (0/1), so these plays can be dropped again.
    A play already labeled from the text keeps its label; a foul or missed bunt followed by one of these
    plays moves from other_ending to bunt_in_play, because its final pitch was a fair bunt.
    """
    is_bunt = tags["trajectory"].fillna("").str.startswith(config.MLB_BUNT_TRAJECTORY_PREFIX)
    out = pa.merge(tags.loc[is_bunt, PA_KEY].assign(_tagged=True), on=PA_KEY, how="left")
    new = out["_tagged"].fillna(False).astype(bool) & (out["bunt_class"] != "bunt_in_play")
    out["bunt_class_text"] = out["bunt_class"]
    out.loc[new, "bunt_class"] = "bunt_in_play"
    out["bunt_attempt"] = out["bunt_class"].notna().astype("int8")
    out["bunt_from_mlb_tag"] = new.astype("int8")
    return out.drop(columns="_tagged")


def lineup_slots(pa: pd.DataFrame) -> pd.DataFrame:
    """Batting-order slot (1-9) of every PA, and whether its batter started the game.

    `pa` must hold real PAs only. They follow the batting order, so the n-th PA of a team-game
    (at_bat_number order, n = 0, 1, ...) is slot n mod 9 + 1, and a substitute gets the slot he
    actually bats in (decided 2026-10-30; Phase 0 gave substitutes no slot). Checked 2026-10-30:
    this equals every starter's first-time-through slot in 100% of starters' 2023-2026 PAs, and
    MLB StatsAPI's battingOrder for all 68 PAs of game 822926, its 3 substitutes included.
    A starter is a batter among the first 9 PAs of his team-game.
    """
    order = pa.sort_values(PA_KEY)
    n = order.groupby(TEAM_GAME, sort=False).cumcount()
    starters = order.loc[n < config.LINEUP_SLOTS, TEAM_GAME + ["batter"]].drop_duplicates().assign(is_starter=True)
    is_starter = pa[TEAM_GAME + ["batter"]].merge(starters, how="left", on=TEAM_GAME + ["batter"])["is_starter"]
    return pd.DataFrame({"lineup_slot": (n % config.LINEUP_SLOTS + 1).reindex(pa.index).astype("Int64"),
                         "is_starter": is_starter.fillna(False).astype(bool).to_numpy()}, index=pa.index)


def pa_table(pitches: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per plate appearance (PLAN 1.1) from one season's pitches, all game types kept.

    A PA is a (game_pk, at_bat_number) whose final pitch has `events` other than
    config.NON_PA_EVENTS (Phase 0 Step 0; reproduces B-Ref's PA totals). Keys that aren't PAs
    (truncated_pa, or no `events` on any pitch) are dropped from the table, but they still count
    when finding the base-out state the next batter starts from.

    Returns (PA table, dropped keys). Runs are in runs; the run-value columns that need a
    run-expectancy table are added in PLAN 1.1b.
    """
    p = pitches.sort_values(PA_KEY + ["pitch_number"])
    g = p.groupby(PA_KEY, sort=True)
    first, last = g.head(1).set_index(PA_KEY), g.tail(1).set_index(PA_KEY)
    top = first["inning_topbot"] == "Top"

    # Bunt classes, assigned in Phase 0's order so each bunt-attempt PA gets exactly one.
    any_bunt_strike = p["description"].isin(config.BUNT_STRIKE_DESCRIPTIONS).groupby(
        [p[c] for c in PA_KEY]).any()
    final_des_bunt = last["des"].fillna("").str.contains(config.BUNT_DES_REGEX, case=False, regex=True)
    bunt_class = np.select(
        [last["description"].isin(config.BUNT_STRIKE_DESCRIPTIONS) & last["events"].isin(config.STRIKEOUT_EVENTS),
         last["description"].isin(config.IN_PLAY_DESCRIPTIONS) & final_des_bunt,
         any_bunt_strike.reindex(last.index).to_numpy()],
        BUNT_CLASSES, default=None)

    label = first[config.IF_ALIGNMENT_COL]
    alignment = np.select([label.isin(config.ALIGNMENT_STRATEGIC_LABELS), label.isin(config.ALIGNMENT_NORMAL_LABELS)],
                          ["Strategic", "Normal"], default=None)
    half_end_score = p.groupby(HALF_INNING)["post_bat_score"].max().rename("half_end_score")

    k = pd.DataFrame({
        "season": season,
        "game_type": first["game_type"],
        "group": np.where(first["game_type"].isin(config.REGULAR_SEASON_TYPES), "regular", "postseason"),
        "game_date": first["game_date"],
        "batter": first["batter"], "pitcher": first["pitcher"],
        "batting_team": first["away_team"].where(top, first["home_team"]),
        "fielding_team": first["home_team"].where(top, first["away_team"]),
        "inning": first["inning"], "inning_topbot": first["inning_topbot"],
        "outs": first["outs_when_up"].astype(int),
        "base_out": base_out_state(first),
        "score_diff": first["bat_score"] - first["fld_score"],   # batting team's lead at PA start
        "stand": first["stand"], "p_throws": first["p_throws"],
        "bunt_class": bunt_class,
        "unclassified_bunt_des": final_des_bunt & pd.isna(bunt_class),   # should never happen
        "if_alignment_first": label, "alignment": alignment,
        "n_pitches": g.size(),
        "events": last["events"], "des": last["des"],
        "bat_score_start": first["bat_score"],
        "runs_in_pa": last["post_bat_score"] - first["bat_score"],
        "sum_delta_run_exp": g["delta_run_exp"].sum(min_count=1),   # comparison column only (Phase 0 Q1)
    }, index=first.index).reset_index()   # first and last share this (sorted) key order
    k["bases"] = k["base_out"].str[:3]
    k = k.join(half_end_score, on=HALF_INNING)
    k["runs_to_end_of_half"] = k["half_end_score"] - k["bat_score_start"]
    # State the next batter starts from: the next key in the same half-inning, PA or not.
    # <NA> means this PA ended the half-inning (RE = 0 in PLAN 1.1b).
    same_half = (k[HALF_INNING].shift(-1) == k[HALF_INNING]).all(axis=1)
    k["next_base_out"] = k["base_out"].shift(-1).where(same_half)

    is_pa = k["events"].notna() & ~k["events"].isin(config.NON_PA_EVENTS)
    dropped = k.loc[~is_pa, ["group", "events"]].assign(
        reason=lambda d: np.where(d["events"].isna(), "no_events", d["events"]))
    pa = k[is_pa].copy()
    pa[["lineup_slot", "is_starter"]] = lineup_slots(pa)
    pa["bunt_attempt"] = pa["bunt_class"].notna().astype("int8")
    pa["sac_bunt"] = pa["events"].isin(config.SAC_BUNT_EVENTS).astype("int8")
    cols = ["season", "game_type", "group", "game_date", "game_pk", "at_bat_number", "batter", "pitcher",
            "batting_team", "fielding_team", "inning", "inning_topbot", "outs", "bases", "base_out",
            "score_diff", "stand", "p_throws", "lineup_slot", "is_starter", "bunt_attempt", "bunt_class", "sac_bunt",
            "unclassified_bunt_des", "if_alignment_first", "alignment", "n_pitches", "events", "des",
            "bat_score_start", "runs_in_pa", "runs_to_end_of_half", "next_base_out", "sum_delta_run_exp"]
    return pa[cols].reset_index(drop=True), dropped.reset_index(drop=True)


# Sorting by these gives the order PAs were played (D078). game_pk would only break a tie between two of a batter's
# games with the same place in one day; none occur in 2023-2026 (results/phase1/play_order_checks.json).
PLAY_ORDER = ["play_date", "game_order", "game_pk", "at_bat_number"]


def play_order(pa: pd.DataFrame, schedule: pd.DataFrame, plays: pd.DataFrame) -> pd.DataFrame:
    """When MLB says each PA was played (D078), from its regular-season schedule and the play times of resumed games.

    - play_date: the local date the PA was played. It equals game_date except in the later part of a game suspended
      and finished on another day. Statcast dates the whole game by its first date (D077), but a PA that started at
      or after the resumption was played on the resume date.
    - game_order: the game's place in its day. 0 for a suspended game's later part, which started before that day's
      other game every time one was played (D077); otherwise MLB's game number (1, or 2 in a doubleheader).
    - resumed_part: 1 for a PA played after a resumption.
    `schedule` and `plays` are data/mlb_schedule.parquet and data/mlb_resumed_game_plays.parquet. Postseason games
    aren't in that schedule: their play_date is game_date and game_order is missing.
    Returns the three columns, aligned with pa's index.
    """
    played = schedule["status"].isin(config.SCHEDULE_PLAYED_STATUSES)
    by_game = lambda d, col: d.drop_duplicates("game_pk").set_index("game_pk")[col]  # noqa: E731
    game_number = by_game(schedule[played & schedule["resumed_from_date"].isna()], "game_number")
    resume_start = by_game(schedule[schedule["resumed_from_date"].notna()], "start_time_utc")
    resume_date = by_game(schedule[schedule["resume_game_date"].notna()], "resume_game_date")
    p = plays[plays["game_pk"].isin(resume_start.index)]
    later = pd.to_datetime(p["start_time_utc"], utc=True) >= pd.to_datetime(p["game_pk"].map(resume_start), utc=True)
    moved = p.loc[later, PA_KEY].astype("int64").assign(resume_date=p.loc[later, "game_pk"].map(resume_date).to_numpy())
    keys = pa[PA_KEY].astype("int64").reset_index(drop=True)
    j = keys.merge(moved, on=PA_KEY, how="left", validate="one_to_one")
    resumed = j["resume_date"].notna().to_numpy()
    number = keys["game_pk"].map(game_number).astype("Int64").to_numpy()
    return pd.DataFrame({"play_date": pa["game_date"].mask(resumed, j["resume_date"].to_numpy()),
                         "game_order": pd.array(np.where(resumed, 0, number), dtype="Int64"),
                         "resumed_part": resumed.astype("int8")}, index=pa.index)


def bunt_history(pa: pd.DataFrame) -> pd.DataFrame:
    """Each batter's regular-season PAs in the order he batted, with the bunt flag (PLAN 1.3).

    Phase 2 runs the opponent's belief through this sequence: b <- (1 - rho) b + rho 1[bunt] after each
    PA, across seasons with no reset. Postseason PAs are left out, so a postseason bunt doesn't move b
    (D075). PAs with no first-pitch alignment stay in: opponents saw those bunts too (D028).
    Order is when MLB says each PA was played (PLAY_ORDER; D078, replacing D031): a doubleheader's games
    by MLB's game number, and a suspended game's later part on the day it was played. pa needs the
    play_order columns.

    Columns: seq = his PAs before this one (0 at his first PA in the data); bunts_before = his bunt
    attempts before this one; bunt_from_mlb_tag marks the bunts found through MLB's tag (D057).
    """
    order = ["batter"] + PLAY_ORDER
    h = pa.loc[pa["group"] == "regular", order + ["season", "game_date", "bunt_attempt", "bunt_from_mlb_tag"]]
    h = h.sort_values(order, kind="stable").reset_index(drop=True)
    by = h.groupby("batter", sort=False)
    h["seq"] = by.cumcount().astype("int64")
    h["bunts_before"] = (by["bunt_attempt"].cumsum() - h["bunt_attempt"]).astype("int64")
    return h[["batter", "seq", "season", "play_date", "game_date", "game_order", "game_pk", "at_bat_number", "bunt_attempt",
              "bunts_before", "bunt_from_mlb_tag"]]


def base_out_by_slot(pa: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """q_k(bo): the share of lineup slot k's PAs that start in each base-out state (PLAN 1.4).

    The MDP draws the next PA's base-out state from the row for the batter's most common slot, whatever
    he did this PA (CLAUDE.md, "Transitions"). One season's regular-season PAs (D079). All of them count:
    PAs with no first-pitch alignment (this table doesn't use f; D028) and PAs in innings 9 and later,
    extra innings' automatic runner included. A substitute's PA counts in the slot he bats in (D030).

    Returns (counts, shares), each 9 rows (slots 1-9) by the 24 states in BASE_OUT_STATES order. A state
    none of a slot's PAs started in is 0, not missing.
    """
    d = pa.loc[(pa["group"] == "regular") & (pa["season"] == season), ["lineup_slot", "base_out"]]
    slots = pd.Index(range(1, config.LINEUP_SLOTS + 1), name="lineup_slot")
    bad = d[d.isna().any(axis=1) | ~d["base_out"].isin(BASE_OUT_STATES) | ~d["lineup_slot"].isin(slots)]
    if len(bad):
        raise ValueError(f"{len(bad)} PAs with a missing or unknown slot or base-out label, e.g. {bad.head(3).to_dict('records')}")
    counts = pd.crosstab(d["lineup_slot"].astype("int64"), d["base_out"]).reindex(
        index=slots, columns=BASE_OUT_STATES, fill_value=0)
    counts.columns.name = None
    empty = counts.index[counts.sum(axis=1) == 0].tolist()
    if empty:
        raise ValueError(f"slots with no PAs in {season}: {empty}")
    return counts, counts.div(counts.sum(axis=1), axis=0)
