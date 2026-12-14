"""Brief Check 1: bunt types, counts and exact spellings, by season, regular season vs. postseason.

  a. every pitch `description` containing "bunt", with counts
  b. PAs whose final `des` matches config.BUNT_DES_REGEX: every `events` value, counts, 3 example des
  c. every PA with a bunt attempt, in exactly one group (checked in this order):
       bunt_strikeout  final pitch is a bunt-type strike and `events` is a strikeout
       bunt_in_play    final pitch is in play and final `des` mentions a bunt
       other_ending    a bunt attempt earlier in the PA, which then ended some other way
  d. bunt-attempt PAs per batter: counts at >=1, >=5, >=10, >=20 and the top 15 with names
  e. cross-checks: sac bunts vs. B-Ref SH, FanGraphs bunt totals, David Hamilton's bunt hits

A PA is a (game_pk, at_bat_number) whose final pitch has `events` not in config.NON_PA_EVENTS
(Step 0: this reproduces B-Ref PA totals exactly). Bunt attempts in the non-PA keys are
counted separately.

Writes results/phase0/check1_*.csv and results/phase0/check1_summary.json.
Usage: python checks/check1_bunts.py
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402

# Our own cache, so the Chadwick name register is current (pybaseball reads this at import).
os.environ["PYBASEBALL_CACHE"] = str(config.PYBASEBALL_CACHE_DIR)
from pybaseball import playerid_lookup, playerid_reverse_lookup  # noqa: E402

PA_KEY = ["game_pk", "at_bat_number"]
COLS = PA_KEY + ["game_type", "game_date", "pitch_number", "batter", "description", "des", "events",
                 "bb_type", "inning_topbot", "home_team", "away_team"]
GROUPS = {"regular": config.REGULAR_SEASON_TYPES, "postseason": config.POSTSEASON_TYPES}
CLASSES = ["bunt_strikeout", "bunt_in_play", "other_ending"]
THRESHOLDS = (1, 5, 10, 20)
N_EXAMPLES = 3


def pa_table(pitches: pd.DataFrame) -> pd.DataFrame:
    """One row per PA key: final pitch fields plus whether any pitch was a bunt-type strike."""
    pitches = pitches.sort_values(PA_KEY + ["pitch_number"])
    any_bunt_strike = pitches["description"].isin(config.BUNT_STRIKE_DESCRIPTIONS) \
        .groupby([pitches[k] for k in PA_KEY]).any().rename("any_bunt_strike")
    last = pitches.groupby(PA_KEY).tail(1).set_index(PA_KEY)
    pa = last.join(any_bunt_strike)
    pa["is_pa"] = pa["events"].notna() & ~pa["events"].isin(config.NON_PA_EVENTS)
    pa["final_des_bunt"] = pa["des"].fillna("").str.contains(config.BUNT_DES_REGEX, case=False, regex=True)
    final_bunt_strike = pa["description"].isin(config.BUNT_STRIKE_DESCRIPTIONS)
    final_in_play = pa["description"].isin(config.IN_PLAY_DESCRIPTIONS)

    pa["bunt_class"] = pd.NA
    k = final_bunt_strike & pa["events"].isin(config.STRIKEOUT_EVENTS)
    pa.loc[k, "bunt_class"] = "bunt_strikeout"
    pa.loc[pa["bunt_class"].isna() & final_in_play & pa["final_des_bunt"], "bunt_class"] = "bunt_in_play"
    pa.loc[pa["bunt_class"].isna() & pa["any_bunt_strike"], "bunt_class"] = "other_ending"
    pa["bunt_attempt"] = pa["bunt_class"].notna()
    # Final des mentions a bunt but the PA fits no group: should be zero.
    pa["unclassified_bunt_des"] = pa["final_des_bunt"] & ~pa["bunt_attempt"]
    pa["batting_team"] = pa["away_team"].where(pa["inning_topbot"] == "Top", pa["home_team"])
    return pa.reset_index()


def examples(df: pd.DataFrame, by: str, n: int = N_EXAMPLES) -> pd.DataFrame:
    return df.groupby(by)["des"].apply(lambda s: " || ".join(s.head(n))).rename("examples")


def main() -> None:
    out_dir = config.PHASE0_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    desc_rows, events_rows, class_rows, dist_rows, top_rows, summary = [], [], [], [], [], {}
    all_pa = []

    for season in config.SEASONS:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=COLS)
        for group, types in GROUPS.items():
            p = df[df["game_type"].isin(types)]
            # (a) descriptions containing "bunt"
            d = p.loc[p["description"].str.contains("bunt", case=False, na=False), "description"].value_counts()
            desc_rows += [dict(season=season, group=group, description=k, pitches=int(v)) for k, v in d.items()]

            pa = pa_table(p)
            pa["season"], pa["group"] = season, group
            all_pa.append(pa)
            real = pa[pa["is_pa"]]
            n_pa = len(real)

            # (b) events for PAs whose final des mentions a bunt
            b = real[real["final_des_bunt"]]
            ev = b["events"].value_counts().rename("pas").to_frame().join(examples(b, "events"))
            ev["final_pitch_descriptions"] = b.groupby("events")["description"].apply(
                lambda s: ", ".join(f"{k}={v}" for k, v in s.value_counts().items()))
            for e, r in ev.iterrows():
                events_rows.append(dict(season=season, group=group, events=e, pas=int(r["pas"]),
                                        final_pitch_descriptions=r["final_pitch_descriptions"], examples=r["examples"]))

            # (c) one group per bunt-attempt PA
            cls = real["bunt_class"].value_counts()
            for c in CLASSES:
                class_rows.append(dict(season=season, group=group, bunt_class=c, pas=int(cls.get(c, 0)),
                                       pct_of_pas=round(100 * cls.get(c, 0) / n_pa, 3)))
            summary[f"{season}_{group}"] = {
                "pas": n_pa,
                "bunt_attempt_pas": int(real["bunt_attempt"].sum()),
                "bunt_attempt_pct": round(100 * real["bunt_attempt"].mean(), 3),
                "final_des_bunt_but_final_pitch_bunt_strike": int((real["final_des_bunt"]
                    & real["description"].isin(config.BUNT_STRIKE_DESCRIPTIONS)).sum()),
                "bunt_strikeouts_on_strikeout_double_play": int(((real["bunt_class"] == "bunt_strikeout")
                    & (real["events"] == "strikeout_double_play")).sum()),
                "unclassified_bunt_des": int(real["unclassified_bunt_des"].sum()),
                "non_pa_keys_with_bunt_attempt": int(pa.loc[~pa["is_pa"], "bunt_attempt"].sum()),
                "bunt_in_play_bb_type": {str(k): int(v) for k, v in real.loc[real["bunt_class"] == "bunt_in_play",
                                         "bb_type"].value_counts(dropna=False).items()},
                "sac_bunt_events": {e: int((real["events"] == e).sum()) for e in config.SAC_BUNT_EVENTS},
            }

            # (d) per-batter distribution
            per_batter = real.groupby("batter")["bunt_attempt"].sum()
            dist_rows.append(dict(season=season, group=group,
                                  **{f"batters_ge_{t}": int((per_batter >= t).sum()) for t in THRESHOLDS}))
            top = per_batter.sort_values(ascending=False).head(config.TOP_N_BUNTERS)
            pas_by_batter = real.groupby("batter").size()
            for rank, (bid, n) in enumerate(top.items(), 1):
                team = real.loc[real["batter"] == bid, "batting_team"].mode().iat[0]
                top_rows.append(dict(season=season, group=group, rank=rank, batter=int(bid), team=team,
                                     bunt_attempt_pas=int(n), pas=int(pas_by_batter[bid])))
        print(f"{season}: done", flush=True)

    # Names for the top-bunter table (playerid_reverse_lookup, MLBAM ids; brief "Names").
    top = pd.DataFrame(top_rows)
    names = playerid_reverse_lookup(top["batter"].unique().tolist(), key_type="mlbam")
    names["name"] = names["name_first"].str.title() + " " + names["name_last"].str.title()
    top = top.merge(names[["key_mlbam", "name"]], left_on="batter", right_on="key_mlbam", how="left") \
             .drop(columns="key_mlbam")

    # (e) cross-checks
    pa_all = pd.concat(all_pa, ignore_index=True)
    reg = pa_all[(pa_all["group"] == "regular") & pa_all["is_pa"]]
    in_play_or_k = reg["bunt_class"].isin(["bunt_in_play", "bunt_strikeout"])
    cross = {"sac_bunts_vs_bref": {}}
    for season in config.SEASONS:
        r = reg[reg["season"] == season]
        n_sac = int(r["events"].isin(config.SAC_BUNT_EVENTS).sum())
        cross["sac_bunts_vs_bref"][season] = {"statcast": n_sac, "bref": config.BREF_SACRIFICE_HITS[season]}
    r25 = reg[reg["season"] == 2025]
    cross["fangraphs_2025_share"] = {"statcast_pct": round(100 * in_play_or_k[r25.index].mean(), 3),
                                     "fangraphs_pct": 100 * config.FANGRAPHS_2025_BUNT_SHARE}
    r26 = reg[reg["season"] == 2026]
    dates = pd.to_datetime(r26["game_date"])
    through = pd.Timestamp(config.FANGRAPHS_2026_THROUGH)
    cross["fangraphs_2026_count"] = {
        "fangraphs": config.FANGRAPHS_2026_BUNTS, "through": config.FANGRAPHS_2026_THROUGH,
        **{f"statcast_through_{(through + pd.Timedelta(days=d)).date()}":
           int(in_play_or_k[r26.index][dates <= through + pd.Timedelta(days=d)].sum()) for d in (-1, 0, 1)}}

    ham = playerid_lookup(*config.HAMILTON_NAME)
    ham_rows = []
    for mlbam in ham["key_mlbam"].dropna().astype(int):
        h = reg[(reg["batter"] == mlbam) & (reg["season"] == 2026)]
        if len(h):
            hits = h[(h["bunt_class"] == "bunt_in_play") & h["events"].isin(config.HIT_EVENTS)]
            ham_rows.append({"mlbam": mlbam, "teams_2026": h["batting_team"].value_counts().to_dict(),
                             "bunt_hits_through": int((pd.to_datetime(hits["game_date"])
                                                       <= pd.Timestamp(config.HAMILTON_THROUGH)).sum()),
                             "bunt_hits_season": int(len(hits)),
                             "examples_through": hits.loc[pd.to_datetime(hits["game_date"])
                                                          <= pd.Timestamp(config.HAMILTON_THROUGH),
                                                          ["game_date", "events", "des"]].astype(str).to_dict("records")})
    cross["david_hamilton"] = {"mlb_com": config.HAMILTON_BUNT_HITS, "through": config.HAMILTON_THROUGH,
                               "lookup_candidates": ham[["name_first", "name_last", "key_mlbam",
                                                         "mlb_played_first", "mlb_played_last"]].astype(str)
                                                    .to_dict("records"),
                               "statcast": ham_rows}

    pd.DataFrame(desc_rows).to_csv(out_dir / "check1a_bunt_descriptions.csv", index=False)
    pd.DataFrame(events_rows).to_csv(out_dir / "check1b_bunt_des_events.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out_dir / "check1c_bunt_classes.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(out_dir / "check1d_batter_distribution.csv", index=False)
    top.to_csv(out_dir / "check1d_top_bunters.csv", index=False)
    (out_dir / "check1_summary.json").write_text(json.dumps({"by_season_group": summary, "cross_checks": cross},
                                                            indent=2, default=str))
    print(json.dumps(cross, indent=2, default=str))


if __name__ == "__main__":
    main()
