"""Brief Check 2: alignment labels, regular season, by season.

  - distinct if_/of_fielding_alignment values with counts, at pitch level and PA level.
    PA level is reported two ways: the first pitch of each PA (what PLAN Phase 1-2 uses) and
    the last pitch (what MLB's glossary and Savant's positioning tables turn out to use).
  - sanity vs. MLB's glossary: 2023 shade ~22% of PAs, strategic > 8%, "Infield shift" ~0 from 2023
  - context: infield alignment on the first pitch of bunt-attempt PAs vs. all PAs
Added checks (not in the brief):
  - share of PAs whose infield label changes during the PA
  - 2026 Savant positioning tables (saved by Check 3) vs. Statcast labels: per-batter table,
    Angels team table, and the count of Ohtani's positionData PAs

PAs and bunt attempts are defined as in Step 0 / Check 1 (imported from check1_bunts.py).
Writes results/phase0/check2_*.csv and results/phase0/check2_summary.json.
Usage: python checks/check2_alignment.py   (run check3_positioning.py first)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from buntrl import config  # noqa: E402
from check1_bunts import PA_KEY, pa_table  # noqa: E402  (same folder; same PA and bunt definitions)

IF, OF = config.IF_ALIGNMENT_COL, config.OF_ALIGNMENT_COL
SHADE, STRATEGIC = "Infield shade", "Strategic"
COLS = PA_KEY + ["game_type", "pitch_number", "batter", "stand", "description", "des", "events",
                 "bb_type", "inning_topbot", "home_team", "away_team", "on_1b", "on_2b", "on_3b", IF, OF]
POS_DIR = config.DATA_DIR / "check3_positioning"
# Savant's page defaults used in check3_positioning.py, for the comparison below.
OHTANI, ANGELS = 660271, "LAA"


def shares(s: pd.Series) -> pd.DataFrame:
    n = s.value_counts(dropna=False)
    return pd.DataFrame({"n": n, "pct": (100 * n / n.sum()).round(3)})


def pa_alignment(reg: pd.DataFrame) -> pd.DataFrame:
    """One row per PA: first- and last-pitch labels, label changes, bunt attempt, context."""
    pa = pa_table(reg).set_index(PA_KEY)
    g = reg.groupby(PA_KEY, sort=False)
    first = g.head(1).set_index(PA_KEY)
    out = pd.DataFrame({
        "batter": first["batter"], "stand": first["stand"],
        "fielding_team": first["home_team"].where(first["inning_topbot"] == "Top", first["away_team"]),
        "bases_empty": first[["on_1b", "on_2b", "on_3b"]].isna().all(axis=1),
        "if_first": first[IF], "of_first": first[OF],
        "if_last": g.tail(1).set_index(PA_KEY)[IF], "of_last": g.tail(1).set_index(PA_KEY)[OF],
        "if_label_changes": g[IF].nunique(dropna=False) > 1,
    }).join(pa[["is_pa", "bunt_attempt"]])
    return out[out["is_pa"]]


def savant_comparison(pa26: pd.DataFrame) -> dict:
    """Does Savant's positioning data use the first or the last pitch's label?"""
    table = pd.DataFrame(json.loads((POS_DIR / "batter-positioning.json").read_text(encoding="utf-8"))["table"])
    table = table.assign(player_id=table["player_id"].astype(int), n=table["n"].astype(int),
                         n_shift=table["n_shift_infield"].astype(int))
    team = pd.DataFrame(json.loads((POS_DIR / "team-positioning.json").read_text(encoding="utf-8"))["table"])
    team_row = team[team["id"].astype(str) == "108"].iloc[0]
    pos = pd.DataFrame(json.loads((POS_DIR / "batter-positioning.json").read_text(encoding="utf-8"))["positionData"])

    result = {"batter_table_rows": int(len(table))}
    for which in ("first", "last"):
        lab, shade = pa26[f"if_{which}"].notna(), pa26[f"if_{which}"] == SHADE
        agg = pa26.assign(lab=lab, shade=shade).groupby(["batter", "stand"])[["lab", "shade"]].sum().reset_index()
        m = table.merge(agg, left_on=["player_id", "bat_side"], right_on=["batter", "stand"])
        angels = pa26[pa26["fielding_team"] == ANGELS]
        ohtani = pa26[(pa26["batter"] == OHTANI) & pa26["bases_empty"]]
        result[f"{which}_pitch_label"] = {
            "batter_table_n_matches": int((m["n"] == m["lab"]).sum()),
            "batter_table_shift_matches": int((m["n_shift"] == m["shade"]).sum()),
            "angels_labeled_pas": int(angels[f"if_{which}"].notna().sum()),
            "angels_shade_pas": int((angels[f"if_{which}"] == SHADE).sum()),
            "ohtani_bases_empty_not_shade_pas": int((ohtani[f"if_{which}"] != SHADE).sum()),
        }
    # The saved batter table was requested with firstBase=0 (bases empty). Does the table honor it?
    empty = pa26[pa26["bases_empty"]]
    agg = empty.assign(lab=empty["if_last"].notna()).groupby(["batter", "stand"])["lab"].sum().reset_index()
    m = table.merge(agg, left_on=["player_id", "bat_side"], right_on=["batter", "stand"])
    result["batter_table_n_matches_bases_empty_pas_only"] = int((m["n"] == m["lab"]).sum())
    result["savant_angels_table"] = {"n": int(team_row["n"]), "n_shifts": int(team_row["n_shifts"])}
    result["savant_ohtani_positiondata_pas"] = int(pos["pos_id"].value_counts().iloc[0])
    return result


def main() -> None:
    out_dir = config.PHASE0_RESULTS_DIR
    label_rows, bunt_rows, summary = [], [], {}
    pa26 = None

    for season in config.SEASONS:
        df = pd.read_parquet(config.DATA_DIR / config.RAW_STATCAST_FILE.format(season=season), columns=COLS)
        reg = df[df["game_type"].isin(config.REGULAR_SEASON_TYPES)].sort_values(PA_KEY + ["pitch_number"])
        pa = pa_alignment(reg)

        levels = [("pitch", reg[IF], reg[OF]), ("pa_first_pitch", pa["if_first"], pa["of_first"]),
                  ("pa_last_pitch", pa["if_last"], pa["of_last"])]
        for level, if_s, of_s in levels:
            for col, s in ((IF, if_s), (OF, of_s)):
                for label, r in shares(s).iterrows():
                    label_rows.append(dict(season=season, level=level, column=col, label=str(label),
                                           n=int(r["n"]), pct=float(r["pct"])))

        for subset, frame in (("all_pas", pa), ("bunt_attempt_pas", pa[pa["bunt_attempt"]])):
            for label, r in shares(frame["if_first"]).iterrows():
                bunt_rows.append(dict(season=season, subset=subset, if_alignment_first_pitch=str(label),
                                      n=int(r["n"]), pct=float(r["pct"])))

        summary[season] = {
            "pas": int(len(pa)),
            "pct_pas_if_label_changes_within_pa": round(100 * pa["if_label_changes"].mean(), 3),
            "pct_bunt_attempt_pas_if_label_changes_within_pa":
                round(100 * pa.loc[pa["bunt_attempt"], "if_label_changes"].mean(), 3),
            "infield_shift_label_pitches": int(reg[IF].str.contains("shift", case=False, na=False).sum()),
        }
        if season == config.SEASONS[-1]:
            pa26 = pa
        print(f"{season}: done", flush=True)

    labels = pd.DataFrame(label_rows)
    g23 = {}
    for level in ("pa_first_pitch", "pa_last_pitch"):
        s = labels[(labels.season == 2023) & (labels.level == level) & (labels.column == IF)].set_index("label")["pct"]
        g23[level] = {"shade_pct": float(s.get(SHADE, 0)), "strategic_pct": float(s.get(STRATEGIC, 0))}
    summary["glossary_2023"] = {**g23, "glossary_shade_pct": config.GLOSSARY_2023_SHADE_PCT,
                                "glossary_strategic_min_pct": config.GLOSSARY_2023_STRATEGIC_MIN_PCT}
    summary["savant_positioning_vs_statcast_2026"] = savant_comparison(pa26)

    labels.to_csv(out_dir / "check2_alignment_labels.csv", index=False)
    pd.DataFrame(bunt_rows).to_csv(out_dir / "check2_bunt_vs_all_if_alignment.csv", index=False)
    (out_dir / "check2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
