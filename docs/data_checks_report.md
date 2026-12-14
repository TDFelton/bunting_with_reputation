# Statcast data checks, 2023–2026

Results of `docs/data_checks_brief.md`. Data pulled from Baseball Savant on 2026-10-26.
Every number below was written to `results/phase0/` by a script in `checks/`; each section names its files.

**Labels.** **Verified**: seen in the data or in source code or page code. **Inferred**: a reasoned conclusion that hasn't been checked directly. **Unresolved**: couldn't be settled.

**Scope.** As PLAN Phase 0 directs, Check 5 (mid-plate location) was skipped. Check 3 (positioning export) was run in full because Thomas asked for it. Check 4 (ABS overturns) was run once the data was in hand.

---

## Step 0: Pull and validate

**Method.** `checks/step0_pull.py` pulled each season with `statcast(f"{y}-03-01", f"{y}-11-30")`, one season at a time.
- **Game types:** it kept R and the postseason types F, D, L and W, and saved `data/statcast_{y}.parquet` before starting the next season.
- **Cache:** it used a project-only pybaseball cache (`~/.pybaseball/cache_buntrl`). The default cache held day files saved months earlier by another project, and mixing in those older copies could have made a season inconsistent.
- **Validation:** `checks/step0_validate.py` computed the counts below.

**Pull** (`step0_pull_{y}.json`)

| Season | Rows returned | R | S (dropped) | F | D | L | W | Kept | Columns |
|---|---|---|---|---|---|---|---|---|---|
| 2023 | 774,038 | 720,684 | 41,476 | 2,291 | 4,126 | 3,964 | 1,497 | 732,562 | 119 |
| 2024 | 760,249 | 711,899 | 35,482 | 2,495 | 5,216 | 3,568 | 1,589 | 724,767 | 119 |
| 2025 | 770,795 | 712,528 | 44,022 | 3,171 | 5,534 | 3,111 | 2,429 | 726,773 | 119 |
| 2026 | 765,424 | 716,792 | 37,997 | 2,604 | 4,641 | 2,785 | 605 | 727,427 | 119 |

No `E` rows and no other game-type codes appeared. **Verified.**

**Validation, regular season** (`step0_validation.json`, `step0_events_by_season.csv`)

| Season | Dates | Games (vs 2,430) | PAs | B-Ref PAs | Gap | Pitches | Pitches/PA | Gap vs PAs × 3.9 |
|---|---|---|---|---|---|---|---|---|
| 2023 | Mar 30 – Oct 1 | 2,430 (0.00%) | 184,104 | 184,104 | 0.000% | 720,684 | 3.915 | +0.37% |
| 2024 | Mar 20 – Sep 30 | 2,429 (−0.04%) | 182,449 | 182,449 | 0.000% | 711,899 | 3.902 | +0.05% |
| 2025 | Mar 18 – Sep 28 | 2,430 (0.00%) | 182,926 | 182,926 | 0.000% | 712,528 | 3.895 | −0.12% |
| 2026 | Mar 25 – Sep 27 | 2,429 (−0.04%) | 183,849 | 183,849 | 0.000% | 716,792 | 3.899 | −0.03% |

- **How PAs were counted.** A PA is a final-pitch row with a non-missing `events`, minus `truncated_pa`. With that rule the PA totals **match Baseball-Reference exactly** in all four seasons. **Verified.**
- **Which endings were excluded.** All 22 `events` values are listed in `step0_events_by_season.csv`. The only baserunning-only ending is `truncated_pa` (272, 316, 319 and 329 per season). No `caught_stealing_*` or `pickoff_*` values occur in 2023–2026. Its rows have no `des` text. Nearly all start with 2 outs (267–327 per season), and the few with fewer outs are mostly in the bottom of the 9th or later. That fits an inning or game that ends on a play other than the batter's (**inferred**).
- **Keys with no `events` row.** 102–117 PA keys per season have pitches but no `events` on any of them. **All start with 2 outs** and end on a non-terminal pitch (ball, strike, foul). They're consistent with an inning ending on a baserunning out mid-PA (**inferred**) and aren't PAs.
- **Missing games.** 2024 and 2026 have one game fewer than 2,430. That they were canceled is **inferred**; I didn't check.
- **Integrity** (**verified**):
  - There are no duplicate pitch keys `(game_pk, at_bat_number, pitch_number)`.
  - `events` and `des` appear only on a PA's last pitch.
  - The only event rows without `des` are exactly the `truncated_pa` rows.
  - No literal `"null"` or `""` strings remain; pybaseball converts them to missing.
- **Postseason, last date present.** 2023-11-01, 2024-10-30, 2025-11-01 and **2026-10-24**. The 2026 file has 605 World Series pitches, so the 2026 postseason is partial: the Series hadn't finished by the pull date (**inferred** from the date and counts).

**Verdict:** **verified.** Every gap is well under 1%.

---

## Check 1: Bunt types, counts and exact spellings

**Method.** `checks/check1_bunts.py`; files `check1a…`, `check1b…`, `check1c…`, `check1d…` and `check1_summary.json`. PAs are defined as in Step 0.

### 1a. Pitch `description` values containing "bunt"

| Season | Group | `foul_bunt` | `missed_bunt` | `bunt_foul_tip` |
|---|---|---|---|---|
| 2023 | Regular | 1,002 | 185 | 16 |
| 2023 | Post | 21 | 0 | 0 |
| 2024 | Regular | 1,233 | 202 | 16 |
| 2024 | Post | 31 | 1 | 1 |
| 2025 | Regular | 1,247 | 208 | 33 |
| 2025 | Post | 25 | 7 | 1 |
| 2026 | Regular | 1,551 | 256 | 28 |
| 2026 | Post | 20 | 7 | 1 |

- **Verified:** these are the only three values. The spelling for MLB pitch code "O" ("Strike – Bunt Foul Tip") is `bunt_foul_tip`. That this value *is* code O is **inferred** from the name.
- **Verified:** fair bunts are always `hit_into_play`. The older `hit_into_play_no_out` and `hit_into_play_score` don't occur.

### 1b. PAs whose final `des` mentions a bunt: `events` values

Matching uses the whole words "bunt" and "bunts". **Verified:** those are the only words containing "bunt" that ever appear in `des`, and none is capitalized, so no player names match.

Totals over all seasons and both groups:

| `events` | PAs |
|---|---|
| `sac_bunt` | 2,190 |
| `single` | 1,569 |
| `field_out` | 1,170 |
| `force_out` | 207 |
| `strikeout` | 76 |
| `double_play` | 24 |
| `grounded_into_double_play` | 10 |
| `double` | 2 |

Example wording (2026; three per value in `check1b_bunt_des_events.csv`):
- "Nasim Nuñez out on a sacrifice bunt, catcher J.T. Realmuto to second baseman Luis Arraez."
- "Dylan Crews singles on a soft bunt ground ball to pitcher Samy Natera Jr."
- "Jacob Young bunt pops out to third baseman Willi Castro in foul territory."
- "Justin Crawford ground bunts into a force out…"
- "Nick Morabito strikes out on a foul bunt."
- "Dustin Harris bunt pops into a double play…"
- "Jorge Barrosa doubles (9) on a bunt ground ball to third baseman Alex Bregman."

`bb_type` on fair bunts is an ordinary value: `ground_ball`, `popup`, or occasionally `line_drive`. **Verified.**

### 1c. PAs with a bunt attempt, each in exactly one group

The brief's groups overlap. Bunt strikeouts also have "bunt" in their final `des` ("strikes out on a foul bunt"): 19, 13, 21 and 22 per regular season. So the groups were assigned in this order:
1. **Bunt strikeout:** the final pitch is a bunt-type strike and `events` is a strikeout.
2. **Bunt in play:** the final pitch is in play and the final `des` mentions a bunt.
3. **Other ending:** a bunt-type strike earlier in the PA, which then ended some other way.

No PA with "bunt" in its final `des` was left without a group.

| Season | Group | PAs | Bunt strikeout | Bunt in play | Other ending | Any attempt |
|---|---|---|---|---|---|---|
| 2023 | Regular | 184,104 | 19 (0.010%) | 1,081 (0.587%) | 1,001 (0.544%) | 2,101 (1.141%) |
| 2024 | Regular | 182,449 | 13 (0.007%) | 1,156 (0.634%) | 1,229 (0.674%) | 2,398 (1.314%) |
| 2025 | Regular | 182,926 | 21 (0.011%) | 1,230 (0.672%) | 1,245 (0.681%) | 2,496 (1.364%) |
| 2026 | Regular | 183,849 | 22 (0.012%) | 1,589 (0.864%) | 1,498 (0.815%) | 3,109 (1.691%) |
| 2023 | Post | 3,086 | 0 | 25 | 15 | 40 (1.296%) |
| 2024 | Post | 3,266 | 1 | 19 | 24 | 44 (1.347%) |
| 2025 | Post | 3,636 | 0 | 35 | 26 | 61 (1.678%) |
| 2026 | Post (to Oct 24) | 2,694 | 0 | 37 | 22 | 59 (2.190%) |

- **About half of all bunt-attempt PAs are "other ending":** a foul or missed bunt, then the batter swings away.
- **Bunt attempts in non-PA keys:** 1, 4, 2 and 1 per regular season (truncated or no-event keys). These aren't PAs, so they aren't counted above.
- **Strikeout events:** I counted both `strikeout` and `strikeout_double_play` as strikeouts. No bunt strikeout was a `strikeout_double_play`, so the brief's "`events` = strikeout" gives the same counts.

### 1d. Bunt-attempt PAs per batter

| Season | Group | ≥1 | ≥5 | ≥10 | ≥20 |
|---|---|---|---|---|---|
| 2023 | Regular | 341 | 154 | 65 | 21 |
| 2024 | Regular | 366 | 165 | 82 | 20 |
| 2025 | Regular | 400 | 160 | 84 | 26 |
| 2026 | Regular | 419 | 204 | 102 | 36 |
| 2023 | Post | 24 | 1 | 0 | 0 |
| 2024 | Post | 28 | 1 | 0 | 0 |
| 2025 | Post | 34 | 2 | 0 | 0 |
| 2026 | Post | 36 | 1 | 0 | 0 |

Top 15, 2026 regular season. All four seasons and the postseason are in `check1d_top_bunters.csv`. "Attempt PAs" means bunt-attempt PAs. The team shown is the batter's most common batting team.

| Rank | Batter | MLBAM id | Team | Attempt PAs | PAs |
|---|---|---|---|---|---|
| 1 | Chandler Simpson | 802415 | TB | 59 | 612 |
| 2 | David Hamilton | 666152 | MIL | 58 | 387 |
| 3 | Leody Taveras | 665750 | BAL | 51 | 482 |
| 4 | Jake McCarthy | 664983 | COL | 49 | 596 |
| 5 | Taylor Walls | 670764 | TB | 47 | 433 |
| 6 | Nasim Nuñez | 683083 | WSH | 39 | 493 |
| 7 | Tristan Peters | 671976 | CWS | 39 | 491 |
| 8 | Andrés Giménez | 665926 | TOR | 39 | 508 |
| 9 | Evan Carter | 694497 | TEX | 37 | 455 |
| 10 | Cedric Mullins | 656775 | TB | 37 | 502 |
| 11 | José Caballero | 676609 | NYY | 36 | 456 |
| 12 | Jake Mangum | 663968 | PIT | 36 | 479 |
| 13 | Geraldo Perdomo | 672695 | AZ | 35 | 680 |
| 14 | Samad Taylor | 669392 | SD | 35 | 175 |
| 15 | Xavier Edwards | 669364 | MIA | 33 | 595 |

Seasonal leaders: 2023, TJ Friedl (52); 2024, Jacob Young (68); 2025, Victor Scott (63).

Names come from `playerid_reverse_lookup`, which returns lowercase names; the script title-cases them. That gives "Mccarthy" and "Tj" in the CSV. I've corrected those two spellings by hand in the table and sentence above.

### 1e. Cross-checks

| Check | Statcast | Reference | Verdict |
|---|---|---|---|
| `sac_bunt` vs. B-Ref sacrifice hits, 2023 / 24 / 25 / 26 | 429 / 452 / 560 / 682 | 429 / 452 / 560 / 682 | **Exact match** |
| `sac_bunt_double_play` | 0 in every season and group | Brief: existence unverified | **Verified:** doesn't occur in 2023–2026 |
| Bunts in play + bunt strikeouts, share of 2025 PAs | 0.684% | FanGraphs: 0.7% | Agrees (FanGraphs rounds) |
| Same, 2026 count through about June 7 | 620 (Jun 6), 629 (Jun 7), 638 (Jun 8) | FanGraphs: 640 | Within 1.7%. FanGraphs uses Sports Info Solutions data |
| David Hamilton, 2026 bunt hits through May 4 | 6 (MLBAM 666152, all with MIL) | MLB.com: 6 | **Exact match.** 15 for the full season |

### 1f. Fair bunts that `des` may not label (added)

**Method.** `checks/check1f_bunt_gap.py`; `check1f_bunt_gap.json`.

- **No error `des` mentions a bunt** (**verified**): none of the 1,722–1,803 regular-season `field_error`, `fielders_choice` and `fielders_choice_out` PAs per season contains "bunt". Their templates ("reaches on a fielding error by pitcher X") don't name the batted-ball type at all. So a bunt that ends in an error or fielder's choice can't be recognized from `des`. That's why Check 1b shows none.
- **Upper bound on missed bunts.** Some batted balls without "bunt" in `des` still look like bunts: exit velocity and distance at or below the 95th percentile of known bunts (about 48–49 mph and 53–57 ft). Among those, **43, 57, 72 and 87 per season** ended in an error or fielder's choice, against 1,081–1,589 known fair bunts. Swinging dribblers also land in this group, so these are upper bounds, not counts.
- **One play checked in MLB StatsAPI's live feed:**
  - **Verified:** the feed tags batted balls with a `trajectory` that includes `bunt_grounder`. Chandler Simpson's des-labeled bunt in game 822926 has it.
  - His soft (41.1 mph) error play in the same game is tagged `ground_ball`. So for this play both sources agree it wasn't labeled a bunt.
- **Verdict:** **unresolved** how many fair bunts end in errors or fielder's choices. A full StatsAPI cross-check would take one request per game, about 2,430 per season.

---

## Check 2: Alignment labels

**Method.** `checks/check2_alignment.py`; `check2_alignment_labels.csv`, `check2_bunt_vs_all_if_alignment.csv`, `check2_summary.json`. Regular season only.

### Values

- **Infield (`if_fielding_alignment`):** `Standard`, `Infield shade`, `Strategic`, or missing.
- **Outfield (`of_fielding_alignment`):** `Standard`, `Strategic`, missing, and one `4th outfielder` pitch in 2023.

**Verified:** the post-2023 shading label is spelled `Infield shade`, and "Infield shift" never appears in 2023–2026: 0 pitches.

Infield labels as a share of all pitches, and of PAs using either the first or the last pitch of each PA:

| Season | Pitches: Standard / Shade / Strategic / missing | PA, first pitch: Standard / Shade / Strategic | PA, last pitch: Standard / Shade / Strategic |
|---|---|---|---|
| 2023 | 71.10 / 21.01 / 7.18 / 0.72% | 74.51 / 18.64 / 6.00% | 69.42 / **21.81** / **8.12**% |
| 2024 | 66.89 / 23.60 / 8.69 / 0.82% | 71.83 / 20.59 / 6.73% | 64.66 / 24.59 / 9.96% |
| 2025 | 64.99 / 25.52 / 9.03 / 0.46% | 69.59 / 22.46 / 7.47% | 62.98 / 26.48 / 10.10% |
| 2026 | 63.74 / 25.99 / 9.73 / 0.54% | 69.23 / 21.98 / 8.24% | 60.81 / 27.64 / 11.01% |

Outfield `Strategic` is 4.0 / 3.5 / 3.6 / 2.5% of pitches in 2023–2026; the rest is `Standard` apart from the missing rows.

### Sanity checks against MLB's glossary (2023: shaded about 22%, strategic over 8%)

- **Using the first pitch, they fail:** 18.64% shaded and 6.00% strategic.
- **Using the last pitch, they pass:** **21.81% and 8.12%**.
- **Verified:** the glossary's per-PA shares correspond to the **last** pitch of the PA.

### The label changes within a PA

The infield label changes during **17.0, 18.2, 17.9 and 20.8%** of PAs (2023–2026). For bunt-attempt PAs it's **22.2, 23.4, 23.0 and 24.3%**. **Verified.**

### Savant's positioning tables use the last pitch too (added)

Check 3's 2026 Savant tables were compared with Statcast labels:

| Comparison | First-pitch label | Last-pitch label |
|---|---|---|
| Batter table: PA count matches (of 689 batter × side rows) | 454 | 643 |
| Batter table: shaded count matches | 81 | **676** |
| Angels team table (n = 6,160, shaded = 1,498) | 6,163 / 1,132 | **6,160 / 1,498, exact** |
| Ohtani, bases empty, not shaded (Savant: 82 PAs of `positionData`) | 99 | **82, exact** |

**Verified:** Savant defines a PA's alignment by its last pitch. The batter table ignores the runners filter; the `positionData` rows respect it.

### Context: first-pitch infield alignment, bunt-attempt PAs vs. all PAs

| Season | All PAs: Standard / Shade / Strategic | Bunt-attempt PAs: Standard / Shade / Strategic |
|---|---|---|
| 2023 | 74.5 / 18.6 / 6.0% | 65.4 / 14.1 / 19.7% |
| 2024 | 71.8 / 20.6 / 6.7% | 65.0 / 14.3 / 20.0% |
| 2025 | 69.6 / 22.5 / 7.5% | 60.1 / 15.3 / 24.4% |
| 2026 | 69.2 / 22.0 / 8.2% | 58.9 / 13.8 / 27.1% |

`Strategic` is about 3 times as common on bunt-attempt PAs, and `Infield shade` is less common. This is context only, not an effect: bunt situations, such as runners on and late innings, differ from average PAs.

**Verdict:** **verified.** One finding needs a decision; see "Surprises".

---

## Check 3: What the positioning CSV exports contain

**Method.** `checks/check3_positioning.py`; `check3_positioning.json`.
- **Pages and scripts.** Each page's HTML and its page-specific JS module were saved to `data/check3_positioning/pages/`. Every page loads its data from **`/visuals/position_data`**. The "Download CSV" button adds `&csv=true` to the same request (**verified** in the JS).
- **Requests.** Each page's JSON and CSV were requested once with the page's default filters. The two exceptions were `shift=0`, and `batSide=R` on the team page (whose default is "Both"). The team page has two `shift` options, both marked `selected`, so a browser would show "Shaded: Yes".
- **Raw files.** All responses are saved in `data/check3_positioning/`.

| Page | Data request | Filters on the page | CSV columns (verbatim) | One CSV row is | JSON `positionData` row is |
|---|---|---|---|---|---|
| fielder-positioning | `type=player`: teamId, firstBase, shift, batSide, season, position, attempts | Season 2016–26; position; team; bat side; runners (none / 1B only / other); shaded yes/no; min PA (10–500) | `name_fielder, fielder_id, fld_name_display_club, season, position, pa, avg_norm_start_distance, avg_norm_start_angle` | Fielder × position × season average (1,136 rows) | The same averages, plus `avg_norm_start_pos_x/y` and depth bands |
| fielder-positioning-all | `type=player`: teamId, season, position, attempts | Season; position; team; min PA | Same 8 columns | Fielder × position × season average, all situations (1,324 rows) | Same as above |
| batter-positioning | `type=player_at_bat`: player_id, teamId, opponent, firstBase, shift, season, attempts, batSide | Season; team; opponent; runners; shaded yes/no; min PA. Player chosen by clicking a name (hidden input) | `year, name, entity_id, team_id, bat_side, total_pa, pa_shades, pa_shade_percent, woba_shade, pa_non_shades, pa_non_shade_percent, woba_non_shade` | Batter × bat side × season: PAs and shaded share (689 rows) | **One fielder's starting spot in one PA vs. the chosen batter**: `start_pos_x, start_pos_y, pos_id, is_shift_infield, group_runners_on_cd, bat_side, venue_id, year, name` |
| team-positioning | `type=fld_team_id`: teamId, venue, firstBase, shift, batSide, season | Season; team; bat side; runners; venue home/away; shaded yes/no | `year, name, entity_id, pa, shades, shift_percent, pa rhh, shades_rhh, shift_percent_rhh, woba_rhh, pa_lhh, shades_lhh, shift_percent_lhh, woba_lhh` | Team × season shaded shares (30 rows) | One fielder's starting spot in one PA vs. the chosen team's fielders |

None of the pages has a **count, date, game or pitch filter**. **Verified.**

### What one `positionData` row is

- **One fielder's start position in one PA**, for all 7 fielders: 82 rows for each position. **Verified for one batter:** Ohtani, 2026, bases empty, not shaded has 82 rows per position and exactly 82 matching PAs in Statcast (last-pitch label).
- **Rounded to 10:** every `start_pos_x` and `start_pos_y` is a multiple of 10. **Verified.**
- **Units are feet (inferred).** Median distances from home are 1B 117–128, 3B 122–134 and CF about 321. Savant's fielder tables give 3B `avg_norm_start_distance` around 119–121 and 1B 111–114.
- **Resolution is coarse.** Ohtani's 3B takes only 3 distinct depth values; the Angels' 3B takes 6.
- **No identifiers.** A row has no `game_pk`, date, at-bat number or pitch number.

### The key question: 3B and 1B depth in feet, by batter faced or per pitch?

- **By batter faced: yes, but only as a season-level set.** The batter page returns each PA's fielder starting spots for one batter and season, split by runners group (3 groups) and shaded flag, on a 10-ft grid. The rows can't be linked to individual PAs, dates or counts. So they can't be lined up with a batter's running belief *b*, which changes within a season.
- **Per pitch: no.**
- **Collecting all batters** would take about 689 batters × 3 runner groups × 2 shaded values ≈ 4,100 requests per season. Not done; I'll ask first.

### Per-game feed

One finished 2026 game (game_pk 823452, from MLB StatsAPI's schedule for 2026-06-15) was fetched from Savant's game feed, `/gf?game_pk=`.
- **No fielder positions** (**verified**). Its 120 per-pitch keys contain no fielder position, depth or alignment fields: the "position-like" keys are only `team_fielding`, `sz_depth` and `plateTimeSZDepth`.
- **It does carry ABS fields:** `abs_challenge.is_overturned`, `challenging_player_type` and others.

**Verdict:** depth by batter faced is **verified as available at the season level only**, and depth per pitch is **verified unavailable** from these pages and the game feed. Whether some other undocumented Savant endpoint has per-PA ids is **unresolved**; I didn't guess at URLs.

---

## Check 4 (2026): Does `description` show the call after an ABS overturn?

**Method.** `checks/check4_abs.py`; `check4_abs.json`.

1. **ABS columns.** No column name contains "abs", "chal" or "overturn". **Verified.**
2. **Example A** (game 824614, 2026-04-16, TB at CWS, top 9th, 1 out, bases loaded, 3-2). Lucas Sims to Jake Fraley (MLBAM 641584):

   | `description` | `events` | `des` | `plate_x` | `plate_z` | `sz_top` | `sz_bot` |
   |---|---|---|---|---|---|---|
   | `called_strike` | `strikeout` | "Edgar Quero challenged (pitch result), call on the field was overturned: Jake Fraley called out on strikes." | 0.0016 | 1.4892 | 3.1700 | 1.5998 |

   Savant's game feed for this pitch: `pitch_call` = `called_strike`, `is_abs_challenge` = true, `abs_challenge.is_overturned` = true, challenger = catcher, `edge_distance` = 0.010 ft.
3. **Example B** (game 823324, 2026-03-27, DET at SD, bottom 7th, 1 out, 1-2). Enmanuel De Jesus to Fernando Tatis Jr.:
   - `description` = `called_strike`, `events` = `strikeout`.
   - `des`: "Dillon Dingler challenged (pitch result), call on the field was overturned: Fernando Tatis Jr. called out on strikes."
   - It was found in the regular-season file, so the spring-training search in the cache wasn't needed (0 matching PAs there).
4. **Verdict, from both examples:** `called_strike` + `strikeout`. **The CSV stores the final (post-overturn) call.** **Verified.**

Two side notes:
- **Overturns before the last pitch.** The CSV shows an overturn only through the final `des` text, so overturns on earlier pitches can't be seen in the CSV (**inferred**: `des` exists only on the last pitch). Savant's game feed has a per-pitch `abs_challenge` field if we need one.
- **Example A's location.** The pitch's center sits 1.3 in below `sz_bot`, yet it was ruled a strike with `edge_distance` 0.01 ft. That fits a rule where any part of the ball touching the zone counts (**inferred**). I didn't check this further because Check 5 was skipped.

---

## Check 5: Skipped

PLAN Phase 0 says to skip it: zone work uses 2026 only, so no cross-season matching is needed.

---

## Surprises and contradictions with the brief's "Already verified" list

1. **"Exclude caught stealing, pickoffs" (Step 0).** In 2023–2026 those endings don't appear as `events` values at all. They appear as `truncated_pa`, or as PA keys with no `events` row. Excluding `truncated_pa` reproduces B-Ref exactly.
2. **Item 4, "a fair bunt can only be identified from `des` containing 'bunt'."** True, but `des` never names the batted-ball type for errors or fielder's choices. Bunts that end that way are invisible, at most 43–87 per season (Check 1f).
3. **Check 1c's groups overlap.** Bunt-strikeout `des` also contains "bunt". I resolved it by assigning groups in order.
4. **Item 5, the alignment label.** The post-2023 label is `Infield shade`. The glossary's 2023 shares (22% shade, 8% strategic) match the **last** pitch of each PA, not the first. The label changes within 17–21% of PAs.
5. **The positioning data has per-PA rows**, but with no identifiers, rounded to 10 ft (Check 3).

Everything else on the "Already verified" list held: game types, the date window, `player_name` = pitcher, the bunt spellings, `des`/`events` on the final pitch only, `"null"` handling, and the PA key. **Verified.**

---

## Assumptions made in these checks

1. The saved season files hold only R, F, D, L and W rows, as the brief directs. Spring-training rows exist only in the pybaseball cache, `~/.pybaseball/cache_buntrl`, whose day files are kept for 7 days by default.
2. The data reflects Savant as of 2026-10-26. The 2026 postseason is partial, ending 2026-10-24.
3. **PA** means a `(game_pk, at_bat_number)` whose final pitch has `events` other than `truncated_pa`.
4. **Bunt-type strikes** are `foul_bunt`, `missed_bunt` and `bunt_foul_tip`. A **fair bunt** is an in-play final pitch whose final `des` contains the whole word "bunt" or "bunts". The bunt groups are assigned in the order of Check 1c, and a strikeout includes `strikeout_double_play`, which never occurs on a bunt.
5. **Batting team** is the away team in the top half of an inning and the home team in the bottom half.
6. **Names** come from the Chadwick register via pybaseball, which lowercases them; the script title-cases them.
7. The FanGraphs 2026 comparison counts dates up to and including June 7; June 6 and June 8 are shown too. Hamilton's bunt hits are fair bunts with a hit event, dated up to and including May 4.
8. Check 3's requests used each page's defaults, except `shift=0` and team-page `batSide=R`. `start_pos` units are feet (inferred).
9. Check 4's examples were matched on date window, inning, outs, bases, count, pitcher name, and the batter's name in the final `des`.
10. "Bunt-like" in Check 1f means exit velocity and distance at or below the 95th percentile of known bunts in that season.
