# Phase 0 report: setup, data pull, data checks

Date: 2026-10-26. Status: **approved 2026-10-28.** Thomas's answers to Q1–Q6 and the design changes that followed are at the end of this report and in `docs/decisions.md`.

Full detail is in `reports/data_checks_report.md`. Every number here comes from a file in `results/phase0/`, written by a script in `checks/`.

---

## What this does and why

Before building any model, we need to trust the data and know exactly what each field means. Phase 0 downloads four seasons of pitch-by-pitch data and checks them against outside sources. It also pins down the exact spellings and definitions the later phases will depend on.

**Terms used below:**
- **Statcast:** MLB's tracking system. **Baseball Savant** is the MLB website that publishes its data, and **pybaseball** is the Python library we use to download it. Each row of a Statcast file is one pitch.
- **PA (plate appearance):** one batter's complete turn at the plate. In Statcast a PA is the set of pitches sharing a `(game_pk, at_bat_number)`. `game_pk` is the game id.
- **MLBAM id:** MLB's numeric player id. The `batter` column holds the hitter's id.
- **Game types:** R = regular season; F, D, L, W = the four postseason rounds (wild card, division series, LCS, World Series); S = spring training; E = exhibition.
- **Base-out state:** which bases are occupied plus the number of outs. There are 8 × 3 = 24 of them. In tables, "1_3 1" means runners on first and third with 1 out, and "___ 0" means bases empty with 0 outs.
- **Run expectancy (RE24):** the average number of runs a team scores from a given base-out state until the end of the half-inning. A PA's **RE24 run value** is RE(state after) − RE(state before) + runs scored during the PA. It's the standard way to measure how much a PA helped the batting team.
- **`delta_run_exp`:** a Statcast column documented only as "the change in Run Expectancy before the Pitch and after the Pitch". The approved reward adds it up over a PA's pitches.
- **Infield alignment labels:** Statcast's category for where the infielders stand on each pitch. `Standard` is normal. `Infield shade` means infielders shifted a bit toward one side. `Strategic` covers anything else unusual, such as corners playing in.
- **B-Ref / FanGraphs:** Baseball-Reference and FanGraphs, independent statistics sites used here as cross-checks.
- **ABS:** the automated ball-strike challenge system used in 2026.
- **Labels:** **verified** = seen in data or code, **inferred** = reasoned but not checked directly, **unresolved** = couldn't be settled.

---

## What was built

| Item | Path |
|---|---|
| Project layout from CLAUDE.md | `docs/ checks/ data/ src/buntrl/ scripts/ tests/ results/ reports/` |
| Pinned requirements (conda env `baseball`, Python 3.11.15) | `requirements.txt` |
| Parameter file (stub plus Phase 0 constants) | `src/buntrl/config.py` |
| Decision log and AI-use log | `docs/decisions.md`, `docs/ai_use_log.md` |
| Raw Statcast pulls, regular season plus postseason | `data/statcast_{2023..2026}.parquet` (92–102 MB each) |
| Raw positioning and game-feed responses | `data/check3_positioning/`, `data/check1_statsapi/` |
| Check scripts | `checks/step0_*.py`, `check1_bunts.py`, `check1f_bunt_gap.py`, `check2_alignment.py`, `check3_positioning.py`, `check4_abs.py`, `extra1_delta_run_exp.py`, `extra2_feature_sources.py`, `extra3_lineup_slots.py` |
| Tests | `tests/test_config.py`, `tests/test_check_definitions.py` |

**pytest:** 9 passed (`python -m pytest -q`, 2026-10-26).

---

## Results: data checks (from the brief)

| Check | Result | Verdict |
|---|---|---|
| Step 0: PAs vs. B-Ref | **Exact match all four seasons** (184,104 / 182,449 / 182,926 / 183,849) after excluding `truncated_pa` | Verified |
| Step 0: games | 2,430 / 2,429 / 2,430 / 2,429 | Verified (gap 0.04%) |
| Step 0: pitches per PA | 3.90–3.92 | Verified |
| Step 0: 2026 postseason last date | 2026-10-24 (World Series in progress at pull time) | Verified |
| 1a: bunt spellings | `foul_bunt`, `missed_bunt`, `bunt_foul_tip` (the pitch-code-"O" spelling) | Verified |
| 1b: fair-bunt wording | Only "bunt" and "bunts" occur; no player names match | Verified |
| 1c: bunt-attempt PAs, regular season | 1.14% / 1.31% / 1.36% / **1.69%** of PAs; about half end in a swing-away after a foul or missed bunt | Verified |
| 1e: sacrifices vs. B-Ref | **Exact** (429 / 452 / 560 / 682) | Verified |
| 1e: FanGraphs | 0.684% vs. 0.7% (2025); 629 vs. 640 (2026 to about June 7) | Agrees |
| 1e: David Hamilton bunt hits to May 4, 2026 | **6 = MLB.com** | Verified |
| 2: alignment labels | `Standard` / `Infield shade` / `Strategic`; "Infield shift" never appears from 2023 on | Verified |
| 2: glossary 2023 (22% shade, over 8% strategic) | Passes on the **last** pitch (21.8%, 8.1%) but not the first (18.6%, 6.0%) | Verified, see Q2 |
| 3: depth in feet | Available by batter faced at **season level only**: per-PA rows on a 10-ft grid with no game, date or PA ids. Not available per pitch. Savant's game feed has no fielder positions | Verified, see Q3 |
| 4: ABS overturns | The CSV stores the **final** call (`called_strike` + `strikeout`) in both examples | Verified |
| 5: mid-plate | Skipped (PLAN) | — |

## Results: extra checks (PLAN Phase 0, step 3)

### `delta_run_exp` sign and coverage (`extra1_*`)

- **Sign: batting team's view** (**verified**). In 2026 a home run averages +1.535 per PA and a strikeout −0.268. `delta_pitcher_run_exp` is exactly `−delta_run_exp`. **No flip is needed.**
- **Coverage:** 98.95–99.68% of pitches have a value, in every season and game group (**verified**).

### PA run value: summed `delta_run_exp` vs. RE24 (`extra1_by_event_state.csv`, `extra1_by_event.csv`, `extra1_pa_run_value_sample.csv`)

I built a 2026 RE24 table from our own data (innings 1–8; `extra1_re24_2026.csv`), for example ___ 0 = 0.503 and 123 0 = 2.519. Then I compared every PA's RE24 run value with its summed `delta_run_exp`.

**They do not match** (**verified**). The correlation is 0.852–0.854 and the mean absolute gap 0.157–0.159 runs, about the same in every season. The pattern doesn't look like a base-out run-expectancy change:

| 2026 event, state | Summed `delta_run_exp` | RE24 run value |
|---|---|---|
| Walk, bases loaded, 0 out (forces in exactly 1 run, nothing else changes) | 0.380 | 1.000 |
| Home run, bases empty, 0 / 1 / 2 out (exactly 1 run) | 1.114 / 1.583 / **2.595** | 1.000 / 1.000 / 1.000 |
| Grand slam, 0 out | 0.820 | 1.984 |
| Strikeout, bases empty, 0 / 1 / 2 out | −0.258 / −0.259 / −0.261 | −0.233 / −0.163 / −0.104 |
| GIDP, runner on 1st, 0 out | −0.342 | −0.789 |

Averaged over all states, the two measures agree closely. In 2026 a strikeout is −0.267 vs. −0.271 and a home run 1.540 vs. 1.390. So the difference is **how value is spread across base-out states**, not the overall scale.

**For this project the sharpest difference is the sacrifice bunt,** a play whose whole point is its base-out trade. It averages about 0 under `delta_run_exp` (−0.013 to +0.006 per sac bunt, 2023–2026). Under RE24 it costs **0.068 to 0.090 runs** per sac bunt (`extra1_by_event.csv`, innings 1–8).

Savant's Run Value page says Statcast computes a "context-neutral" and a "leveraged" run value. It doesn't say which one `delta_run_exp` is or how either is built. **Unresolved:** what model produces this column. See **Q1**.

### Feature sources for 2026 (`extra2_feature_sources.json`)

All three return 2026 rows (**verified**). Columns, verbatim:
- **`statcast_sprint_speed(2026)`:** `last_name, first_name, player_id, team_id, team, position, age, competitive_runs, bolts, hp_to_1b, sprint_speed`. It returns 567 rows at the default minimum (10 runs) and 612 at minimum 1. It covers every batter with at least 100 PAs. The first attempt failed with a connection reset; the retry worked.
- **`statcast_batter_expected_stats(2026, minPA=1)`:** `last_name, first_name, player_id, year, pa, bip, ba, est_ba, est_ba_minus_ba_diff, slg, est_slg, est_slg_minus_slg_diff, woba, est_woba, est_woba_minus_woba_diff`. It returns 662 rows; the default (qualified hitters only) returns 246. **xwOBA = `est_woba`.**
- **`statcast_batter_exitvelo_barrels(2026, minBBE=1)`:** `last_name, first_name, player_id, attempts, avg_hit_angle, anglesweetspotpercent, max_hit_speed, avg_hit_speed, ev50, fbld, gb, max_distance, avg_distance, avg_hr_distance, ev95plus, ev95percent, barrels, brl_percent, brl_pa`. It returns 658 rows; the default returns 246. **Barrel rate = `brl_percent` (per batted ball) or `brl_pa` (per PA).**

There were 662 batters with at least one 2026 regular-season PA, 465 with at least 100, and 267 with at least 300. These counts are for ASK A1.

### Lineup slots (`extra3_lineup_slots.json`)

- **No batting-order column** (**verified**). None of the 119 columns has "order", "lineup" or "slot" in its name.
- **The first 9 PAs of every team-game are 9 distinct batters in 100%** of 19,436 team-games. If truncated PA keys are counted too, it drops to 98.2–98.6%, because the interrupted batter leads off the next inning. So slots should be assigned from the Step 0 PA definition.
- **Batting-order cycle:** the batter matches the batter nine PAs earlier 95.8–96.4% of the time. The gap is mostly substitutions (**inferred**).

---

## Contradictions with the brief's "already verified" list

1. **Baserunning-only endings.** Caught stealing and pickoffs don't appear as `events` values in 2023–2026. These endings appear as `truncated_pa`, or as PA keys with no `events` row (all with 2 outs).
2. **"A fair bunt can only be identified from `des`".** True, but `des` never names the batted-ball type on errors or fielder's choices. Fair bunts that end that way can't be seen. The upper bound is 43–87 per season, against 1,081–1,589 known fair bunts (Check 1f). See **Q4**.
3. **Check 1c's groups overlap.** Bunt-strikeout `des` also contains "bunt". I fixed it by assigning groups in a set order.
4. **Alignment.** The label is `Infield shade`. The glossary's per-PA shares use the **last** pitch, and the label changes within 17–21% of PAs.

Everything else on the list held (**verified**).

---

## Open questions for Thomas

**Q1. Should the PA run value be summed `delta_run_exp` (approved) or RE24? (Affects Phase 1.1, 1.5, 1.7, 3.1 and Assumption 21.)**

The approved design defines the reward as summed `delta_run_exp`. The check above shows that sum doesn't behave like a base-out run-expectancy change, even though its season averages agree with RE24. The bunt comparison, about 0 vs. about −0.08 runs per sacrifice, is exactly what this project measures. I haven't changed anything.

| Option | What it means | For | Against |
|---|---|---|---|
| **A. Keep summed `delta_run_exp`** | As approved | No change; it's Savant's published number | Undocumented construction. A solo homer is worth 1.1–2.6 runs depending on outs. Hard to defend per base-out state |
| **B. RE24 run value from our data** (recommended) | Reward = RE(after) − RE(before) + runs, with a 2026 table we compute | Exactly defined. It moves with base-out state the way the MDP assumes, adds up correctly over an inning, and is the textbook measure (Tango, Lichtman & Dolphin, *The Book*, 2007) | Changes an approved decision. Phase 1.6 (heart pitch, compared within a count) would need a base-out-count table to stay consistent |
| **C. Compute both in Phase 1, decide after** | Fit the swing-away and bunt models on both | Shows how much the choice matters | More work; delays the decision |

**I recommend B.** The MDP's whole structure is "base-out decides the action now", and a bunt's value is mostly a trade of an out for a base. Both are base-out effects that RE24 measures directly. I'd keep `delta_run_exp` as a reported comparison.

**Q2. Should alignment come from the first pitch (approved) or the last?** Approved: the first pitch (PLAN 1.1 and Test 1). MLB's glossary and Savant's tables use the last pitch; Check 2 verified this. I recommend **keeping the first pitch**. It measures positioning before the defense sees any bunt in this PA, which is what reputation should drive. The last pitch picks up within-PA reactions: bunt-attempt PAs change label 22–24% of the time. When the report cites MLB figures, it should note they use a different pitch. An option is to run Test 1 on the last pitch as a sensitivity check.

**Q3. Use Savant's depth-in-feet data?** You asked for the full Check 3 in case depth could make the model more accurate. What exists:
- per-PA fielder starting spots for one batter-season at a time, on a 10-ft grid
- no game, date or PA ids, so they can't be matched to a batter's belief *b*, which changes PA by PA

Options:
- **(a) Don't collect it; keep the labels for Test 1.** Recommended.
- **(b) Collect the 2026 season-level depth by batter**, about 4,100 requests, as a between-batter cross-check of Test 1: do corners play shallower against frequent bunters?
- **(c) Collect all four seasons**, about 16,000 requests.

I'd only do (b) if Phase 8 has slack. Either way, I'd ask before sending that many requests to Savant.

**Q4. What about fair bunts that end in errors or fielder's choices?**
- **(a) Accept the gap and document it** (recommended). It's at most about 5% of fair bunts. It would make bunts look slightly worse, because errors favor the batter, so it belongs in the selection-bias discussion.
- **(b) Cross-check every error or fielder's-choice play against MLB StatsAPI's `bunt_grounder` tag.** That's one request per game, about 9,700 for four seasons. In the one play checked, StatsAPI also said `ground_ball`.

**Q5. Re-pull the 2026 postseason after the World Series?** No phase uses postseason data as planned. I recommend no action now. If it's needed later, I'd pull those dates into a separate file, since raw files are never overwritten.

**Q6. Do you approve Oct 26 refinement #8 (check the sign of `delta_run_exp`)?** It's done: batting team's view, no flip needed.

## Notes for Phase 1 (no decision needed now)

- **"Other ending" bunt PAs:** about half of all bunt-attempt PAs end in a swing-away after a foul or missed bunt. Under the approved action definition ("attempt at least once") they count as bunts.
- **`Strategic` and bunting:** `Strategic` is about 3 times as common on the first pitch of bunt-attempt PAs (19.7–27.1%) as on all PAs (6.0–8.2%). That's relevant to ASK A5, though it's an association, not an effect.
- **ABS overturns:** Savant's game feed has per-pitch `abs_challenge` fields if the heart-pitch work (ASK A4) needs overturns on earlier pitches.
- **Environment:** Windows Smart App Control blocks a compiled module on its first load. A re-run fixes it (noted in CLAUDE.md).

## Assumptions

All the assumptions from the data-check report (its last section) apply. In addition:
1. The data reflects Baseball Savant as of 2026-10-26.
2. The RE24 table uses 2026 regular-season innings 1–8. A PA's next state is the start of the next PA key in the same half-inning; if there is none, the half-inning is over and RE = 0.
3. Leaderboard coverage was probed with minimum = 1; the eligibility thresholds themselves are ASK A1.
4. Lineup slot = position among a team-game's first 9 PAs under the Step 0 definition.

## Decisions (2026-10-28)

Thomas approved Phase 0 and the recommendations above:

| Q | Answer |
|---|---|
| Q1 | **B: RE24 run value** from our own table. Summed `delta_run_exp` is kept as a comparison only |
| Q2 | Keep the first pitch; note that MLB and Savant figures use the last pitch |
| Q3 | (a) Don't collect depth data |
| Q4 | (a) Accept and document the error/FC bunt gap |
| Q5 | No postseason re-pull now |
| Q6 | Refinement #8 approved |

He also changed the design. These changes go beyond the Phase 0 questions; `docs/PLAN.md` has the full list.
- **Alignment in the state:** the realized infield alignment f is drawn each PA from p(non-standard | b, xwOBA, sprint speed, base-out) and is part of the state. The reward depends on it.
- **Pitch location:** four attack zones, with zone mix π(z | b, xwOBA). Each pitch is valued with a base-out × count table (RE288) that sums to RE24, for both swing-away and bunt.
- **Sampling:** every simulated PA gets fresh draws of the alignment and pitch zones.

## Addendum (2026-10-28): where `Strategic` occurs

**Why:** Thomas asked whether `Strategic` can be split into corners-in, everyone-in and first-base-in. MLB's glossary defines it as "any other tactical alignment", with an infielder playing in or holding the line, an outfield rover and a fifth infielder as examples. Is there any source that separates them?
- the Statcast CSV: no, it has three labels only (Check 2)
- Savant's positioning data: no, it has no game or PA ids (Check 3)
- Savant's game feed: no, it has no fielder positions (Check 3)
- MLB StatsAPI's live feed: no. In the saved 2026 feed, `defense` lists only which player is at each position (**verified**)

So `Strategic` stays one label. Because the model handles alignment by base-out state, the table below shows what it mostly means in each state.

First-pitch infield label, 2023–2026 regular season, selected states (`results/phase0/check2b_alignment_by_state.csv`; all 24 states are in the file):

| Base-out | All PAs | % Strategic | Bunt-attempt PAs | % Strategic |
|---|---|---|---|---|
| ___ 0 (bases empty) | 177,808 | 5.7 | 1,696 | 4.3 |
| 1__ 0 | 42,583 | 4.1 | 2,059 | 21.0 |
| _2_ 0 | 11,747 | 12.0 | 1,062 | 45.9 |
| 12_ 0 | 10,791 | 16.1 | 1,405 | 61.5 |
| 1_3 1 | 8,079 | 16.5 | 375 | 44.0 |
| __3 0 | 1,108 | 64.5 | 6 | — |
| __3 1 | 5,354 | 76.3 | 69 | 87.0 |
| 1__ 1 | 52,548 | 1.9 | 622 | 3.2 |
| ___ 2 | 102,805 | 7.4 | 655 | 6.0 |

**Reading (inferred, not verified):**
- With a runner on third and fewer than two outs, `Strategic` is mostly the infield playing in to cut off the run.
- In sacrifice situations (runners on first and/or second, nobody out), it is far more common on bunt-attempt PAs. That fits corners charging or playing in, but it is an association: it could also be batters bunting more when the defense is set for it.
- With a runner on first, `Strategic` is rare (1.9–5.7%), so a first baseman holding the runner doesn't appear to be labeled `Strategic`.
- Within one state the tactics can't be told apart, for example corners-in vs. everyone-in with runners on first and third.
