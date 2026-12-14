# Phase 1 report: tables, batter features, PA simulator

Date: 2026-11-26. Status: **waiting for Thomas's approval** before Phase 2.

Every number here comes from a file in `results/phase1/` (or a table in `data/derived/`), written by a script in `scripts/`. The `docs/doc.md` entry for each choice and result is given as (Dnnn). Labels: **verified** = seen in data or code, **inferred** = reasoned but not checked directly, **unresolved** = couldn't be settled.

---

## What this does and why

The MDP in Phase 3 needs a reward: the expected run value of a plate appearance (PA) for a given batter, base-out state, opponent belief and alignment, if he swings away or bunts. Phase 1 builds the machine that produces that number, and checks it against a season it never saw.

The machine is a **pitch-by-pitch PA simulator**. Each pitch, a zone is drawn, the batter takes, swings or bunts, and the result moves the count, until the PA ends in a strikeout, walk, hit by pitch, ball in play or fair bunt. Each ending is then valued in runs. Because the count can only move through 12 states, the simulator can be **solved exactly** instead of sampled: the count is treated as an absorbing Markov chain, and one small linear system gives the probability of every ending. That exact answer is what dynamic programming will use; the Phase 4 learners will sample PAs pitch by pitch from the same pieces, and a test shows the two agree.

Every piece is fitted on 2023-2025 and tested on 2026 (A9), using for each 2026 PA only what was known before it started (D054). After Thomas approves, every piece is refit on 2023-2026 for the final model (A1).

**Terms used below:**
- **PA (plate appearance):** one batter's complete turn at the plate.
- **Base-out state:** which bases are occupied plus the number of outs (24 states). "1_3 1" means runners on first and third with 1 out; "___ 0" means bases empty with 0 outs.
- **RE24 (run expectancy):** average runs scored from a base-out state to the end of the half-inning, from real 2023-2025 innings 1-8. A PA's **RE24 run value** is RE24(state after) - RE24(state before) + runs scored in the PA.
- **RE288:** the same by base-out state and count (24 x 12 cells). The **Markov-chain RE288** solves it from pitch-to-pitch transitions instead of averaging real innings (D041).
- **Attack zones:** Savant's four pitch-location zones: Heart, Fringe (Savant's "Shadow"), Chase, Waste (A4).
- **Alignment f:** the infield alignment on the PA's first pitch: **Strategic** (Statcast's `Strategic`: infield in, corners in, guarding the lines) or **Normal** (`Standard` or `Infield shade`).
- **b (belief):** the league's perceived bunt rate for the batter, updated after each PA by b <- (1 - rho) b + rho 1[bunt]. Phase 1 uses rho = 0.03 for validation only; Phase 2 estimates rho-hat.
- **Shrinkage (empirical Bayes):** a cell with little data is pulled toward its parent group's rate, by a strength fitted from the data itself. A cell with lots of data keeps its own rate.
- **Shift:** a batter's own deviation from the league in swing and whiff rates, by zone, in log-odds, shrunk toward similar hitters.
- **Log loss:** how surprised a model is by what happened; lower is better. Differences are in nats per PA, pitch or play.
- **z:** a gap divided by its standard error (SE). |z| above about 2 is unlikely to be chance; with 180,000 PAs, even tiny gaps reach that.
- **Swing-away / bunt PA:** a bunt PA has at least one bunt attempt (sacrifices included); every other PA is swing-away.

---

## What was built

| Substep | What | Main output | Script |
|---|---|---|---|
| 1.1a | PA table, 2023-2026, regular season and postseason marked | `data/derived/pa_table.parquet` | `phase1_tables.py` |
| 1.1b | RE24 and RE288 tables (2023-2025, innings 1-8), plus Markov-chain RE288 | `re24_table.csv`, `re288_table.csv`, `re288_markov_chain.csv` | `phase1_tables.py`, `phase1_re288_checks.py` |
| 1.1c | Pitch table with zones, actions and results | `data/derived/pitch_table.parquet` | `phase1_tables.py` |
| 1.2 | As-of batter features (xwOBA, sprint speed) | `data/derived/batter_features.parquet`, `batter_records_2026.csv` | `phase1_features.py` |
| 1.3 | Bunt histories in MLB play order | `data/derived/bunt_history.parquet` | `phase1_bunt_histories.py` |
| 1.4 | 2026 base-out shares by lineup slot | `base_out_by_slot_2026.csv` | `phase1_base_out_by_slot.py` |
| 1.5 | Swing-away pitch models: take, swing, swing result, with per-batter shifts | `take_model_rates.csv`, `shift_models_*.csv`, `batter_shifts_2026.parquet`; loader `src/buntrl/swing_away.py` | `phase1_pitch_models_cv.py`, `phase1_batter_shifts.py`, `phase1_take_model.py`, `phase1_shift_models.py`, `phase1_shifts_2026.py` |
| 1.6 | Ball-in-play class model (logit) and runner advancement | `bip_logit.pkl`, `runner_advancement.csv`, `mid_pa_baserunning.csv` | `phase1_bip_models_cv.py`, `phase1_bip_model.py`, `phase1_advancement.py`, `phase1_mid_pa_baserunning.py` |
| 1.7 | Bunt pieces: first-attempt count, attempt result, after-attempt action, fair-bunt class, bunt runner advancement | `first_attempt_counts.csv`, `bunt_pitch_models_situation.csv`, `bunt_outcomes.csv`, `bunt_advancement.csv`; loader `src/buntrl/bunt_model.py` | `phase1_bunt_table.py`, `phase1_first_attempt_counts.py`, `phase1_bunt_pitch_models_situation.py`, `phase1_bunt_outcomes.py` |
| 1.8a | Beliefs at rho = 0.03 and the 2023-2025 zone mix | `data/derived/beliefs_rho_0.03.parquet`, `zone_mix_2023_2025.pkl` | `phase1_zone_mix.py` |
| 1.8b-c | Exact count-chain solver; pitch-by-pitch simulator; their agreement | `src/buntrl/pa_chain.py`; `pa_chain_checks.json`, `pa_chain_monte_carlo.json` | `phase1_pa_chain.py`, `phase1_pa_chain_mc.py` |
| 1.8d | 2026 validation (own and averaged controls), held-out bunt check, RE288 comparison, figures | `validation_2026*`, `bunt_holdout.*`, `re288_compare.*`, four PNGs | `phase1_validation.py`, `phase1_bunt_holdout.py`, `phase1_re288_compare.py`, `phase1_validation_figures.py` |

The four Phase 1.8 figures: `results/phase1/validation_endings.png`, `validation_re24_by_state.png`, `validation_bunt_versions.png`, `re288_compare_heatmap.png`. Earlier figures: `re288_3d*.png`, `bip_run_value_3d_by_outs.png`.

---

## Results by substep

### 1.1 Tables (verified)

| Check | Result | Source |
|---|---|---|
| PAs vs. Baseball-Reference | exact in every season: 184,104 / 182,449 / 182,926 / 183,849 | `pa_table_checks.json` |
| Sacrifice bunts vs. Baseball-Reference | exact: 429 / 452 / 560 / 682 | `pa_table_checks.json` |
| Hidden fair bunts found through MLB's tag and applied | 144 (D057) | `bunt_tags_check.json` |
| RE24, bases empty 0 outs / first only 0 outs / loaded 0 outs / empty 2 outs | 0.505 / 0.902 / 2.377 / 0.103 runs | `re24_table.csv` |
| Pitch table | 2,895,939 pitches; the result gives the next count in all but 6 of 2,161,219 pitch pairs | `pitch_table_checks.json` |

### 1.2-1.4 Features, histories, lineup slots (verified)

- **Batter features** (D073): as-of xwOBA and sprint speed for all 746,010 PAs; a no-leak test (scrambling one date's results and dropping all later dates) leaves that date's features unchanged. **612 of 662 2026 hitters get an MDP**; 50 have no sprint speed (`batter_records_2026.csv`).
- **Bunt histories** (D076, D078): 733,328 regular-season PAs from 1,024 batters, in MLB's play order (doubleheaders by game number, suspended games on the day finished).
- **Base-out by lineup slot** (D080): all 183,849 2026 regular-season PAs counted; every row sums to 1; no empty cell (`base_out_by_slot_checks.json`).

### 1.5 Swing-away pitches

| Result | Value | Source |
|---|---|---|
| Model choice by batter-grouped 5-fold CV (D082 one-SE rule) | zone x count cell table wins both the swing and swing-result models; other candidates within 0.0003 | `pitch_models_cv_wide.json` (D088, D090) |
| Per-batter shifts, gain on 2025 over the cell table | about 9-11 SEs in every version; by-zone, similar-hitters target chosen (C1) | `batter_shifts_v2.json` (D096, D098) |
| Shift size | swing SD 0.30 log-odds; whiff SD 0.43; 2023 vs. 2024 correlation 0.90-0.94 | (D096) |
| In-sample calibration, 2023-2025 | overall rates within 0.0001; by zone within 0.003; **by count, swing rate off by up to 0.008** | `swing_away_checks.json` (D108) |

### 1.6 Balls in play

| Result | Value | Source |
|---|---|---|
| Model choice (four candidates, CV) | multinomial logit beats the cell table by 0.0031 nats (9.6 SE); interactions and boosting not better | `bip_models_cv_fixed.json` (D118, D119) |
| Strategic vs. Normal, hit probability on a ball in play | **+0.0136** (95% CI +0.0067 to +0.0193), mostly singles | `bip_model_checks.json` (D124) |
| Runner advancement | 168 rows, shrinkage k = 201.4; changes a row's run value by 0.001 runs on average | `runner_advancement_checks.json` (D122) |
| Mid-PA baserunning (left out of the simulator) | 3.08% of PAs; +0.0032 runs per PA; 2.2% of the mean absolute PA run value | `mid_pa_baserunning.json` (D123) |

### 1.7 Bunt PAs

| Result | Value | Source |
|---|---|---|
| Bunt-attempt PAs | 10,226 (2023-2026); share of PAs 1.150% / 1.329% / 1.383% / **1.716%** (2026) | `bunt_table_checks.json` (D126) |
| First-attempt count by start state, shrunk to situation | beats league rates on 2025 by 0.0137 nats (SE 0.0024) | `first_attempt_counts.json` (D127) |
| Attempt result and after-attempt action, **by situation** (sacrifice, squeeze, bunt for a hit), after-attempt also **by strikes** | beat the league-level form on 2025: +0.0054 (4.8 SE) and +0.0174 (3.6 SE); strikes level a further +0.0040 (2.3 SE) | `bunt_pitch_models_situation.json` (D144, D147) |
| Fair-bunt class (sac, safe, out, lead runner out, double play) by state x speed x alignment | shrunk beats situation-only rates on 2025 by 0.011 (2.9 SE) | `bunt_outcomes.json` (D131, D140) |

### 1.8 Beliefs, zone mix, exact chain

| Result | Value | Source |
|---|---|---|
| Starting belief b0 (2023-2025 league bunt-attempt rate) | 0.01287 | `zone_mix_2023_2025.json` (D138) |
| Zone mix: Heart share change from b = 0 to 0.2 (Δh) | +0.024 (Chase -0.011, Waste -0.012); b = 0.2 is beyond 99.98% of PAs | (D138) |
| Walk, HBP and strikeout runner rules vs. real PAs | 99.4%, 99.7%, 99.1% match | `pa_chain_checks.json` (D139) |
| Exact chain vs. simulated PAs (72 configurations x 10,000 PAs) | sum z^2 78.8 vs. chi-square(72), p = 0.27 | `pa_chain_monte_carlo.json` (D148) |

---

## The 2026 validation

182,143 held-out 2026 PAs (3,139 bunt), each solved exactly for the action actually taken, with only pre-PA information (D142, D149). Left out: PAs with an unlocated pitch or no alignment (575), with no pitch rows (502), new hitters' PAs before a first speed (503), and intentional walks (126).

**Endings, all PAs** (`validation_2026.json`, `validation_2026_endings.csv`; figure `validation_endings.png`)

| Ending | Predicted | Actual | z |
|---|---|---|---|
| Strikeout | 0.2247 | 0.2219 | -2.8 |
| Walk | 0.0811 | 0.0860 | +7.7 |
| Hit by pitch | 0.0109 | 0.0116 | +2.9 |
| Ball in play (swing) | 0.6747 | 0.6713 | -3.1 |
| Fair bunt | 0.0084 | 0.0090 | +3.7 |

**Run value and pitches**

| Measure | Predicted | Actual | Gap | z |
|---|---|---|---|---|
| Expected RE24 per PA, all | -0.0061 | -0.0024 | +0.0036 | +3.1 |
| Expected RE24 per PA, bunt PAs | -0.0364 | -0.0146 | +0.0219 | +2.6 |
| Pitches per PA, swing-away | 3.887 | 3.907 | +0.019 | +4.3 |

- By start state: largest |z| 3.31; sum of z^2 over the 24 states 62.5 (`validation_re24_by_state.csv`; figure `validation_re24_by_state.png`).
- Counts reached (swing-away): within 0.009 at every count; ball-side counts (1-0, 2-0, 3-0) reached more often than predicted (`validation_2026_count_reach.csv`).

**Lineup-slot-averaged version (as the MDP will use the controls; D150)**

| | Own controls | Averaged |
|---|---|---|
| Change per PA in expected RE24 | n/a | mean absolute 0.0021 runs, largest 0.024 |
| RE24 gap, all PAs | +0.0036 (z 3.1) | +0.0031 (z 2.6) |
| Sum of z^2 by start state | 62.5 | 64.8 |

**Bunt PAs by situation, share ending in a fair bunt** (`bunt_versions_2026.csv`; figure `validation_bunt_versions.png`; D153)

| Situation | League-level pieces (D142) | By situation (D145) | Now (D147) | Actual |
|---|---|---|---|---|
| Sacrifice | 0.486 | 0.544 | 0.543 | 0.580 |
| Squeeze | 0.483 | 0.518 | 0.514 | 0.558 |
| Bunt for a hit | 0.481 | 0.400 | 0.400 | 0.425 |

Bunt strikeouts per bunt PA: 0.0094 / 0.0116 / 0.0098, actual 0.0070.

**Held-out bunt check, shrunk vs. raw bunt pieces** (`bunt_holdout.json`; D151)

| | Shrunk | Raw |
|---|---|---|
| Real endings given probability 0 | 2 | 30 |
| Mean log loss of the actual ending | 1.974 | 2.257 |
| Raw minus shrunk, without the zero-probability PAs | | -0.0044 (SE 0.0028) |

**Average hitter vs. Markov-chain RE288, 2023-2025** (`re288_compare.json`; figure `re288_compare_heatmap.png`; D152)

| Simulator minus chain | Runs |
|---|---|
| Correlation over 288 cells | 0.9994 |
| Mean, pitch-weighted | -0.0035 |
| Mean absolute, pitch-weighted | 0.0062 |
| Largest (bases loaded, 0 outs, 1-0) | +0.079 |

---

## Checks that passed or failed

| Check | Result |
|---|---|
| Tables vs. outside sources (PAs, sacrifices) | **Passed**, exact (verified) |
| No-leak test for batter features | **Passed** (verified) |
| Exact chain = mean of simulated PAs (DP and learners solve the same MDP) | **Passed**, p = 0.27 (verified) |
| Endings sum to 1 for every PA | **Passed**, largest error 0 (verified) |
| Shrinkage helps on held-out data (shifts, first-attempt counts, bunt pieces) | **Passed** (verified) |
| Count reach and ball-in-play outcomes on 2026 | **Passed** within 0.009 and 0.003, though many gaps are statistically detectable at this sample size (verified) |
| Walk rate on 2026 | **Failed** (z +7.7). Cause: the league walked more in 2026 (8.70% of no-bunt PAs vs. 7.98-8.41% in 2023-2025; `walk_rates_by_season.json`, D142). Unresolved why |
| Overall RE24 level on 2026 | **Gap +0.0036 runs per PA** (z 3.1), about the size of the mid-PA baserunning left out (inferred) |
| Fair-bunt share by situation | **Improved, not closed**: sacrifice z +7.8 -> +3.0 (D145, D148) |
| Bunt strikeouts | **Improved, not closed**: z -2.4 -> -1.6 (D148) |

---

## Limitations (for the report)

1. **Bunt selection.** Fair-bunt outcomes come from bunts hitters chose to attempt, presumably when the defense allowed it; the model sees the defense only through the alignment label. Bunt values may be too high for a hitter bunting in any situation (D139, D140; inferred). On 2026, bunt PAs' real run value was 0.022 runs above the prediction (z 2.6), so in those PAs the bunts hitters chose did better than predicted, not worse.
2. **Bases-loaded bunting.** For the average hitter, bunting minus swinging away is +0.132 runs (0 outs) and +0.128 (1 out), because no bases-loaded bunt double play occurred in 2023-2025 and that row stays off (D140; `pa_chain_checks.json`).
3. **Mid-PA baserunning left out** (steals, wild pitches): about +0.003 runs per PA on average, more with a runner on first (D123). It also makes two real 2026 bunt PAs impossible in the simulator (a runner reached third mid-PA, then a sac fly; D151).
4. **The 2026 walk increase** is not in a model fitted on 2023-2025; the final 2023-2026 refit takes it in.
5. **Count effects.** Batter shifts are by zone only, so the swing rate by count is off by up to 0.008 in sample (D108), and ball-side counts run about 0.008-0.010 runs low against RE288 (D152).
6. **Remaining bunt gaps,** reported as limitations by Thomas (D149): sacrifice PAs end in a fair bunt 0.543 predicted vs. 0.580 actual; bunt strikeouts 0.0098 vs. 0.0070. A later attempt goes fair more often than a first one (0.537 vs. 0.456, D143), which the model doesn't capture.
7. **Doubles and double plays** on balls in play are over-predicted on 2026 by about 0.002 each (z -5.3, -5.7).
8. **New 2026 hitters** get shifts close to league average (D106), so the validation tests them mostly as average hitters.
9. **The zone mix uses rho = 0.03,** not rho-hat, and its change at b = 0.2 extrapolates beyond nearly all data (D138). Phase 2 refits it at rho-hat with CIs.
10. **The averaged version uses the whole 2026 season,** including situations after the PA, as D137 accepted for that sensitivity version.

---

## Assumptions

All are logged in `docs/doc.md` and `docs/decisions.md`; the main ones for the write-up:
- Every simulator piece is fitted on 2023-2025, regular season only; 2026 is held out (A9, D070, D082).
- The base-out state and b stay fixed during a PA (mid-PA baserunning left out, decided 2026-10-28).
- A ball in play's class depends on the zone of the in-play pitch, the base-out state at the ball in play, alignment, speed and xwOBA; no count (D109, D113).
- Walk and hit by pitch force runners up one base; a strikeout adds an out with runners holding (D139).
- A two-strike foul or missed bunt is a strikeout, kept apart as "bunt strikeout" (D142).
- `strikeout_double_play` counts as a strikeout; intentional walks are dropped from the validation (D149).
- Bases-loaded bunt outs with no data are filled with "runners hold" (D140).
- The validation zone mix uses rho = 0.03 and starts every hitter at b0 (D136).
- In the averaged version, base-out, inning and score come from the PA's own lineup slot, and handedness from the batter's own 2026 PAs, combined as independent (D150).

---

## Open questions for Thomas

1. **Approve Phase 1?** Then Phase 2 starts.
2. **When to refit on 2023-2026 (A1).** The plan says everything refits after validation. My recommendation: refit the simulator pieces at the start of Phase 3, after Phase 2 has estimated rho-hat and refit the zone mix on 2023-2026, so the MDP's rewards are built once with every final piece. Alternative: refit now, before Phase 2.
3. **Phase 2's open choices** come first in that phase, as planned: ASK B1 (years for Tests 1-2) and ASK B3 (the grounder lane boundaries).

---

## pytest

**151 passed** (`python -m pytest -q`, 2026-11-26, 145 s).
