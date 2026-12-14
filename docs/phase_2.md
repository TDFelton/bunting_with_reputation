# Phase 2 report: opponent tests

Date: 2026-11-27. Status: **waiting for Thomas's approval** before Phase 3.

Every number here comes from a file in `results/phase2/`, written by a script in `scripts/`. The `docs/doc.md` entry for each choice and result is given as (Dnnn). Labels: **verified** = seen in data or code, **inferred** = reasoned but not checked directly, **unresolved** = couldn't be settled. All results are associations across batters with controls, not causal effects.

## What this does and why

The project asks whether a bunt pays off later, through how opponents treat a batter who has a bunting reputation. Phase 2 measures that treatment from Statcast, in three tests:

- **Test 1, the defense:** does the infield go **Strategic** (corners in, guarding the lines) more often against a batter the league sees as a bunter? And how fast does the league forget?
  - The league's view is a **belief**: a running average of the batter's bunt attempts, where each new PA moves it a little toward 1 (he bunted) or 0 (he didn't). The **forget rate** ρ sets how much: a large ρ means only recent PAs matter.
  - The test picks the forget rate whose beliefs best predict real alignments.
- **Test 2, what Strategic does:** given the alignment, how much more or less often does a ball become a "safe" result (the batter reaches with no out)? Measured for swung grounders and for fair bunts. m is the bunt effect divided by the grounder effect.
- **Test 3, the pitchers:** do pitchers throw a reputed bunter more pitches in the heart of the zone? Δh is the change in the heart share.

What came out of it:
- **Two beliefs, not one.** Defenses respond to two things, so the design now has two beliefs (D166):
  - **b_s**, the batter's long-run bunting record (forget rate ρ_s = 0.0005, half-life about 1,386 PAs; inferred), held fixed within a batter's MDP;
  - **b_f**, his recent bunting (ρ_f = 0.03, half-life about 23 PAs; inferred), which is the MDP's state.
- **The alignment model** is the MDP's alignment draw, p(f′).
- **The zone mix** is the simulator's pitch-location piece.
- **Test 2** checks the simulator's alignment effects.

## What was built

- `src/buntrl/opponent.py`:
  - `belief_grid`
  - `AlignmentModel`: an unpenalized logit with batter-clustered SEs, extra belief terms, batter fixed effects and Wald tests
  - `AlignmentDraw`: the saved alignment piece
  - `dl_shrink`: DerSimonian-Laird shrinkage
  - `ZoneMix` gained a second belief term, season dummies and a fixed-penalty fit
- `src/buntrl/batted_ball.py`: spray angle, lanes, earlier-ball counts and league-blended percentiles.
- Scripts: `phase2_spray_check.py`, `phase2_test1_*.py` (data, profile, two_beliefs, batter_fe, check, by_season, seasonal, select, save), `phase2_test2_*.py` (rows, profile, fit), `phase2_test3.py`, `phase2_figures.py`, `phase2_summary.py`.
- Saved pieces:
  - `results/phase2/alignment_model_2023_2025.pkl` (Test 1, validation version)
  - `results/phase2/zone_mix_test3_2023_2025.pkl` (Test 3, validation version)
  - Phase 3 refits both on 2023-2026 (A1).
- Estimates table: `results/phase2/phase2_estimates.csv`.
- Figures:
  - `test1_profiles.png`
  - `test1_alignment_by_b_f.png`
  - `test2_effects.png`
  - `test3_zones_by_b_f.png`

## Results

### Opening choices (D156-D159, verified)

- **B1:** Tests 1-3 are fit on 2023-2025 with season dummies and checked on held-out 2026. B2 and B4 carry over: every belief starts at b0 = 0.012869, and there are no pitcher fixed effects.
- **Spray angle:** only the formula without Petti's 0.75 puts "down the line" balls near ±45° (medians −46.7° and +47.5°).

### Test 1: defense response and memory

| Step | Finding | Source |
|---|---|---|
| One belief, 23 + 4 forget rates (D161-D162) | Log likelihood rises as ρ falls; best on the grid 0.0005; the ρ → 0 limit is 2.07 lower | `test1_profile_extended.*` |
| Two beliefs: slow + recent gap (D163-D164) | The gap adds information: clustered Wald p = 0.0004; CV gain 1.06 paired SEs (the rule fixed in advance was met, narrowly) | `test1_two_beliefs.*` |
| Batter fixed effects (D165) | b still predicts within hitters: Wald χ² = 60.0, p < 10⁻⁶; best ρ again 0.0005 | `test1_batter_fe.*` |
| Fast rate, slow fixed at 0.0005 (D168) | In-sample peak ρ_f = 0.004 (0.003-0.005 within 1.2 log-likelihood units) | `test1_two_beliefs_refine.*` |
| 2026 check of that fit (D169) | 2026 favors ρ_f ≈ 0.035; high-b_f hitters under-predicted | `test1_check_2026.*` |
| Each season alone (D170) | Best ρ_f 0.0015 / 0.0015 / 0.005 / 0.003 (2023-2026); coefficients swing between seasons (b_s +42 / −106 / −26 / −18) | `test1_by_season.*` |
| Season-specific terms, shrunk (D171-D172) | In-sample best 0.0015 (grid end), cluster-adjusted interval 0.0015-0.004 (design effect 6.63) | `test1_seasonal.*` |
| **ρ_f chosen without 2026 (D173)** | **ρ_f = 0.03**: fit 2023-24, lowest 2025 log loss; the 2025 curve is flat (whole grid within 0.000062 nats per PA) | `test1_seasonal_select.*` |

**Saved alignment piece, ρ_f = 0.03 (D174):** belief centers on the log-odds scale (SE):

| Term | Center (SE) |
|---|---|
| b_s − b0 | −25.93 (15.24) |
| b_s × speed (per ft/s) | +18.19 (7.35) |
| gap d = b_f − b_s | +1.42 (1.54) |
| d × speed | +0.84 (0.91) |

At this memory, the recent-bunting term is small and not clearly different from 0. Most of the belief signal is in the long-run record × speed term: faster hitters with a bunting record see more Strategic (inferred from the signs).

**2026 test:**
- Predicted Strategic share 0.0768 vs. actual 0.0828.
- By b_f bin, close up to b_f = 0.05, then under-predicted: b_f 0.05-0.1 predicted 0.072 vs. actual 0.096; above 0.1, 0.091 vs. 0.180 (`alignment_by_b_f.csv`, figure `test1_alignment_by_b_f.png`).

**One bunt's immediate effect** (pooled two-belief fit at ρ_f = 0.004, D169): P(Strategic) rises by +0.0021 (CI +0.0007 to +0.0035) with b_s held fixed, but only by +0.0006 (CI includes 0) when b_s also moves. Holding b_s fixed, as the MDP does (D166), overstates that effect. Phase 3 measures the bias (D171).

### Test 2: what Strategic does to safe outcomes (D175-D184)

Grounder controls are pre-swing only (D180): the hitter's own earlier xBA distribution (10th-90th percentiles, blended with the league, k = 226.5), his ground-ball rate, speed, xwOBA, hand, base-out and season. The bunt controls are situation group, outs, hand, speed and season.

| | 2023-25 (main) | 2026 (check) |
|---|---|---|
| Swung grounders: change in P(safe), Normal → Strategic | **+0.0230** (+0.0130 to +0.0325) | +0.0274 (+0.0104 to +0.0435) |
| Fair bunts | **−0.0743** (−0.1096 to −0.0381) | −0.1023 (−0.1504 to −0.0497) |
| m = bunt ÷ grounder | **−3.24** (−6.41 to −1.60) | −3.73 (−10.30 to −1.60) |

Strategic helps a swinging batter's grounders and hurts his bunts. m is negative by design (D179). The fallback sweep m ∈ {1, 2, 4} isn't triggered, because the CI excludes 0. A first version with post-swing controls (D177: grounders +0.0162) is kept for the record.

### Test 3: pitchers' zone mix (D186-D188)

| Change in share of pitches, b_f from 0 to 0.2 (b_s fixed) | Estimate (95% jackknife CI) |
|---|---|
| **Heart (Δh)** | **+0.0196** (+0.0122 to +0.0271) |
| Fringe | −0.0020 (−0.0105 to +0.0066) |
| Chase | −0.0077 (−0.0146 to −0.0009) |
| Waste | −0.0099 (−0.0158 to −0.0040) |

- **One bunt:** Heart +0.0029 (+0.0018 to +0.0039).
- **Reach of the contrast:** b_f = 0.2 is beyond 99.9% of fitting pitches (99.9th percentile 0.167).
- **2026 check:** Heart rises with b_f, as predicted. The actual share sits 0.4-1.5 points above predicted in every bin (`zones_by_b_f.csv`).
- **Second measure** (the pitch right after a foul or missed bunt, minus the count-matched share):
  - 2023-25: Heart **+0.0171** (SE 0.0069), Chase −0.0128 (0.0070); 4,075 pitches.
  - 2026: Heart +0.0090 (0.0099); 1,804 pitches.

## Checks that passed or failed

**Passed (verified):**
- The belief grid reproduces Phase 1's ρ = 0.03 beliefs exactly (D160).
- Every Test 1, 2 and 3 fit converged, including all CV folds and all 20 jackknife refits.
- The saved alignment piece reproduces its 2026 log loss and reloads identically (D174).
- Test 2's 2023-25 bunt rows match D131 exactly (3,526).
- The Test 3 ridge penalty at the grid edge doesn't affect the results: Δh is +0.01964 at C = 10 vs. +0.01962 at the tuned C = 0.01 (D187).

**Failed or fixed along the way:**
- The first fixed-effects run ran out of memory, from a script bug (D165).
- In the first seasonal run, the center model shifted the predicted level; fixed by measuring b_s from b0 (D172).
- The 2026 Test 2 fit failed because pickup distance gives away the outcome. The grounder controls were replaced (D179-D180).
- Three of my own logged numbers were wrong and corrected: D157, D178, D188.

**Not passed:**
- Test 1's in-sample profile and its 2026 check disagree on ρ_f (D169, D172).
- High-b_f hitters are under-predicted in 2026 (Test 1).
- Test 1's coefficients are unstable across seasons (D170).

## Limitations (for the report)

1. Test 1's belief coefficients vary a lot between seasons, with 2024 dominating. The pooled centers are imprecise, and ρ_f is only weakly determined (D170-D173).
2. Every Test 1 model under-predicts Strategic for heavy recent bunters in 2026. The response may be steeper than linear in d, which conflicts with assumption 3; not tested (D174).
3. Holding b_s fixed in the MDP overstates one bunt's immediate effect (D169). Its effect on investment value is measured in Phase 3 (D171).
4. The 2023 start ramp: every belief starts at b0 in 2023 because there's no earlier history, which may distort b_s's estimated effect (D165).
5. Bunting for a hit has no separate Strategic estimate: only 44 Strategic bunts, and the raw cell points the other way (D177, D180).
6. Test 2's grounder sample is chosen after the swing (D175). Grounders and bunts are selected samples.
7. The 2026 data had already been viewed (D169-D172) before the clean ρ_f protocol (D173), though the chosen ρ_f didn't use them.
8. H3 is not tested; Phase 5 was dropped (D185).

## Assumptions

Listed with their entries:
- D159: Test 1 rows; bunt PAs kept; no pitcher hand; centered speed; 2026 coded as 2025.
- D175 and D180: the Test 2 samples and controls; the 50-bin blend with k fitted on 5 bins (D182).
- D186: Test 3 rows as 1.8a; the jackknife evaluated on one fixed 200,000-pitch sample.
- D163-D166: the two-belief design.

## Open questions for Thomas

1. **Approve Phase 2?**
2. **The Phase 3 refit (A1):** every piece is refit on 2023-2026, and ρ_f is re-picked (D171). The 2023-24 → 2025 choice can't be repeated once 2026 is in the fit. Options I'd bring at the start of Phase 3:
   - keep ρ_f = 0.03
   - choose on 2026 from a 2023-25 fit (the same protocol, one year later)
   - re-pick in-sample
3. **The report's due date,** to set the Phase 3-8 schedule.

## pytest

163 passed (2026-11-27, run for this checkpoint).
