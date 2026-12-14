# Phase 4 report: Q-learning against the exact optimum

Model: `depth35_full_pl200_no3` (approved D259 and D277). Run finished 2026-12-04; analyzed 2026-12-05.
Decisions: D270–D279 in `docs/doc.md`. Every number below is in `results/phase4/` (files named at each table).

## What this does and why (plain language)

**The question Phase 4 answers.** Phase 3 computed each hitter's best bunting policy exactly, by dynamic programming (DP). DP needs the full model of how opponents react: how the defense and the pitchers change as the hitter's bunting reputation grows. A real hitter doesn't have that model. Phase 4 asks whether a learner that only *tries things and sees what happens* can find the same policy, how much practice it needs, and how much it loses on the way.

**Terms.**
- **Policy:** a rule that says, in each situation, swing away or bunt.
- **Situation (state):** the bases and outs, the defense's alignment (Strategic or Normal), and the hitter's reputation b_f, his share of bunts over his last 200 PAs. That gives 24 × 2 × 101 = 4,848 situations.
- **Q-learning:** a method that keeps a table with one number per situation and action, its estimate of the runs that action is worth from now on. After each PA it nudges that number toward what actually happened plus its estimate of what comes next. The policy it would follow if it stopped exploring (its **greedy policy**) picks the action with the larger number.
- **Exploring (ε = 0.1):** 10% of the time the learner picks an action at random, so that it keeps trying both.
- **Learning rate α = 1/n^0.8:** how far each nudge goes. n is how many times this run has tried this action in this situation, so the steps shrink as experience builds.
- **Loss:** how many runs per 600 PAs (about one season) the learner's greedy policy scores below the exact optimum. It is computed exactly in the model, with no simulation noise, starting from the hitter's real reputation entering 2026. 0 means the learner found the best policy.
- **Learned:** a loss of 0.1 runs per 600 PAs or less that stays there to the end (D3, D272).
- **Short-sighted (myopic) policy:** knows the model and the current reputation, but ignores that today's bunt changes tomorrow's reputation. The gap between it and the optimum is the value of planning for reputation (D232).

**Three learners, same environment, same scoring.** They differ only in what they are allowed to see:
1. **Full:** sees the exact reputation b_f (101 values), so it has the 4,848-situation table.
2. **Coarse (D278–D279):** sees only which of 10 ranges b_f falls in. Its ranges start at 0, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2 and 0.3. That gives 480 situations. A short pilot on other seeds chose the ranges.
3. **Belief-blind:** sees bases, outs and alignment but not b_f, so it has 48 situations. The world still reacts to its reputation; it just can't see it (D4).

A bigger table can describe a better policy, but each cell gets less practice. Comparing the three shows where that trade-off falls.

**How the learners practice.** Each PA is simulated pitch by pitch from the same fitted models DP uses, so the sampled run values average exactly to DP's rewards. Practice comes in 600-PA "seasons" that start at a random reputation between 0 and 0.2. The end of a season is a time cut, not the end of the world: the learner still counts the value of what comes next. Each learner starts from the exact value of never bunting, because starting from zeros failed in the pilot (D274, D275).

## What was built

- `src/buntrl/env.py`: the environment. `HitterEnv` runs one hitter; `BatchEnv` runs many runs side by side with the same probabilities. It now uses the 200-PA memory and each hitter's own run values from the lineup behind him (D277).
- `src/buntrl/agents.py`: `QLearner` (batched; full, coarse or belief-blind through a map of which table row each belief uses), `OneRun` (one run, used to check the batched code), `ranges` (the coarse map).
- `scripts/phase4_q_learning.py`: the main run, which saves and resumes. `scripts/phase4_analysis.py`: tables and figures. `scripts/phase4_coarse_pilot.py`: the pilot that chose the ranges. Earlier: `phase4_choices.py`, `phase4_pilot.py`.
- Tests: `tests/test_env.py`, `tests/test_agents.py`.

**The run (verified, `q_run_depth35_full_pl200_no3.json`, `q_curves_depth35_full_pl200_no3.csv`):**
- 30 hitters × 3 learners × 20 seeds (0–19) = 1,800 runs with the plain reward.
- The 8 hitters whose free optimum breaks the season bunt cap also ran with DP's bunt price charged per bunt (D273): 480 runs.
- 2,280 runs, 100 million PAs each, 27 checkpoints each. No errors, and no policy scored above its optimum.
- Run time: 6.2 hours for the slowest of the 13 batches running side by side (22,500 seconds of wall time). Settings: α = 1/n^0.8, ε = 0.1, γ = 0.999.

## Results

### 1. How close each learner gets (plain reward, 30 hitters, after 100 million PAs)

From `q_analysis_depth35_full_pl200_no3.json`. Losses are in runs per 600 PAs, as the mean over 20 seeds, summarized across the 30 hitters.

| Learner | Mean loss | Median | Range | Hitters learned (mean curve ≤ 0.1, staying) | Runs learned (of 600) | Agreement with the optimum |
|---|---|---|---|---|---|---|
| Full (exact b_f) | 0.42 | 0.39 | 0.16 – 0.70 | 0 | 25 | 0.71 |
| Coarse (10 ranges) | **0.21** | 0.19 | 0.09 – 0.46 | 2 (Walls, Young) | 167 | 0.84 |
| Belief-blind | 0.39 | **0.13** | 0 – 2.60 | 12 | 344 | 0.92 |
| *Never bunt (the starting point)* | | 0.17 | | | | |
| *Short-sighted policy* | | 0.64 | | | | |

"Agreement" is the share of situations, weighted by how often the optimal policy visits them, where the learner picks the optimal action.

- **Verified:** the coarse learner is the most reliable. Its worst hitter loses 0.46, while the blind learner's loses 2.60. Its mean loss is half the full learner's.
- **Verified:** the belief-blind learner is all or nothing. It learns 12 hitters, but loses 2.6 runs for Caballero and Young and 0.76–0.86 for Turang, Heineman and Abrams. That is more than never bunting would cost them (0.17, 0.12, 0, 0.17 and 0.33).
- **Verified:** the full learner learns no hitter in 100 million PAs. Its curves are still falling at the end (`fig_learning_curves_depth35_full_pl200_no3.png`).
- **Inferred:** 100 million PAs is about 170,000 seasons, so none of this is a claim that a real hitter could learn this way in a career. The question is whether the policy can be learned from experience at all, and at what cost.

### 2. Does seeing the reputation help? (H2)

These are pairwise comparisons per hitter at 100 million PAs. "Clearly better" means the 95% interval of the difference excludes 0. Source: `q_summary_depth35_full_pl200_no3.csv`.

| Comparison | First clearly better | Second clearly better | Unclear |
|---|---|---|---|
| Coarse vs. full | 23 | 0 | 7 |
| Coarse vs. belief-blind | 5 | 11 | 14 |
| Full vs. belief-blind | 5 | 19 | 6 |

- **Seeing the reputation helps for these 5 (verified):** McCarthy, Caballero, Abrams and Young with both learners; Turang with coarse and Raley with full. Their best policies change with b_f: they should bunt while the reputation is low and stop as it grows. A learner that can't see b_f can't follow that rule.
- **Belief-blind is better for these 11 against coarse (verified):** Turner, Buxton, Bohm, Wells, Walls, García Jr., Rodríguez, Witt, Donovan, Basallo and Wood. Six of them have an optimal rate under 1%, and Basallo's is 1.2%. Reading (inferred): for these hitters one rule fits every b_f they visit, and the 48-cell table learns it fastest.
- **H2 as stated in PLAN** ("belief-blind converges to the myopic policy and misses the investment value"):
  - It holds for Caballero and Young. Their blind losses (2.60, 2.58) sit at the short-sighted policy's (3.31, 2.48) (verified).
  - Elsewhere it doesn't: belief-blind ends ahead of the short-sighted policy for 24 of the 30 hitters (verified).
  - Reading (inferred): when one fixed rule is good enough, not seeing b_f costs nothing. When the best rule depends on b_f, it costs a lot.
- **Why coarse beats full (inferred):** the optimal policy hardly changes between neighboring b_f values, so 101 separate rows spread the same experience over ten times as many cells for little gain. The pilot showed the same thing on other seeds (D279).

### 3. Learning against planners with the wrong model (Phase 6, folded in; E1)

A planner here is DP run with a wrong opponent model, then scored exactly in the true one. Columns: hitters (of 30) where the learner ends ahead and stays ahead; the median PAs at which that happens; the planner's median loss. Source: `q_analysis_*.json`, `q_crossovers_*.csv`, `fig_wrong_models_*.png`.

| Planner | Median loss | Full: ahead / median PAs | Coarse | Belief-blind |
|---|---|---|---|---|
| Assumes no response | 8.15 | 26 / 0.1M | 27 / 0.1M | 28 / 0.1M |
| Assumes half the response | 0.20 | 8 / 15M | 13 / 5M | 12 / 2M |
| Assumes double the response | 0.11 | 10 / 6.2M | 12 / 1.5M | 12 / 0.35M |
| Assumes memory 3× longer | 0.01 | 0 | 1 / 90M | 2 / 50M |
| Short-sighted (right model, ignores the future) | 0.64 | 19 / 15M | 23 / 3M | 24 / 0.5M |
| Never bunt | 0.17 | 13 / 2M | 17 / 1M | 13 / 0.1M |

- **Verified:** a planner that assumes the opponents don't react loses a median 8.15 runs per 600 PAs. Every learner beats it within the first 100,000 PAs for 26 to 28 hitters. This is the case where learning is clearly worth more than planning with a wrong model.
- **Verified:** a planner that gets the reaction's strength wrong by a factor of 2 loses only 0.11 to 0.20. A learner overtakes it for about a third of the hitters, and only after millions of PAs.
- **Verified:** the wrong memory length costs a planner almost nothing (0.01), so learners don't beat it. The advice hardly depends on memory length, as in Phase 3 (D256).

### 4. Hitters held by the bunt cap, with DP's bunt price (8 hitters)

Source: `q_analysis_*.json` ("priced") and `fig_learning_curves_priced_*.png`. Losses are measured in the priced problem, the one the learner is actually solving.

| Learner | Mean loss | Range | Hitters learned |
|---|---|---|---|
| Full | 0.29 | 0.07 – 0.43 | 1 (McCarthy) |
| Coarse | **0.21** | 0.14 – 0.39 | 0 |
| Belief-blind | 0.32 | 0.14 – 0.48 | 0 |

Every learner beats never bunting for all 8. Against the short-sighted policy, each learner ends ahead for 2 to 4 of the 8.

## Checks

- **pytest:** 299 passed (2026-12-05, 8 min 12 s). That includes 98 environment and learner tests, which check that the stored tables reproduce DP's rewards to 1e-9, that sampled rewards, endings, zones and transitions match DP within 4 standard errors, the Bellman equation under the optimal policy, the batched learner against the one-run learner, and the coarse table by hand.
- **Run completeness (verified):** 2,280 runs × 27 checkpoints = 61,560 rows. No duplicates, no missing values. The smallest loss is −2.6e-12, which is rounding.
- **Analysis reproducibility (verified):** rerunning `phase4_analysis.py` on the previous version's run gave identical numbers (D277).

## Assumptions and limitations (state these in the report)

1. **Learners start out knowing the value of never bunting** (D275). Starting from zeros did no better than never bunting in the pilot (D274). The learners still have to discover every bunting value.
2. **The learner practices inside the estimated simulator.** "Learned" means learned in this model; a mistake in the model is a mistake for DP and the learners alike.
3. **The uncapped optimum for the 8 cap-bound hitters is not a recommendation:** their free rates break the season cap.
4. **The bunt price is a number only DP could compute.** The capped optimum mixes two policies (D233), so no single learned policy can match it exactly.
5. **Seeds reproduce per batch, not per run.** The runs in one batch share a random generator seeded with (batch, seeds 0–19), so one run can't be rerun alone (D275).
6. **The four coarse-pilot hitters are also in the main run** (Turang, Caballero, Raley, Crow-Armstrong), with other seeds, so the ranges are slightly favored for them (D278). The pilot's choice of 10 over 11 ranges was a near-tie (D279).
7. **The reputation effect may be too strong.** When a hitter changes his own bunting, real third basemen move about a third as far as the model assumes (D252). If so, the model overstates how much reputation matters, and with it the cost of not seeing b_f. This is a limit of the environment, not of the learners.
8. **100 million PAs is a computing budget, not a career.** No claim is made that a real hitter learns this way.
9. **The settings are fixed choices, not tuned on seeds 0–19:** α = 1/n^0.8, ε = 0.1, 600-PA seasons starting at b_f between 0 and 0.2. The pilot used other seeds (D274). No learner was tuned toward real 2026 bunt rates.

## Open questions for Thomas

- **Approve Phase 4?**
- The old version's run (`depth35_full_no3`, D276) is kept as a comparison only; its files keep their own version names.
- Phase 3's rolling 2026 test (D261) is separate; no learner was scored against real 2026 bunting.

## Figures (static PNGs in `results/phase4/`)

- `fig_learning_curves_depth35_full_pl200_no3.png`: 30 hitters, three learners, mean of 20 runs with 95% bands, with the short-sighted and never-bunt levels.
- `fig_final_losses_depth35_full_pl200_no3.png`: final loss by hitter with 95% intervals.
- `fig_wrong_models_depth35_full_pl200_no3.png`: hitters where learning is ahead of each wrong-model planner, by PAs practiced.
- `fig_learning_curves_priced_depth35_full_pl200_no3.png`: the 8 hitters with the bunt price.
