# Phase 3 report: MDP, dynamic programming, baselines, validation gate

Final model: **`depth35_full_pl200_no3`**, approved by Thomas on 2026-12-03 (D259). Report rewritten 2026-12-04. The report on the earlier version `midpoint_safe` is kept in `phase_3_midpoint_safe.md`.

Every number comes from a file in `results/phase3/`, written by a script in `scripts/`. (Dnnn) is the `docs/doc.md` entry for a choice. Labels: **verified** = seen in data, code or a results file; **inferred** = reasoned, not checked directly; **unresolved** = not settled. Results are associations in a fitted model, not causal effects.

## What this does and why

Phase 3 turns the fitted pieces from Phases 1 and 2 into one decision problem per hitter and solves it exactly.

- A **Markov decision process (MDP)** describes a repeated choice. Before each plate appearance (PA), the batter sees the **state** and picks an **action**: swing away or bunt. He gets a **reward** (the PA's expected run value), and the next state depends partly on what he did.
- The state has three parts: the base-out situation, the infield alignment, and **b_f**, his reputation. b_f is the share of his last 200 PAs in which he tried to bunt.
- A bunt pays twice. It has a run value now, and it raises b_f, which changes how the defense plays and how pitchers throw to him later.
- **Dynamic programming (DP)** finds the best **policy** (a rule from state to action) exactly. Policy iteration does the solving, and value iteration is a second method that must agree.
- **Discounting:** a run k PAs from now counts γ^k as much, with γ = 0.999. That is an effective horizon of about 1,000 PAs.
- **Baselines** are simple rules scored in the same model: never bunt; bunt at random at his real 2026 rate; and **myopic**, which bunts whenever it beats swinging in this PA and ignores reputation.
- **Planning value** = optimal minus myopic. It is the headline measure of what thinking about reputation is worth (D232).
- The **validation gate** compares the model with real 2026 play before any learning agent uses it.

## The final model (verified)

- **Hitters:** all 612 hitters of 2026 with a sprint speed, each as he entered 2026, with pieces fitted on 2023-25.
- **State:** 24 base-out states × 101 values of b_f (0 to 0.5) × 2 alignments = 4,848 states.
- **Reputation:** b_f moves by ρ_f = 1/200 per PA, then is rounded at random to a grid point so that the mean is kept (D257). At the start of 2026 its median is 0.012 and its 90th percentile 0.040.
- **Defense:** P(Strategic) depends on b_f, xwOBA, speed and base-out. Its response is learned from the last 28 days of games (D210-D212).
- **Pitchers:** the mix of pitch zones shifts with b_f (D212).
- **Swings:** the ball-in-play model includes the hitter's **barrel rate**, the share of his balls in play hit hard at an ideal angle. It lowers the 2025 prediction error (log loss gain 0.00216 per ball, SE 0.00028; D250).
- **Lineup:** run values are adjusted for the average xwOBA of the three hitters behind him (D250, D255).
- **Bunts:**
  - P(fair) is the league rate for the situation, shifted by each hitter's own shrunk skill (D217).
  - P(safe | fair) depends on the situation (sacrifice or bunt for a hit), alignment, speed (+0.189 log-odds per ft/s) and third-base depth (+0.035 per foot; D238-D240). **Safe** means the batter reaches with no out.
  - Third-base depth depends on speed, xwOBA and b_f. The third baseman moves in as the hitter bunts more, and back out as he bunts less.
- **Full credit and own record:** two assumptions about how often a bunt for a hit is safe.
  - **Full credit (the final model):** every hitter starts from the rate real bunters achieve, about 0.51 on average, then is adjusted for speed, alignment and depth (D248).
  - **Own record (`depth35_skill_pl200_no3`, reported beside it):** half the edge of bunts for a hit over sacrifices, plus each hitter's own 2023-25 safe record, shrunk toward the average (D240).
- **No bunt** when third base is occupied, which covers 12 of the 24 base-out states (D245).
- **Season cap:** 17.2% of PAs, which is the highest real 2026 rate (15.2%, 200+ PAs) plus 2 points. It applies to both the discounted and the long-run rate (D204, D218). A capped hitter's best plan mixes two policies.
- **Reward:** the simulator's exact expected RE24, the change in expected runs plus the runs scored in the PA.

## Results

Files: `final_summary.json`, `final_hitters.csv`, `policies_<version>.*`, `planning_value_<version>.*`, `report_tables_<version>.json`.

### Solver checks (verified)

Policy and value iteration choose the same action in every state for all 612 hitters, in both versions. No policy spends any measurable time at the top of the b_f grid.

### Bunt rates (long-run share of PAs)

| | Full credit (final) | Own record | Real 2026 |
|---|---|---|---|
| Mean | 2.1% | 0.9% | 2.3% |
| Median | 0.5% | 0.3% | 1.0% |
| 90th percentile | 6.5% | 2.5% | 6.4% |
| Highest | 16.9% | 12.6% | 23.5% |
| Hitters who ever bunt | 366 | 336 | |
| Hitters above 5% | 81 | 10 | |
| Held by the cap | 16 | 0 | |
| Rank correlation with real rates, 359 regulars (200+ PAs) | 0.304 | 0.320 | |

Under full credit, faster hitters bunt more (rank correlation +0.57) and better hitters bunt less (−0.36 with xwOBA).

### Selected hitters (all 30 are in `final_hitters.csv`)

| Hitter | Real 2026 | Full credit | Own record |
|---|---|---|---|
| McCarthy | 8.4% | 16.4% | 5.6% |
| Simpson | 9.8% | 16.3% | 2.4% |
| DeLuca | 3.2% | 16.2% | 2.7% |
| Crow-Armstrong | 1.8% | 15.4% | 2.4% |
| Mangum | 7.5% | 15.3% | 9.0% |
| Buxton | 0.0% | 15.2% | 1.9% |
| Turner | 0.1% | 15.1% | 2.0% |
| J. Rodríguez | 0.0% | 13.5% | 3.3% |
| Witt | 0.0% | 12.1% | 1.0% |
| Raley | 3.1% | 10.7% | 12.6% |
| Caballero | 7.9% | 3.2% | 1.4% |
| Altuve | 3.5% | 1.9% | 8.8% |
| Fermin | 5.7% | 1.6% | 8.2% |
| Hamilton | 15.2% | 0.5% | 0.0% |
| Walls | 11.5% | 0.0% | 0.0% |
| Friedl | 9.6% | 0.0% | 0.5% |
| Judge | 0.0% | 0.0% | 0.0% |

### What bunting and planning are worth (runs per 600 PAs)

| | Full credit | Own record |
|---|---|---|
| Planning value: median | 0.73 | 0.10 |
| Planning value: 90th percentile | 1.66 | 0.30 |
| Planning value: highest | 3.69 | 2.63 |
| Planning value above 0 | 94% of hitters | 85% |
| Optimal bunts less / more than myopic | 557 / 18 hitters | 519 / 0 |

Over each version's season, the optimal policy beats never bunting by a median of 0.03 runs under full credit (90th percentile 0.64, highest 4.06) and 0.02 under own record (0.34, 2.02).

- **Reputation is mostly a cost.** Planning ahead nearly always means bunting less, because a bunting reputation brings the third baseman in and changes the alignment and the pitches.
- **Bunting is worth little to most hitters** and up to about 4 runs a season to a few.
- **The size of the planning value depends on the safe-rate assumption.** It is about 8 times larger under full credit, because a myopic hitter who believes bunts succeed half the time bunts far too often.

## Validation gate, real 2026 PAs (`validation_gate_*.json`, `version_compare.json`)

| Check | Final model | Previous main version (`depth35_full_no3`) |
|---|---|---|
| Swing PAs, actual minus model, runs per PA (179,153 PAs) | +0.0031 | +0.0049 |
| Correlation with hitters' real swing results | 0.320 | 0.306 |
| Same, 307 hitters who rarely bunt | 0.196 | 0.235 |
| b_f under each hitter's real rate, simulated vs. real mean | 0.0180 vs. 0.0182 (correlation 0.972) | 0.0168 vs. 0.0170 (0.977) |
| P(Strategic), model vs. real, b_f up to 0.005 | 0.087 vs. 0.085 | 0.088 vs. 0.087 |
| P(Strategic), model vs. real, b_f 0.05 to 0.1 | 0.097 vs. 0.119 | 0.103 vs. 0.124 |
| P(Strategic), model vs. real, b_f above 0.1 | 0.192 vs. 0.224 | 0.219 vs. 0.232 |
| Batter did what the model advises | 91.6% of PAs | 91.6% |

- **Where the model says bunt,** it claims a gain of 0.035 runs per PA. Real swings there beat the model by 0.003 (SE 0.004), so undervalued swings do not explain the gain.
- **The gain itself is unconfirmed.** Only 199 real bunts happened in those spots. They came in 0.012 runs below the model, with a standard error of 0.028.
- **Where the model says swing,** real bunts beat the model's bunt value by 0.026 runs (SE 0.009). Batters probably bunt when the moment looks good (inferred).
- **Weak spots:** the model understates the defense's reaction to heavy bunters.
- **Own record** has the same swing values and the same belief check, so those rows are identical.

## Final 2026 test: inputs updated every 10 PAs (D261-D262; `rolling_test.json`, `rolling_test_hitters.csv`)

**What it does:** each hitter's 2026 season is cut into blocks of 10 PAs. Before each block, his xwOBA, swing tendencies, bunt skill and barrel rate are updated with what had already happened, and his MDP is re-solved from his current b_f. His next PAs are then scored against that model. Sprint speed stays at its value entering 2026. The test covers 612 hitters and 18,621 hitter-blocks.

### Rates for the 30 hitters (long-run share of PAs the model advises bunting)

"Average" weights each block by its PAs. "Last" is the final block of 2026. These are advice, not predictions of what hitters will do.

| Hitter | Real 2026 | Full credit: entering 2026 | Average | Low to high | Last | Own record: average | Low to high |
|---|---|---|---|---|---|---|---|
| Simpson, Chandler | 9.8% | 16.3% | 16.6% | 16.3% to 16.8% | 16.8% | 3.2% | 2.3% to 6.1% |
| DeLuca, Jonny | 3.2% | 16.2% | 16.2% | 16.2% to 16.3% | 16.2% | 2.8% | 2.7% to 3.3% |
| McCarthy, Jake | 8.4% | 16.4% | 16.1% | 15.7% to 16.6% | 15.9% | 4.8% | 3.0% to 8.5% |
| Hill, Derek | 11.6% | 16.0% | 16.0% | 15.9% to 16.2% | 15.9% | 2.6% | 2.6% to 2.7% |
| Mangum, Jake | 7.5% | 15.3% | 15.7% | 15.3% to 15.9% | 15.9% | 10.7% | 6.1% to 15.9% |
| Crow-Armstrong, Pete | 1.8% | 15.4% | 15.3% | 15.1% to 15.6% | 15.3% | 2.8% | 2.0% to 3.8% |
| Rafaela, Ceddanne | 2.6% | 15.7% | 15.2% | 15.1% to 15.7% | 15.1% | 2.8% | 2.8% to 2.9% |
| Buxton, Byron | 0.0% | 15.2% | 15.2% | 15.2% to 15.2% | 15.2% | 1.9% | 1.8% to 1.9% |
| Turner, Trea | 0.1% | 15.1% | 15.1% | 15.1% to 15.2% | 15.2% | 2.0% | 2.0% to 2.0% |
| Rodríguez, Julio | 0.0% | 13.5% | 13.6% | 13.3% to 13.8% | 13.3% | 3.4% | 3.3% to 3.4% |
| Witt Jr., Bobby | 0.0% | 12.1% | 12.1% | 12.1% to 12.1% | 12.1% | 0.7% | 0.5% to 1.1% |
| Raley, Luke | 3.1% | 10.7% | 10.7% | 10.3% to 11.6% | 11.2% | 13.7% | 12.1% to 16.2% |
| Abrams, CJ | 0.2% | 5.0% | 4.5% | 4.1% to 5.0% | 4.1% | 1.2% | 1.2% to 1.3% |
| Caballero, José | 7.9% | 3.2% | 3.4% | 2.7% to 4.1% | 4.1% | 1.5% | 1.3% to 1.9% |
| Young, Jacob | 4.0% | 2.9% | 2.5% | 2.0% to 3.4% | 2.4% | 0.8% | 0.4% to 1.4% |
| Hamilton, David | 15.2% | 0.5% | 2.1% | 0.5% to 2.9% | 1.5% | 1.3% | 0.0% to 2.9% |
| Altuve, Jose | 3.5% | 1.9% | 1.8% | 1.6% to 1.9% | 1.9% | 5.8% | 3.2% to 8.8% |
| Heineman, Tyler | 11.5% | 1.4% | 1.5% | 1.3% to 2.3% | 2.3% | 1.2% | 1.2% to 1.3% |
| Fermin, Freddy | 5.7% | 1.6% | 1.5% | 1.4% to 1.6% | 1.4% | 7.7% | 6.8% to 8.7% |
| Basallo, Samuel | 0.8% | 1.1% | 1.1% | 1.0% to 1.2% | 1.0% | 1.0% | 1.0% to 1.0% |
| García Jr., Luis | 0.2% | 0.5% | 0.5% | 0.5% to 0.5% | 0.5% | 0.3% | 0.3% to 0.5% |
| Wells, Austin | 1.0% | 0.4% | 0.5% | 0.4% to 0.9% | 0.4% | 0.5% | 0.4% to 0.9% |
| Walls, Taylor | 11.5% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% | 0.0% to 0.0% |
| Friedl, TJ | 9.6% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 1.3% | 0.5% to 2.0% |
| Turang, Brice | 3.2% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% | 0.0% to 0.0% |
| Donovan, Brendan | 1.3% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.5% | 0.5% to 0.5% |
| Judge, Aaron | 0.0% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% | 0.0% to 0.0% |
| Bohm, Alec | 0.0% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% | 0.0% to 0.0% |
| Jeffers, Ryan | 0.0% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% | 0.0% to 0.0% |
| Wood, James | 0.0% | 0.0% | 0.0% | 0.0% to 0.0% | 0.0% | 0.0% | 0.0% to 0.0% |

### Does updating help? (verified)

| Check on the gate's real PAs | Entering-2026 inputs | Updated every 10 PAs |
|---|---|---|
| Swing PAs, actual minus model, runs per PA | +0.0031 (SE 0.0016) | +0.0025 (SE 0.0015) |
| Squared error of a swing PA's run value | 0.24864 | 0.24857 |
| Full credit: mean advised rate, all hitters | 2.1% | 2.2% |
| Own record: mean advised rate, all hitters | 0.9% | 0.9% |
| Rank correlation with real rates, 361 hitters with 200+ PAs: full credit | 0.304 | 0.340 |
| Same, own record | 0.324 | 0.361 |

- **Updating helps predictions a little.** The gain in squared error is 0.00007 (SE 0.00004), about 1.9 standard errors. It grows with the season: none in a hitter's first 100 PAs, 0.00016 (SE 0.00008) after 300. One PA's result is mostly luck, so any gain is small.
- **The advice is stable for most hitters.** Among the 361 regulars, the median gap between a hitter's highest and lowest rate is 0.2 points under full credit and 0.02 under own record.
- **Do not quote the higher correlation with hitters' season results (0.32 to 0.41) as better prediction.** The updated model has already seen part of the season it is compared with, so some of that rise is built in. The same caution applies to the rank correlations in the table. Squared error is the fair comparison, because each PA is scored by a model that had not seen it.
- **The bunt gain is still unconfirmed.** In PAs where full credit said bunt and the hitter bunted (211), the model claimed a gain of 0.036 runs over swinging. Those bunts did 0.031 worse than the model said (SE 0.027), which leaves a real gain of about 0.001 (SE about 0.027). That is compatible with no gain and with the claimed one. For own record (119 bunts), the gain left is 0.022 (SE 0.051).
- **Limits:** the lineup slot, the hitters behind him, the base-out mix and the defense's response use all of 2026. Each block is solved as if its inputs were permanent. For the 104 hitters new in 2026, the fixed speed is the first one published.

## Sensitivity (D252-D256; 42 hitters)

- **Memory of 200 or 300 PAs:** the advice hardly changes (mean rate 6.9% and 7.0%). On real third-base positions, 300 fits slightly better. Thomas chose 200 (D257).
- **Power and lineup:** small effects. With both, the mean rate of 16 stars who never bunt falls from 10.8% to 9.8%, all of it from power.
- **Weaker third-base reaction:** a hitter who changes his own bunting moves the third baseman only about a third as far as the model assumes. With that weaker reaction, the advice becomes all or nothing: 27 of 42 hitters hit the cap, and the median planning value falls from 0.33 to 0.03. **The planning value rests heavily on this assumption.**

## Limitations to state

1. **Stars who never bunt** (Turner, Buxton, J. Rodríguez, Witt) are told to bunt 12-15% of the time. Full credit gives them the success of real bunters, who may be better at it. Own record gives them 1-3%.
2. **Heavy real bunters** (Hamilton, Walls, Friedl) get about 0%. At their current reputation, a bunt roughly breaks even or worse, or the future cost outweighs it (D251).
3. **2026 is not an untouched test.** It was used to compare versions.
4. **The reaction to a hitter's own changes** is probably overstated in the short run (D252).
5. The defense's response at b_f above 0.1 rests on few PAs (2,299 in 2026).
6. Baserunning during a PA (steals, wild pitches) is left out (D243).
7. The cap is a modeling choice, not an estimate.

## What was built

- `src/buntrl/mdp.py`, `dp.py`, `pa_chain.py`, `bunt_model.py`, and `hitter_context.py` (power and lineup)
- **Main scripts:** `phase3_window200_fits.py`, `phase3_mdp_inputs.py`, `phase3_solve.py`, `phase3_validation.py`, `phase3_planning_value.py`, `phase3_version_compare.py`, `phase3_final_hitters.py`, `phase3_rolling_inputs.py`, `phase3_rolling_test.py`, `phase3_report_tables.py`

## Tests

`pytest -q` on 2026-12-04: **294 passed**, 0 failed (13 min). This includes Phase 4's environment and learner tests as they stood then.

## Open questions

1. The Phase 8 memory sweep needs new values for the window design.

Settled on 2026-12-04 (D261): the final test updates its inputs every 10 PAs, and its rates replace the 2023-2026 refit for the 30 hitters.
