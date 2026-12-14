# Phase 8 report: sensitivity, player-level results and figures

Scope: D268 (Thomas). Analysis choices: D283. Numbers come from `results/phase8/sensitivity.json`, `sensitivity.csv`, `player_table.csv`, `h1.json`, `map.csv` and `map.json`. Figures are in `results/final/`, listed in `results/final/figures.md`.

## What this does and why

Phase 3 gave each of the 612 hitters a bunting plan in the final model (`depth35_full_pl200_no3`, "full credit", with "own record" beside it). This phase asks four things about those plans. A fifth item makes the figures.

1. **Does the advice survive if bunts are worth less than the model thinks?** Hitters choose when to bunt, so the bunts the model learned from were probably picked for good spots. The model may then overrate a bunt. The check takes a fixed number of runs off every bunt (0.01, 0.02 and 0.035 runs) and solves every hitter again.
2. **Who gains from planning?** The **planning value** is how much better the optimal plan does than the **myopic rule**, which bunts whenever a bunt pays more than a swing in this PA and ignores reputation. It is measured in runs per 600 PAs (about one full season), with both plans held under the season bunt cap. **H1** (from PLAN.md, a hypothesis to test, not a claim) says planning matters only for fast hitters with a low xwOBA (expected weighted on-base average, Statcast's measure of contact quality).
3. **A map:** the advice for made-up hitters on a grid of sprint speed and xwOBA, so the pattern can be seen without any one player's quirks.
4. **The discount factor:** γ = 0.995 in place of 0.999. γ sets how much the plan cares about later PAs; 0.995 is a shorter horizon (a PA about 200 PAs ahead counts about a third as much as now).
5. **Figures** for Thomas to choose from.

Nothing is refitted. Every check re-solves the saved MDPs from Phase 3 with one input changed. A re-solve of the approved model by the same code matches the saved Phase 3 rates exactly (largest difference 0.0, `sensitivity.json`; verified).

## 1. Bunt values cut (verified, `sensitivity.json`, all 612 hitters)

| Scenario | Full credit: mean rate | Hitters who bunt at all | Over 5% | Cap binds | Median planning value | Own record: mean rate | Own: bunt at all | Own: median planning value |
|---|---|---|---|---|---|---|---|---|
| Approved model | 2.11% | 366 | 81 | 16 | 0.73 | 0.86% | 336 | 0.095 |
| Bunts −0.01 runs | 1.11% | 272 | 37 | 5 | 0.37 | 0.51% | 250 | 0.065 |
| Bunts −0.02 runs | 0.58% | 197 | 16 | 0 | 0.13 | 0.30% | 171 | 0.036 |
| Bunts −0.035 runs | 0.18% | 95 | 4 | 0 | 0.00 | 0.13% | 93 | 0.000 |
| γ = 0.995 | 3.39% | 457 | 166 | 54 | 0.36 | 1.29% | 421 | 0.036 |

Rates are long-run bunt rates (the share of PAs with a bunt once the belief has settled), from the hitter's belief entering 2026.

- **The advice is sensitive to the bunt's value** (verified). A cut of 0.01 runs per bunt halves the mean rate under full credit; 0.035 runs leaves 4 hitters above 5%. For scale: for the three hitters in `fig_bunt_edge_vs_belief.png`, a bunt's best edge over a swing is about 0.03 to 0.09 runs, at a low belief. So cuts of this size are not small next to the edge.
- **The order of hitters holds up better than the level** (verified, `h1.json` → `rank_stability`). The rank correlation between each hitter's cut rate and his approved rate (all 612) is 0.92, 0.83 and 0.60 for the three cuts under full credit (own record 0.92, 0.79, 0.59). Of the 95 hitters still advised to bunt at the largest cut, 76% were in the approved model's top 100.
- **The planning value shrinks with the cut and reaches 0 (median) at 0.035.** When bunting stops paying now, there is nothing to plan around.

## 2. γ = 0.995 (verified)

- **A shorter horizon means more bunting:** full-credit mean rate 3.4% vs. 2.1%; 166 hitters over 5% vs. 81; the cap binds for 54 vs. 16. Own record: 1.3% vs. 0.9%.
- This is the Phase 3 finding again: reputation is mostly a cost, so a plan that looks less far ahead pays less of it.
- The order of hitters barely changes (rank correlation 0.95 full, 0.94 own; `rank_stability`).
- **Planning value at γ = 0.995 is smaller** (median 0.36 vs. 0.73 full; 0.036 vs. 0.095 own), for the same reason.
- Values here are per 600 PAs at each γ, (1 − γ) × value × 600, so the two rows are on the same scale.

## 3. Player table and H1 (verified, `player_table.csv`, `h1.json`)

The player table has one row per hitter (612): real 2026 rate and PAs, advised rate entering 2026 and the rolling-test average, free (uncapped) rate, whether the cap binds, gain over never bunting, planning value, and the advised rate under every sensitivity scenario. Both versions.

**Advised vs. real rates** (361 hitters with 200+ PAs in 2026; `h1.json` → `advised_vs_real_spearman_200pa`): rank correlation 0.30 (full credit) and 0.32 (own record). The model's advice and real behaviour line up only loosely. The stated Phase 3 limitations show here: fast stars who never bunt get high advised rates, and heavy real bunters get low ones (`fig_rates_vs_real.png`).

**H1: is the planning value meaningful only for fast, low-xwOBA hitters?** "Meaningful" = at least 0.5 runs per 600 PAs (Claude Code's threshold, about a twentieth of a win; D283). Hitters are split at the median speed (27.6 ft/s) and median xwOBA (0.299) of the 612.

| Group (full credit) | Hitters | Median planning value | Share meaningful |
|---|---|---|---|
| Fast, low xwOBA | 175 | 1.16 | 75% |
| Fast, high xwOBA | 131 | 0.79 | 67% |
| Slow, low xwOBA | 131 | 0.89 | 76% |
| Slow, high xwOBA | 175 | 0.28 | 33% |

- **H1 is not supported in this model** (verified). Under full credit, 377 hitters have a meaningful planning value and 246 of them are outside the fast, low-xwOBA group. Slow hitters with a low xwOBA do about as well as fast ones.
- **What drives it is mainly a low xwOBA.** Regression of planning value on speed, xwOBA and their product (HC3 standard errors, xwOBA per 0.100): xwOBA −0.90 (SE 0.09), speed +0.09 per ft/s (SE 0.02), product +0.09 (SE 0.07); R² 0.20. A worse hitter loses less by giving up a swing, so bunting is in play more often and there is more to plan.
- **Hitters with 200+ PAs in 2026** (361; split at 27.5 ft/s and 0.310): same pattern, 205 meaningful, 122 outside fast-low.
- **Own record:** planning values are small everywhere (median 0.095). Only 22 hitters reach 0.5, 15 of them outside fast-low. H1 can't be told apart from "planning is worth little" in this version.

## 4. Speed × xwOBA map (verified, `map.csv`)

56 made-up hitters: speeds 25 to 31 ft/s, xwOBA 0.26 to 0.40. How each is built (D283): swing results from the similar-hitters prior at his speed and xwOBA, the league's bunt skill, barrel rate from the 612 hitters' line on xwOBA, lineup slot 6, the league's mix of batter and pitcher hands, and a starting belief at the league bunt rate.

- **Full credit:**
  - **Speed decides the rate.** At 31 ft/s every xwOBA bunts 12–16% of PAs. At 28 ft/s the rate is at most 2%; at 25 ft/s, about 0.
  - **xwOBA matters at 29–30 ft/s**, where the rate falls from 14.9% (0.28) to 0.5% (0.40).
  - **Planning value is highest at middle speeds with a low xwOBA** (largest 1.87 runs per 600 PAs, at 27 ft/s and 0.26; 1.83 at 28 ft/s and 0.28). At 31 ft/s it is 0.03–0.09, and at 25 ft/s at most 0.32. A likely reason (inferred): the fastest hitters bunt heavily under either plan, and the slowest rarely bunt, so the plan matters most in between.
- **Own record:** rates of 3% or less everywhere (largest 2.8%), and planning value at most 0.51. Own record's made-up hitters have a safe-bunt skill of 0, the league level. Real hitters with a good record of bunting for hits get higher own-record rates (Phase 3).
- The cap doesn't bind for any map hitter.

## 5. Figures (`results/final/`, 23 PNGs; index in `results/final/figures.md`)

New in this phase (written by `scripts/phase8_figures.py`):

| Figure | Shows |
|---|---|
| `fig_rates_vs_real.png` | Advised vs. real 2026 rate, 361 regulars, both versions |
| `fig_rates_by_speed.png` | Mean advised and real rate by speed band |
| `fig_planning_value_hist.png` | Distribution of the planning value |
| `fig_h1_groups.png` | H1: share with a meaningful planning value, by group |
| `fig_map_rate.png`, `fig_map_planning_value.png` | The speed × xwOBA map |
| `fig_sensitivity_bunt_cut.png`, `fig_sensitivity_gamma.png`, `fig_sensitivity_30_hitters.png` | Sections 1 and 2 |
| `fig_30_hitters.png`, `fig_rolling_gain.png` | Rolling 2026 test (Phase 3, D261–D262) |
| `fig_opponent_responses.png` | Alignment and heart-zone share by belief, model vs. real 2026; third-base depth curve |
| `fig_bunt_edge_vs_belief.png` | A bunt's immediate edge over a swing as the belief rises (Raley, Hamilton, Turner) |
| `fig_policy_raley.png` | Where the optimal plan and the myopic rule bunt, by base-out state and belief |
| `fig_validation.png` | Phase 3 validation: swing values per hitter; simulated vs. real belief paths |
| `fig_series_bunts.png` | Playoff bunts per series by memory and plan (exact 5 and 10, D282) |

Copied unchanged: Phase 7's `fig_bunts_by_pa.png`, `fig_plan_raley.png` and `fig_plan_hamilton.png`, and Phase 4's four final-model figures.

Two things the figures show that the tables don't (verified from the inputs they plot):
- **Raley's plan** (`fig_policy_raley.png`, beliefs up to 30%; the cap doesn't bind for him): the optimal plan never bunts where the myopic rule doesn't. It bunts in a subset of the myopic rule's spots (bases empty with 0 outs only up to b_f ≈ 11%, against 26% for myopic; runner on second or first and second with 0 outs at any belief). Planning here means bunting less.
- **The belief's effect on the bunt's edge** (`fig_bunt_edge_vs_belief.png`) is steepest at the lowest beliefs, with the largest drop in the first 1–2 points of b_f.

## Checks

- **Re-solve matches Phase 3:** 0.0 largest rate difference, both versions (verified).
- **H1 split robustness:** the same answer on the 361 regulars as on all 612 (verified).
- **Figures:** each was rendered and looked at; label overlaps, a cut-off axis label and a misleading policy-map legend were fixed before this report.

## Assumptions (Claude Code's; `docs/doc.md` D283)

1. A bunt cut is the same number of runs in every state where a bunt is allowed. Real selection bias may be larger in some spots than others.
2. "Meaningful" planning value = 0.5 runs per 600 PAs. This is a judgement call; the groups' medians are given too, so the conclusion doesn't rest on the threshold alone.
3. H1 groups split at the medians of the hitters analysed.
4. Map hitters: see section 4. Lineup slot 6 and a league-rate starting belief are fixed for all of them.
5. γ = 0.995 keeps the same season cap, applied to the discounted rate at that γ.

## Limitations to state

1. All results are inside this model. Relationships with speed and xwOBA are associations in the model's advice, not effects measured on real players.
2. The sensitivity cuts are not estimates of the bias, only a range. The data can't say how large the selection effect is.
3. The Phase 3 limitations carry over (stars who never bunt get high advised rates; heavy real bunters get low ones; 2026 was used to compare versions).

## What was built

- `scripts/phase8_sensitivity.py`, `scripts/phase8_players.py`, `scripts/phase8_map.py`, `scripts/phase8_figures.py`
- `config.py`: Phase 8 block (`PHASE8_BUNT_CUTS`, `MAP_SPEEDS`, `MAP_XWOBAS`, `MAP_SLOT`, `PLANNING_MEANINGFUL`, `FINAL_RESULTS_DIR`)
- Phase 7 was updated with the exact 5- and 10-PA results (D282; `reports/phase_7.md`)

## Open questions for Thomas

1. **Which figures go in the report.** All 23 are in `results/final/`. Any can be redrawn with other hitters, labels or ranges.
2. **The 0.5-run threshold for H1.** Keep it, or name another; the script reruns in seconds.

## Tests

`pytest -q` on 2026-12-05: **301 passed**, 0 failed (7.8 min). This run includes the two new exact-window series tests. `tests/test_phase8.py` (rank stability) was written while it ran and passed on its own (1 passed), so 302 tests in all.

## Figure appendix (D284, added 2026-12-10)

Phase 8 approved by Thomas. Twenty of the figures, with captions, are in `overleaf/main.tex` (upload `overleaf.zip` to Overleaf as a new project). Built by `scripts/make_overleaf.py`.
