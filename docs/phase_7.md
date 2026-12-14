# Phase 7 report: the playoff series

Decisions: D263-D265. Numbers come from `results/phase7/series.json`, `series.csv`, `series_by_pa.csv`, `postseason_fits.json` and `postseason_data.json`. Figures are `results/phase7/fig_*.png`.

## What this does and why

The season model assumes a hitter plays forever, discounted only slightly, so a bunt today keeps costing him for hundreds of plate appearances (PAs). A playoff series is short: about 7 games, or 28 PAs. This phase asks how the best bunting plan changes when the hitter knows the series ends.

- **Finite-horizon MDP:** the same states, actions and rewards as the season model, plus the number of PAs left. Backward induction works from the last PA to the first. On the last PA, the future is worth nothing, so the best choice is the myopic one: bunt only if it pays right now. One PA earlier, the plan can count that last PA's value, and so on back to PA 1. The result is exact.
- **Opponent memory (N):** the defense judges a hitter by his bunt share over his last N PAs. Thomas chose N = 5, 10, 25, 50 and 100 for the playoffs, and the season model's 200 is shown beside them. Each memory has its own refit of every piece that reacts to the belief: alignment, pitch mix, third-base depth and bunt safe rates.
- **How the belief is tracked:**
  - For N = 25 and up, the model uses the season model's shortcut: an update of 1/N per PA toward 1 (bunt) or 0 (swing), which approximates the last-N share.
  - For N = 5 and 10, it tracks the true window (D267). The state holds the last N choices themselves, so the belief is exactly the bunt count over N: 32 possible histories at N = 5 and 1,024 at N = 10.
- **Playoff data:** 12,682 postseason PAs from 2023-2026, but only 204 bunts. The pieces with enough data move from the regular season toward the postseason, and only as far as predicting each left-out postseason supports (Thomas, option A).
- **Plans compared, all scored in the same series:**
  - **optimal:** knows the series ends
  - **season plan:** the best plan if the series never ended (γ = 0.999), the season model's way of thinking
  - **myopic:** bunts whenever it pays right now
  - **never bunt**
- **Setup:** no discounting, no season bunt cap, and no bunt with third occupied. Each hitter starts with his real bunt share over his last N PAs at the end of the 2026 regular season. The same 30 hitters as in Phase 3. Main version: full credit, with own record beside it.

## What the playoff data support (verified, `postseason_fits.json`)

| Piece | Regular-season model | Moved toward the postseason | Real postseason |
|---|---|---|---|
| Strategic alignment share | 7.3% | 11.3% (+0.53 in log-odds, SE 0.03) | 11.7% |
| Alignment's reaction to b_f | refitted for each N | no change supported | |
| Pitch mix (Heart share) | 23.9% | no change supported | 23.4% |
| Run value of a swing PA (main version: also bunts, D265) | | −0.019 runs | −0.020 (SE 0.004) |

- **Alignment:** the same at every memory. Leaving out the 2023 postseason, the adjustment predicted it worse, by 55 units of log loss. It predicted 2024-2026 better (by 18, 42 and 87).
- **Bunt PAs in the postseason:** 0.026 runs (SE 0.025) below the regular season, about as much as swings. So the shift lowers both, and no choice changes (D265).

## Results (verified, 30 hitters, mean per hitter)

| Memory (PAs) | Full credit: bunts in 28 PAs, optimal | Season plan | Myopic | Optimal − myopic, runs per series | Optimal − season plan, runs per series | Own record: bunts, optimal |
|---|---|---|---|---|---|---|
| 5 (exact window) | 3.4 | 2.8 | 4.3 | 0.023 | 0.006 | 2.5 |
| 10 (exact window) | 2.9 | 2.2 | 4.4 | 0.038 | 0.009 | 1.9 |
| 25 | 4.4 | 2.9 | 6.0 | 0.020 | 0.009 | 2.1 |
| 50 | 5.6 | 3.4 | 7.4 | 0.018 | 0.018 | 3.0 |
| 100 | 6.9 | 3.4 | 8.6 | 0.013 | 0.032 | 3.8 |
| 200 (season) | 7.9 | 3.3 | 9.4 | 0.008 | 0.046 | 4.3 |

- **Knowing the series ends means bunting more** at every memory (verified). This is the same finding as Phase 3 seen from the other side: reputation is mostly a cost, and a series ends before much of it is paid.
- **From 10 PAs up, the longer the opponent remembers, the more the series plan bunts** (2.9, 4.4, 5.6, 6.9 and 7.9 bunts). With a 200-PA memory, most of a bunt's reputation cost falls after the series, so the plan bunts from PA 1 (25% at PA 1, 33% at PA 28; `fig_bunts_by_pa.png`).
- **5 PAs breaks that pattern:** 3.4 bunts, more than at 10 (verified). A likely reason (inferred): a 5-PA memory forgets a bunt completely after 5 PAs, so its cost is short even though each bunt moves the share by 0.2.
- **Short memories in the series:** with a 5- or 10-PA memory, the plan stays close to the season plan in the middle of the series and rises in the last 4 to 6 PAs. At PA 28 it bunts 23% (N = 5) and 26% (N = 10), against 10% and 8% for the season plan (`series_by_pa.csv`). It also bunts more than the season plan at PA 1.
- **The end-of-series effect** (optimal − season plan) is largest when memory is long: 0.046 runs per series at 200 PAs (largest single hitter 0.18), and 0.006 at 5.
- **Planning ahead is still worth something,** most of all when memory is short (0.023 runs per series at 5 PAs, 0.038 at 10, 0.008 at 200). A short-memory opponent punishes the next few PAs, and the plan sees that coming.
- **All these values are small.** Bunting optimally beats never bunting by 0.08 to 0.16 runs per series under full credit (mean over hitters, by memory), and by 0.04 to 0.07 under own record.
- **Sensitivity (verified, `series.json` → summary):** regular-season pieces only give nearly the same numbers (200 PAs: 8.3 bunts instead of 7.9). Lowering swings but not bunts ("swings_only") nearly doubles the bunting (200 PAs: 13.8), which is why D265 matters.

## Checks

- **Solver:** the plan's value equals following the plan, exactly (largest difference below 1e-9 runs for every hitter). `tests/test_series.py`: the last PA's plan is the myopic one; no threshold plan beats the optimum; a long discounted horizon reaches the season solver's answer; bunts never occur where they aren't allowed.
- **Reward shortcut:** rewards are exact at 11 belief values and filled in by spline. Largest error against the exact table: 1.5e-5 runs.
- **Exact window vs. the shortcut update (N = 5 and 10, `series.json` → `exact_vs_approximate`; the shortcut's numbers are kept in the `approx_*` columns of `series.csv`):**
  - **N = 5:** the shortcut was off. It gave 2.1 bunts per series under full credit; the exact solve gives 3.4. The shortcut's plan, played in the true window, loses 0.004 runs per series (largest 0.016) against the exact plan. Its own value estimate was 0.046 runs too low. Own record: 1.4 bunts, now 2.5.
  - **N = 10:** close. 2.6 bunts by the shortcut, 2.9 exact; 0.006 runs lost (largest 0.033). Own record: 1.4, now 1.9.
  - So the shortcut overstated the reputation cost at short memories, as the earlier simulation suggested. The true window forgets a bunt completely after N PAs, and the shortcut keeps a small trace of it.
- **Exact window solver** (`tests/test_series.py`): its value equals following its plan exactly, it beats every other plan tried, and it matches simulation of the true window.
- **Refits:** each memory's refit reran the five season fitting scripts unchanged. The season model's files and the 200-PA files were checked to be unchanged (MD5 hashes).

## Assumptions (Claude Code's; in `docs/doc.md` D264)

1. The 30 named hitters, as at the end of the 2026 regular season. Inputs come from the rolling test's last block, so a hitter's last 10 or fewer PAs are missing.
2. Base-out and game situations are drawn from each hitter's 2026 regular-season lineup-slot mix, not from the postseason.
3. The belief grid reaches 1.0 instead of 0.5, so short memories don't hit the top.
4. A hitter's real starting belief at each memory is his share over his last N regular-season PAs. Postseason PAs aren't counted (D075).

## Limitations to state

1. **Memories of 25 PAs and up use the shortcut update.** It was close at 10 PAs (above), and it should be closer as N grows, but it was not checked exactly beyond 10 (1,024 histories at 10; 2^25 at 25 is too many to solve).
2. **Few playoff bunts:** postseason data move the alignment and the run level only. The opponent's reaction to bunting is learned from the regular season, at each memory.
3. **Own record can exceed full credit** for hitters with a strong record of bunting for a hit (Donovan: 13.9 bunts at 200 PAs vs. 0.0; Friedl 13.0 vs. 0.2). Their own safe rate is above the full-credit level. With no cap and a short horizon, this shows up much more than in the season.
4. **No cap,** so some full-credit hitters bunt more than any real hitter does: Mangum 15.7 and Turner 15.2 of 28 PAs at 200-PA memory.
5. **All values are runs inside this model,** and results are associations, not proven effects.

## What was built

- `src/buntrl/series.py`: backward induction, exact evaluation of a plan, and the true-window simulation
- `tests/test_series.py`
- **Scripts:**
  - `phase7_postseason_data.py`: the D263 data check
  - `phase7_window_fits.py`: refits for each memory
  - `phase7_postseason_fits.py`: the playoff adjustments
  - `phase7_series.py`: solves the series for each hitter, memory and version
  - `phase7_figures.py`: the figures
- **Figures:**
  - `fig_bunts_by_pa.png`: chance of bunting at each PA, by memory
  - `fig_plan_raley.png` and `fig_plan_hamilton.png`: one hitter's plan by PAs remaining and the opponent's belief

## Status

Approved by Thomas (D267), with 5 and 10 PAs to be solved exactly. Done (D282): this report now gives the exact results. The Phase 8 scope was set in D268.

## Tests

`pytest -q` on 2026-12-05: **299 passed**, 0 failed (8.5 min), including the 5 new series tests. The Phase 4 Q-learning run was using the processor at the same time.
