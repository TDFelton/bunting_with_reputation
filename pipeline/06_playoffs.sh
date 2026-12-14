#!/bin/bash
# Stage 6: the 28-PA playoff series by backward induction, at opponent memories of 5-100 PAs (Phase 7).
source "$(dirname "$0")/_common.sh"

run series_beliefs         scripts/phase7_window_fits.py --beliefs   # last-N-PA bunt shares for every memory
for N in 5 10 25 50 100; do
  run window_fits_$N       scripts/phase7_window_fits.py --window $N # opponent and bunt pieces refitted at memory N
done
run postseason_data        scripts/phase7_postseason_data.py       # what the postseason PAs can pin down
run postseason_fits        scripts/phase7_postseason_fits.py       # pieces moved toward postseason play
run series                 scripts/phase7_series.py                # solve and score the series plans
run series_fig_raley       scripts/phase7_figures.py --batter 670042   # Luke Raley
run series_fig_hamilton    scripts/phase7_figures.py --batter 666152   # David Hamilton
echo "STAGE 6 DONE"
