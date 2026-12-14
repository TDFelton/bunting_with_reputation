#!/bin/bash
# Stage 7: sensitivity, the player table, the speed x xwOBA map and every report figure (Phase 8). Writes results/final/.
source "$(dirname "$0")/_common.sh"

run zone_calibration       scripts/phase8_zone_calibration.py      # zone model calibration, 2023-25 and 2026
run series_real_bunts      scripts/phase8_series_real_bunts.py     # most bunts by one batter in a real postseason series
run sensitivity            scripts/phase8_sensitivity.py --part 0/1   # bunt value cuts and gamma 0.995 (resumable)
run sensitivity_summary    scripts/phase8_sensitivity.py --summary
run map                    scripts/phase8_map.py                   # made-up hitters on a speed x xwOBA grid
run heart_shift            scripts/phase8_heart_shift.py           # does the 2026 heart-share gap change the advice?
run players                scripts/phase8_players.py               # player table and H1
run figures                scripts/phase8_figures.py               # results/final/fig_*.png and figures.md
echo "STAGE 7 DONE"
