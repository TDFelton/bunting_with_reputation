#!/bin/bash
# Stage 3: the opponent beliefs and responses (Phase 2) and the bunt pieces of the final model, refitted on the 200-PA belief.
source "$(dirname "$0")/_common.sh"

run test1_data             scripts/phase2_test1_data.py            # exponential beliefs entering every PA
run test1_window           scripts/phase2_test1_window.py          # window beliefs: bunt share of the last N PAs
run test2_rows             scripts/phase2_test2_rows.py            # grounders and fair bunts, 2023-2026
run bunt_skill             scripts/phase3_bunt_skill.py            # each hitter's fair-bunt skill, shrunk to the league
run bunt_speed_slopes      scripts/phase3_bunt_speed_slopes.py     # P(safe) by speed
run midpoint_safe          scripts/phase3_bunt_situation_safe.py --sacrifice-level --midpoint   # safe levels the depth fit starts from
run power_lineup_fit       scripts/phase3_power_lineup.py --fit    # barrel rate in the ball-in-play model; lineup behind the hitter
run power_lineup_save      scripts/phase3_power_lineup.py --save
run window200_fits         scripts/phase3_window200_fits.py        # alignment, zone mix, 3B depth, P(safe), safe skill at 200 PAs
echo "STAGE 3 DONE"
