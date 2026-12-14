#!/bin/bash
# Stage 2: the pitch-by-pitch PA simulator's pieces (Phase 1), all fitted on 2023-2025, plus batter features.
source "$(dirname "$0")/_common.sh"

run feature_options        scripts/phase1_feature_options.py       # inputs to the batter-feature settings
run features               scripts/phase1_features.py              # as-of sprint speed and xwOBA, shrunk; batter records
run bunt_histories         scripts/phase1_bunt_histories.py        # each batter's bunt-attempt history in play order
run base_out_by_slot       scripts/phase1_base_out_by_slot.py      # 2026 base-out mix by lineup slot (MDP transitions)
run bip_table              scripts/phase1_bip_table.py             # balls in play
run bunt_table             scripts/phase1_bunt_table.py            # bunt-attempt PAs
run pitch_models_cv        scripts/phase1_pitch_models_cv.py       # swing-away model choice; fixes the fitting data summary
run batter_shifts          scripts/phase1_batter_shifts.py         # per-batter swing shifts (similar-hitter prior)
run shift_models           scripts/phase1_shift_models.py          # swing / contact / foul models by zone and count
run take_model             scripts/phase1_take_model.py            # ball / called strike on takes
run shifts_2026            scripts/phase1_shifts_2026.py           # each hitter's shifts entering 2026
run bip_model              scripts/phase1_bip_model.py             # ball-in-play outcome model
run advancement            scripts/phase1_advancement.py           # runner advancement on balls in play
run bunt_outcomes          scripts/phase1_bunt_outcomes.py         # fair-bunt outcomes and advancement
run first_attempt_counts   scripts/phase1_first_attempt_counts.py  # counts at a bunt PA's first attempt
run bunt_pitch_models      scripts/phase1_bunt_pitch_models_situation.py   # bunt-pitch results by situation
run zone_mix               scripts/phase1_zone_mix.py              # beliefs at rho 0.03 (checked again in stage 3)
echo "STAGE 2 DONE"
