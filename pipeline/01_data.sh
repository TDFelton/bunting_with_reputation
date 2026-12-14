#!/bin/bash
# Stage 1: download the raw data and build the PA, pitch and run-expectancy tables (data/ -> data/derived/).
# Needs internet (Baseball Savant through pybaseball, MLB Stats API). Raw files are never overwritten, so a rerun skips them.
source "$(dirname "$0")/_common.sh"

run step0_pull             checks/step0_pull.py                    # Statcast pitches 2023-2026 (regular season + postseason)
run pull_schedule          scripts/phase1_pull_schedule.py         # MLB schedules and resumed-game plays (play order)
run pull_leaderboards      scripts/phase1_pull_leaderboards.py     # Savant xwOBA and sprint-speed leaderboards
run pull_attack_zones      scripts/phase1_pull_attack_zones.py     # Savant's attack-zone label for every pitch
run check3_positioning     checks/check3_positioning.py            # Savant positioning pages (Phase 0 check inputs)
run check1_bunts           checks/check1_bunts.py                  # bunt types and spellings
run check2_alignment       checks/check2_alignment.py              # alignment labels
run extra1_delta_run_exp   checks/extra1_delta_run_exp.py          # delta_run_exp checks
run relabel_zones          scripts/phase1_relabel_zones.py         # heights + 2023-25 zones on 2026's definition
run tables_pa              scripts/phase1_tables.py pa             # PA table (first pass, before MLB's bunt tags)
run tables_re              scripts/phase1_tables.py re             # RE24 / RE288 tables and PA run values
run pull_bunt_tags         scripts/phase1_pull_bunt_tags.py        # MLB's batted-ball tag for candidate bunts
run tables_pa_tagged       scripts/phase1_tables.py pa             # PA table again, now with the tags
run tables_re_tagged       scripts/phase1_tables.py re
run re288_checks           scripts/phase1_re288_checks.py          # Markov-chain RE288 (the pitch table checks against it)
run tables_pitch           scripts/phase1_tables.py pitch          # pitch table
run tables_order           scripts/phase1_tables.py order          # play order within each date
run pull_positions         scripts/phase3_pull_positions.py        # Savant fielder positions (third-base depth)
echo "STAGE 1 DONE"
