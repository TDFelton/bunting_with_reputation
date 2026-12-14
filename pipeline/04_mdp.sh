#!/bin/bash
# Stage 4: every hitter's MDP, the exact optimal policies (DP), the validation gate and the rolling 2026 test (Phase 3).
# depth35_full_pl200 is the final model ("full credit"); depth35_skill_pl200 is "own record", reported beside it. The _no3 versions
# are the same inputs with no bunt when third base is occupied. The reward builds take hours and resume with --resume.
source "$(dirname "$0")/_common.sh"
MAIN=depth35_full_pl200; OWN=depth35_skill_pl200

run mdp_inputs_main        scripts/phase3_mdp_inputs.py --version $MAIN --resume   # exact expected RE24 rewards, 612 hitters
run mdp_inputs_own         scripts/phase3_mdp_inputs.py --version $OWN --resume    # reuses the main version's swing rewards
run solve_main             scripts/phase3_solve.py --version ${MAIN}_no3            # policy + value iteration, baselines, cap
run solve_own              scripts/phase3_solve.py --version ${OWN}_no3
run validation             scripts/phase3_validation.py --version ${MAIN}_no3       # the environment validation gate on 2026
run planning_value         scripts/phase3_planning_value.py --version ${MAIN}_no3 --version ${OWN}_no3
run report_tables          scripts/phase3_report_tables.py --version ${MAIN}_no3
run rolling_inputs         scripts/phase3_rolling_inputs.py                         # inputs refreshed every 10 PAs of 2026
run rolling_test           scripts/phase3_rolling_test.py --part 0/1                # re-solve each block (resumable)
run rolling_summary        scripts/phase3_rolling_test.py --summary
echo "STAGE 4 DONE"
