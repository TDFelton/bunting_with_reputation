#!/bin/bash
# Stage 5: Q-learning (exact belief, belief in 10 ranges, no belief) for the 30 test hitters, seeds 0-19, graded against DP (Phase 4).
# The full run is 100 million PAs per run; rerun the same command to resume.
source "$(dirname "$0")/_common.sh"

run q_learning             scripts/phase4_q_learning.py
run q_analysis             scripts/phase4_analysis.py              # losses, learned / beats tests, wrong-model planners, figures
echo "STAGE 5 DONE"
