#!/bin/bash
# Every stage in order. Each stage can also be run on its own; raw downloads and finished reward builds are skipped on rerun.
set -e
D="$(dirname "$0")"
bash "$D/01_data.sh"
bash "$D/02_simulator.sh"
bash "$D/03_opponents.sh"
bash "$D/04_mdp.sh"
bash "$D/05_qlearning.sh"
bash "$D/06_playoffs.sh"
bash "$D/07_results.sh"
echo "ALL STAGES DONE"
