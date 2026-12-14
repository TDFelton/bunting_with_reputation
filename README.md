# Bunting with Reputation: When Should a Hitter Bunt?

A reinforcement learning model of when an MLB hitter should bunt, when every bunt also builds a reputation that changes how
opponents defend and pitch to him. Each hitter gets his own Markov decision process (MDP) whose state holds the base-out
situation, the infield alignment and the opponent's belief about how often he bunts (his bunt share over his last 200
plate appearances). Rewards come from a pitch-by-pitch plate-appearance simulator fitted on 2023–2025 Statcast. Dynamic
programming gives each hitter's exact optimal policy, and tabular Q-learning is graded against it.

In this model a bunting reputation is mostly a cost. The optimal policy bunts less than a short-sighted one for 557 of 612
hitters, planning ahead is worth a median of 0.73 runs per 600 PAs, and in a 28-PA playoff series the optimal plan bunts
more. The full write-up is [`report/report.pdf`](report/report.pdf).

Originally a final project for DATA 448 (Reinforcement Learning), William & Mary, December 2026.

## What's in this repo

| Path | Contents |
|---|---|
| `src/buntrl/` | The library: settings (`config.py`), data loading, features, the PA simulator (`pa_chain.py`, `pitch_models.py`, `bunt_model.py`), opponent models, the MDP, DP (`dp.py`), the Q-learning environment and agents (`env.py`, `agents.py`) and the playoff series (`series.py`). |
| `scripts/`, `checks/` | Every script needed to go from raw data to the final model and its results. Each describes itself in its top docstring. `checks/` holds the Statcast download and the Phase 0 data checks the tables are built against. |
| `pipeline/` | Shell scripts that run everything in order (`run_all.sh`, or stages `01`–`07`). |
| `tests/` | Unit tests (`pytest`). Tests that need built data skip themselves when it is missing. |
| `report/` | The report (`report.pdf`), its LaTeX source and figures. |
| `docs/` | The phase reports (what each phase did, checked and found), the decision log (`decisions.md`, referenced as D-numbers in code comments) and the AI-use log. |

**No data is included.** The pipeline downloads every pitch from 2023–2026 from Baseball Savant (through
[pybaseball](https://github.com/jldbc/pybaseball)), Savant's leaderboards, attack zones and fielder positions, and the MLB
Stats API, then builds everything else from that. Scripts that were only exploratory checks or earlier model versions are
left out.

## Requirements

- Python 3.11 and the packages in `requirements.txt`. No GPU is needed.
- A few GB of free disk space for the downloads and the derived tables.
- Internet access for stage 1. Raw downloads are never overwritten, so a rerun skips them.

```bash
git clone https://github.com/TDFelton/bunting_with_reputation.git
cd bunting_with_reputation
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                                 # unit tests; data-dependent ones skip
```

## Running from scratch

Run from the repo root in a bash shell (Linux, macOS, WSL or Git Bash on Windows). Scripts find their files relative to
`src/buntrl/config.py`, so `data/`, `results/` and `logs/` are created in the repo root.

```bash
bash pipeline/run_all.sh                 # everything, in order
# or one stage at a time:
bash pipeline/01_data.sh                 # downloads, Phase 0 checks, PA / pitch / run-expectancy tables
bash pipeline/02_simulator.sh            # batter features and the PA simulator's pieces (fit 2023-2025)
bash pipeline/03_opponents.sh            # beliefs, opponent responses and bunt pieces, refitted on the 200-PA belief
bash pipeline/04_mdp.sh                  # rewards, exact policies, validation gate, rolling 2026 test
bash pipeline/05_qlearning.sh            # Q-learning for 30 hitters x 3 learners x 20 seeds
bash pipeline/06_playoffs.sh             # 28-PA playoff series at opponent memories of 5-100 PAs
bash pipeline/07_results.sh              # sensitivity, player table, speed x xwOBA map, report figures
```

Set `PYTHON=/path/to/python` to use a specific interpreter. Each step logs to `logs/<step>.log`. The reward builds
(stage 4), the Q-learning run (stage 5), the rolling test and the sensitivity runs take hours; they save as they go and
resume when the same command is rerun.

| Stage | Main scripts | Produces |
|---|---|---|
| 1. Data | `checks/step0_pull`, `phase1_pull_*`, `phase3_pull_positions`, `checks/check*`, `phase1_relabel_zones`, `phase1_tables`, `phase1_re288_checks` | Raw pulls in `data/`; `pa_table`, `pitch_table`, zones and the RE24 table |
| 2. Simulator | `phase1_features`, `phase1_bunt_histories`, `phase1_batter_shifts`, `phase1_shift_models`, `phase1_take_model`, `phase1_bip_model`, `phase1_bunt_*`, ... | Batter features and every simulator piece in `results/phase1/` |
| 3. Opponents | `phase2_test1_data`, `phase2_test1_window`, `phase2_test2_rows`, `phase3_bunt_skill`, `phase3_power_lineup`, `phase3_window200_fits` | Beliefs, the alignment model, the zone mix, third-base depth and P(safe) at the 200-PA memory (`results/phase3/w200/`) |
| 4. MDP | `phase3_mdp_inputs`, `phase3_solve`, `phase3_validation`, `phase3_planning_value`, `phase3_rolling_*` | Rewards and policies for all 612 hitters, the validation gate, planning values |
| 5. Q-learning | `phase4_q_learning`, `phase4_analysis` | Learning curves and losses against the exact optimum |
| 6. Playoffs | `phase7_window_fits`, `phase7_postseason_*`, `phase7_series`, `phase7_figures` | Series plans and bunt counts by memory |
| 7. Results | `phase8_*` | `results/final/`: figures, the player table, sensitivity |

**Naming.** `depth35_full_pl200_no3` is the final model ("full credit" in the report), and `depth35_skill_pl200_no3` is
"own record", reported beside it. Many scripts take `--version`; the default for Q-learning is the final model
(`config.PHASE4_VERSION`).

## Notes on reproducing

- **2023–2025 is for fitting, 2026 is for testing.** Every simulator piece is fitted on 2023–2025 with as-of batter features;
  the alignment response is the exception (fit through 2026 with a walk-forward check). 2026 was also used to compare
  model versions, so it is not a fully untouched test season.
- Baseball Savant occasionally revises Statcast data, so a fresh download may differ slightly from the one used here, and
  so may the numbers.
- When predicting a PA, the model uses only what was known before that PA started.
- **What differs from the original project code.** The final model was built step by step, and five spots read files that
  only earlier model versions made. In this copy they no longer need those files, and the model's numbers are unchanged:
  `phase3_power_lineup.py --fit` takes its hitter list and lineup slots from the batter records (checked: the same 612
  hitters and slots); `phase3_window200_fits.py` and `phase7_window_fits.py` skip their "unchanged" hash checks and a
  printout when the older files are missing; `phase3_bunt_safe_skill.py` and `phase3_corner_depth.py` skip a printed
  face check in the same case. `pipeline/_common.sh` creates the output folders first. Each change is marked
  "GitHub copy" in the code.
- **The run order was rebuilt** from which files each script reads and writes. Every script in it ran in the original
  project, but the pipeline as a whole has not yet been run end to end from an empty folder.

## Use of AI

Claude Code (Anthropic) wrote and tested much of the code and ran the data pulls and analyses at the author's direction;
the research question, modelling decisions and checking of results are the author's. Details are in
[`docs/ai_use_log.md`](docs/ai_use_log.md).
