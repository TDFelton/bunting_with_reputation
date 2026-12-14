"""Project parameters. Every number the code uses lives here (CLAUDE.md, "Coding standards").

Each block cites where its values were set. Choices marked ASK in docs/PLAN.md are added
only after Thomas decides them.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"              # raw Statcast pulls; read-only once written
DERIVED_DIR = DATA_DIR / "derived"    # rebuilt by scripts, never edited by hand
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
RAW_STATCAST_FILE = "statcast_{season}.parquet"   # one file per season, in DATA_DIR
PHASE0_RESULTS_DIR = RESULTS_DIR / "phase0"
# A cache of our own, so pulls never reuse day files cached months ago by another project.
PYBASEBALL_CACHE_DIR = Path.home() / ".pybaseball" / "cache_buntrl"

# --- Data scope (CLAUDE.md "Statcast rules"; docs/data_checks_brief.md) -----------------
SEASONS = (2023, 2024, 2025, 2026)
PULL_START_MMDD = "03-01"             # brief Step 0: statcast(f"{y}-03-01", f"{y}-11-30")
PULL_END_MMDD = "11-30"
REGULAR_SEASON_TYPES = ("R",)
POSTSEASON_TYPES = ("F", "D", "L", "W")   # wild card, division series, LCS, World Series
DROPPED_GAME_TYPES = ("S", "E")           # spring training, exhibition
STATCAST_NULL_STRINGS = ("null", "")      # how raw Savant CSVs write missing values

# --- Phase 0 reference totals (docs/data_checks_brief.md, with its cited sources) --------
CHECK_TOLERANCE = 0.01                # flag gaps larger than about 1%
EXPECTED_REGULAR_SEASON_GAMES = 2430  # 30 teams x 162 / 2; a few fewer if games were canceled
BREF_REGULAR_SEASON_PA = {2023: 184_104, 2024: 182_449, 2025: 182_926, 2026: 183_849}
BREF_SACRIFICE_HITS = {2023: 429, 2024: 452, 2025: 560, 2026: 682}
PITCHES_PER_PA_APPROX = 3.9           # brief: regular-season pitches ~ PAs x 3.9
# `events` values that end a Statcast PA without a plate appearance. In 2023-2026 regular
# seasons the only one is truncated_pa (no caught_stealing_* or pickoff_* values occur);
# excluding it reproduces the B-Ref PA totals exactly (results/phase0/step0_validation.json).
NON_PA_EVENTS = ("truncated_pa",)

# --- Bunt definitions (verified in 2023-2026 pulls; brief Check 1) -----------------------
# Pitch `description` values for a bunt that is not put in play. These are the only
# descriptions containing "bunt" in 2023-2026 (bunt_foul_tip = MLB pitch code "O").
BUNT_STRIKE_DESCRIPTIONS = ("foul_bunt", "missed_bunt", "bunt_foul_tip")
IN_PLAY_DESCRIPTIONS = ("hit_into_play",)
# A fair bunt is only identifiable from the final `des` text. The only words containing
# "bunt" there are "bunt" and "bunts" (no player names), so a whole-word match is safe.
BUNT_DES_REGEX = r"\bbunts?\b"
STRIKEOUT_EVENTS = ("strikeout", "strikeout_double_play")
SAC_BUNT_EVENTS = ("sac_bunt", "sac_bunt_double_play")
HIT_EVENTS = ("single", "double", "triple", "home_run")

# Check 1e outside cross-checks (brief, with its cited sources)
FANGRAPHS_2025_BUNT_SHARE = 0.007     # bunts in play + bunt strikeouts, share of 2025 PAs
FANGRAPHS_2026_BUNTS = 640            # same count, 2026 "through about June 7"
FANGRAPHS_2026_THROUGH = "2026-06-07"
HAMILTON_NAME = ("hamilton", "david") # MLB.com: 6 bunt hits in 2026 through May 4 (Brewers)
HAMILTON_BUNT_HITS = 6
HAMILTON_THROUGH = "2026-05-04"
TOP_N_BUNTERS = 15
BUNT_LIKE_QUANTILE = 0.95             # Check 1f: "bunt-like" = EV and distance at or below this
                                      # quantile of known (des) bunts in play

# --- ABS overturn examples (brief Check 4, with its cited sources) -----------------------
# A: MLB.com, Apr 17, 2026: TB at CWS, top 9th, 1 out, bases loaded, 3-2, Fraley vs. Sims;
#    ball four overturned to strike three on Edgar Quero's challenge.
ABS_EXAMPLE_A = dict(date_from="2026-04-15", date_to="2026-04-17", inning=9, inning_topbot="Top",
                     outs_when_up=1, balls=3, strikes=2, pitcher_name="Sims", batter_name="Fraley")
# B: Savant ABS docs: 1-2 pitch, De Jesus to Tatis Jr., called ball, overturned to strike three.
ABS_EXAMPLE_B = dict(pitcher_name="De Jesus", batter_name="Tatis", balls=1, strikes=2)
ABS_COLUMN_PATTERN = r"abs|chal|overturn"

# --- PLAN Phase 0 extra checks ------------------------------------------------------------
RE_TABLE_SEASON = 2026
RE_TABLE_MAX_INNING = 8               # run expectancy from innings 1-8 only: later innings can end
                                      # early (walk-offs) and extras start with a runner on 2nd
PA_RV_SAMPLE_SIZE = 20                # PAs shown individually in the summed-delta_run_exp check
LINEUP_SLOTS = 9
LEADERBOARD_LOW_MIN = 1               # "min" used to see how many batters a leaderboard can return

# --- Alignment labels (brief Check 2; MLB glossary, https://www.mlb.com/glossary/statcast/shifts)
IF_ALIGNMENT_COL = "if_fielding_alignment"
OF_ALIGNMENT_COL = "of_fielding_alignment"
GLOSSARY_2023_SHADE_PCT = 22          # "teams shaded on about 22% of PAs" in 2023
GLOSSARY_2023_STRATEGIC_MIN_PCT = 8   # strategic infield alignments on "over 8%" in 2023

# --- Phase 1: Savant attack zones (ASK A4, decided 2026-10-28: Savant's own per-pitch labels)
PHASE1_RESULTS_DIR = RESULTS_DIR / "phase1"
SAVANT_ROOT_URL = "https://baseballsavant.mlb.com"
RAW_ATTACK_ZONE_FILE = "savant_attack_zones_{season}.parquet"   # one file per season, in DATA_DIR
# Sub-zone codes of Savant search's "Attack Zones" filter (hfNewZones), by zone. Read from the
# search page's code (statcast-search-new build e61ee4c0, fetched 2026-10-28) and its legend
# image /site-core/images/attack-zone.png: "1-9 Heart, 11-19 Shadow, 21-29 Chase, 31-39 Waste".
# 15, 25 and 35 don't exist: they would be the middle of a ring.
ATTACK_ZONE_CODES = {
    "Heart": (1, 2, 3, 4, 5, 6, 7, 8, 9),
    "Shadow": (11, 12, 13, 14, 16, 17, 18, 19),
    "Chase": (21, 22, 23, 24, 26, 27, 28, 29),
    "Waste": (31, 32, 33, 34, 36, 37, 38, 39),
}
ZONE_NAME = {"Heart": "Heart", "Shadow": "Fringe", "Chase": "Chase", "Waste": "Waste"}  # ours, by Savant's
SAVANT_GAME_TYPES = ("R", "PO")       # hfGT: regular season and every postseason round
ATTACK_ZONE_WINDOW_DAYS = 7           # days per request; a window is split if it comes back incomplete
ATTACK_ZONE_MIN_COVERAGE = 0.999      # share of located pitches that must get a label, else split
# Savant occasionally answers with something that isn't a CSV: the first full run failed on its
# 10th request, and the same request worked when re-sent (2026-10-28). So retry before giving up.
SAVANT_MAX_TRIES = 4
SAVANT_RETRY_WAIT_S = 30              # seconds before the first retry; doubles after each failure
# Requests sent at once in the full pull (Thomas asked to parallelize, 2026-10-28). Phase 0's
# pybaseball pull used up to 24 threads on day-sized requests; these are week-sized, so fewer.
SAVANT_WORKERS = 4
# (connect, read) timeouts in seconds. pybaseball sends requests with no timeout, and the parallel
# run froze for an hour on 4 connections Savant never answered (2026-10-28). The read timeout is
# the longest gap between bytes, not the total time; normal week-sized requests take 6-30 s.
SAVANT_TIMEOUT_S = (30, 120)
ATTACK_ZONE_SAMPLE_DATES = ("2025-06-15", "2026-06-14")   # full slates (15 and 14 games)
# Tango, "Paradigm Shift in Swing/Take evaluations" (tangotiger.com, 2026): a pitch's location is
# the % of the way from the zone's center (0) to its border (100). Heart 0-66.67, Shadow
# 66.67-133.33, Chase 133.33-200, Waste beyond. Used only to check Savant's labels are these zones.
ATTACK_ZONE_PCT_BOUNDS = (200 / 3, 400 / 3, 200.0)
PLATE_WIDTH_IN = 17.0                 # official rules: home plate is 17 inches wide
BALL_DIAMETER_IN = 2.9                # Tango (same post): "a baseball is 2.9 inches in diameter"

# --- Phase 1.1: PA table (PLAN 1.1) ------------------------------------------------------
PA_TABLE_FILE = DERIVED_DIR / "pa_table.parquet"   # one row per PA, 2023-2026, all kept game types
# ASK A5 (decided 2026-10-28): the alignment f is binary, from the PA's first pitch.
ALIGNMENT_STRATEGIC_LABELS = ("Strategic",)
ALIGNMENT_NORMAL_LABELS = ("Standard", "Infield shade")
FANGRAPHS_SHARE_SEASON = 2025                     # the season FANGRAPHS_2025_BUNT_SHARE describes

# --- Phase 1.1b: run-expectancy tables (ASK A8, decided 2026-10-28) ------------------------
# Built from these regular seasons, innings <= RE_TABLE_MAX_INNING; they value every PA and pitch.
RE_BUILD_SEASONS = (2023, 2024, 2025)
MAX_BALLS, MAX_STRIKES = 3, 2                     # the count before a pitch: 4 x 3 = 12 counts
RE24_TABLE_FILE = PHASE1_RESULTS_DIR / "re24_table.csv"
RE288_TABLE_FILE = PHASE1_RESULTS_DIR / "re288_table.csv"
RE_BOOTSTRAP_REPS = 500                           # replicates when resampling half-innings
# Official league runs, regular season. Baseball-Reference's Year-By-Year Batting Totals
# (https://www.baseball-reference.com/leagues/majors/bat.shtml, read 2026-11-02). MLB StatsAPI's
# team hitting totals give the same four numbers.
OFFICIAL_RUNS = {2023: 22_432, 2024: 21_343, 2025: 21_614, 2026: 21_769}
# Bat speed (mph) below which an in-play swing is treated as a bunt, in the A4 check. Known fair bunts
# have a median near 9 mph and a 95th percentile near 20; other in-play balls have a 5th percentile near 60.
BUNT_BAT_SPEED_MAX = 30.0
BUNT_BAT_SPEED_SENSITIVITY = (25.0, 30.0, 40.0)
A4_STATSAPI_SAMPLE = 6                            # flagged plays looked up in MLB's game feed
A4_CANDIDATE_LAUNCH_SPEED_MAX = 50.0              # mph; about the 95th percentile of known bunts is 48-49 (Check 1f)
# A4 (a), decided 2026-11-02: MLB's own batted-ball tag for the games holding candidate plays.
MLB_PLAY_BY_PLAY_URL = "https://statsapi.mlb.com/api/v1/game/{game_pk}/playByPlay"
RAW_MLB_TAGS_FILE = "mlb_batted_ball_tags.parquet"   # in DATA_DIR; every ball in play in those games
MLB_BUNT_TRAJECTORY_PREFIX = "bunt"               # seen: bunt_grounder. Any others are listed by the script
MLB_WORKERS = 4                                   # requests at a time
# Plate depths (feet from the back tip of home plate, brief Check 5): where a location is measured.
FRONT_OF_PLATE_Y_FT = 17 / 12                     # through 2025
MID_PLATE_Y_FT = 8.5 / 12                         # 2026, for the ABS zone
# Re-labeling 2023-2025 pitches the 2026 way (Thomas, 2026-11-02). 2026's zones are these shares of a
# batter's height (brief Check 5). The ratio is exact for all 662 batters in the 2026 pull.
ABS_TOP_SHARE, ABS_BOTTOM_SHARE = 0.535, 0.27
MLB_PEOPLE_URL = "https://statsapi.mlb.com/api/v1/people?personIds={ids}"
MLB_PEOPLE_BATCH = 100                            # player ids per request
RAW_MLB_HEIGHTS_FILE = "mlb_player_heights.parquet"   # in DATA_DIR
PITCH_ZONES_FILE = DERIVED_DIR / "pitch_zones.parquet"   # the zone every later step uses

# --- Phase 1.1c: the pitch table (PLAN 1.1) ----------------------------------------------
PITCH_TABLE_FILE = DERIVED_DIR / "pitch_table.parquet"
# Every `description` in 2023-2026: (result, the batter's action). A hit_into_play becomes fair_bunt
# when the PA's bunt class says its final pitch was a fair bunt.
# foul_tip and bunt_foul_tip count as a strike at any count, unlike a foul, so foul_tip maps to a whiff.
PITCH_RESULT_MAP = {
    "ball": ("ball", "take"), "blocked_ball": ("ball", "take"), "pitchout": ("ball", "take"),
    "automatic_ball": ("ball", "none"),                  # pitch clock: no pitch thrown, no location
    "called_strike": ("called_strike", "take"),
    "automatic_strike": ("called_strike", "none"),       # pitch clock: no pitch thrown, no location
    "hit_by_pitch": ("hit_by_pitch", "take"),
    "swinging_strike": ("whiff", "swing"), "swinging_strike_blocked": ("whiff", "swing"),
    "swinging_pitchout": ("whiff", "swing"), "foul_tip": ("whiff", "swing"),
    "foul": ("foul", "swing"),
    "hit_into_play": ("in_play", "swing"),
    "foul_bunt": ("foul_bunt", "bunt"), "bunt_foul_tip": ("foul_bunt", "bunt"), "missed_bunt": ("missed_bunt", "bunt"),
}
# League swing rates by attack zone, 2019 (FanGraphs, "Where Mike Trout Stands Out Most," Apr 23, 2020).
FANGRAPHS_2019_SWING_RATES = {"Heart": 0.73, "Shadow": 0.53, "Chase": 0.24, "Waste": 0.07}
ROOKIE_CHECK_PA_BANDS = (0, 50, 100, 150, 300, 100_000)   # career PAs before this PA, in the rookie check
# Leakage check only (scripts/phase1_leakage_check.py): a plain shrinkage toward the league, as if each
# batter had this many extra league-average PAs, so early-season values aren't pure noise. An illustration,
# not the A1b rule, which fits its own prior.
LEAK_CHECK_PRIOR_PAS = 200
LEAK_CHECK_SMALL_SAMPLE_PAS = 150                 # batters under this many season PAs are shown separately
# Published matrices for comparison, 0 / 1 / 2 outs. Ben Clemens, "The Run Expectancy Matrix, Reloaded
# for the 2020s," FanGraphs, May 29, 2025: play-by-play logs, innings 1-8, averages of what happened.
# https://blogs.fangraphs.com/the-run-expectancy-matrix-reloaded-for-the-2020s/
FANGRAPHS_RE24 = {
    "2023": {"___": (.52, .28, .11), "1__": (.91, .55, .24), "_2_": (1.18, .73, .32), "__3": (1.45, 1.00, .37),
             "12_": (1.50, .96, .49), "1_3": (1.84, 1.21, .54), "_23": (1.95, 1.40, .54), "123": (2.29, 1.64, .81)},
    "2024": {"___": (.49, .27, .10), "1__": (.89, .53, .23), "_2_": (1.12, .69, .35), "__3": (1.40, .96, .36),
             "12_": (1.49, .93, .45), "1_3": (1.91, 1.22, .51), "_23": (2.03, 1.41, .60), "123": (2.32, 1.61, .82)},
    "2021-24": {"___": (.50, .27, .10), "1__": (.90, .54, .23), "_2_": (1.14, .71, .33), "__3": (1.37, .98, .38),
                "12_": (1.51, .94, .46), "1_3": (1.82, 1.19, .51), "_23": (2.04, 1.41, .57), "123": (2.38, 1.63, .82)},
    "2015-19": {"___": (.51, .28, .11), "1__": (.91, .54, .23), "_2_": (1.16, .71, .33), "__3": (1.41, .99, .38),
                "12_": (1.51, .95, .45), "1_3": (1.78, 1.21, .50), "_23": (2.02, 1.42, .59), "123": (2.29, 1.61, .79)},
}

# --- Phase 1.2: batter features (PLAN 1.2; docs/doc.md D049, D054-D056, D061, D064) -------
RAW_XWOBA_BOARD_FILE = "savant_xwoba_{season}.parquet"          # in DATA_DIR, never overwritten
RAW_SPEED_BOARD_FILE = "savant_sprint_speed_{season}.parquet"   # in DATA_DIR, never overwritten
BOARD_SEASONS = (2022,) + SEASONS     # 2022 is 2023's prior season, for xwOBA and speed only (D061)
ROOKIE_FLAG_CAREER_PAS = 150          # the flag stays on until this many career PAs (D064)
BATTER_FEATURES_FILE = DERIVED_DIR / "batter_features.parquet"      # one row per PA in the PA table
BATTER_RECORDS_FILE = PHASE1_RESULTS_DIR / "batter_records_2026.csv"  # one row per 2026 hitter, for his MDP
NO_LEAK_TEST_DATE = "2026-06-15"      # a full mid-season slate: its results are scrambled to show its features don't use them

# --- Phase 1.3: bunt histories (PLAN 1.3; docs/doc.md D028, D031, D075) ------------------
BUNT_HISTORY_FILE = DERIVED_DIR / "bunt_history.parquet"   # one row per regular-season PA, in each batter's order
# MLB's regular-season schedule, to check Statcast's dates. A game suspended and finished on a later
# date is listed twice, with resumeGameDate / resumedFromDate (seen in the 2024 schedule, 2026-11-09).
MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={season}&gameType=R"
RAW_MLB_SCHEDULE_FILE = "mlb_schedule.parquet"                 # in DATA_DIR, never overwritten
RAW_MLB_RESUMED_PLAYS_FILE = "mlb_resumed_game_plays.parquet"  # in DATA_DIR: each play's start time in resumed games
SCHEDULE_PLAYED_STATUSES = ("Final", "Completed Early")       # schedule listings of games that were played
# D078 (Thomas, 2026-11-09): PAs are ordered and dated by when MLB says they were played, in the bunt
# histories (1.3) and in 1.2's as-of features. This is the PA-table column those use as a PA's date.
AS_OF_DATE_COL = "play_date"

# --- Phase 1.4: base-out by lineup slot (PLAN 1.4; docs/doc.md D079) ---------------------
# The MDP draws the next PA's base-out state from the row for the batter's most common slot (CLAUDE.md,
# "Transitions"). Thomas, 2026-11-09: regular season only; PAs with no first-pitch alignment and PAs in
# innings 9 and later (extras included) count.
BASE_OUT_BY_SLOT_SEASON = 2026
BASE_OUT_BY_SLOT_FILE = PHASE1_RESULTS_DIR / "base_out_by_slot_2026.csv"          # shares; each row sums to 1
BASE_OUT_BY_SLOT_COUNTS_FILE = PHASE1_RESULTS_DIR / "base_out_by_slot_2026_counts.csv"
ROW_SUM_TOL = 1e-12                   # largest allowed |row sum - 1| (floating point only)

# --- Phase 1.5: swing-away pitch models (PLAN 1.5; ASK A2, A3; docs/doc.md D081-D082) ----
SIM_FIT_SEASONS = (2023, 2024, 2025)  # the validation fit (A9); the final refit adds 2026 after 1.8 (A1)
ZONES = ("Heart", "Fringe", "Chase", "Waste")
SWING_CLASSES = ("take", "swing")
SWING_RESULT_CLASSES = ("whiff", "foul", "in_play")
CV_FOLDS = 5                          # batter-grouped folds (A3)
CV_SEED = 0                           # deals batters into folds; boosting's inner split uses CV_SEED + fold
ONE_SE_MULTIPLIER = 1.0               # take the simplest candidate within this many SEs of the best (D082)
PROB_CLIP = 1e-15                     # probabilities are clipped here before taking logs
EB_LOG_K_BOUNDS = (-5.0, 15.0)        # search range for the log of a Dirichlet prior's strength
# Smooth speed and xwOBA terms: cubic B-splines with knots at quantiles of the training data. 5 knots give
# 7 basis functions; one is dropped so they don't duplicate the cell intercepts, leaving 6 per feature.
SPLINE_N_KNOTS = 5
SPLINE_DEGREE = 3
LOGIT_MAX_ITER = 3000                 # lbfgs iterations; a fit that uses them all is reported as not converged
LOGIT_TOL = 1e-6
# Ridge strength for the logits, as scikit-learn's C: the objective is C x summed log loss + (sum of squared
# coefficients) / 2. For a cell with swing rate p, the penalty acts like roughly 1 / (C p (1 - p)) extra pitches
# at its zone's rate, so the grid spans very heavy (about 4,000 pitches) to negligible (about 0.4) shrinkage.
# 0.001 was added after the first run, where 3 fits chose 0.01 with the loss still falling (D085, D087).
LOGIT_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
# Share of a training fold's batters held out to tune the logits' C and boosting's leaves and trees.
INNER_VALID_SHARE = 0.2
# Gradient boosting (scikit-learn HistGradientBoostingClassifier). Leaves and the number of trees are chosen
# on an inner hold-out of batters inside each training fold, so the outer test fold never informs them.
# 7 was added after the first run, where 9 of 10 fits chose 15, the smallest (D085, D087).
HGB_LEAF_GRID = (7, 15, 31, 63)
HGB_LEARNING_RATE = 0.1
HGB_MAX_ITER = 300
# The wider-range run (D087) writes its own files. The first run's (D085, narrower ranges) stay as its record, and
# the wider run is compared with it fit by fit.
PITCH_MODELS_CV_FILE = PHASE1_RESULTS_DIR / "pitch_models_cv_wide.json"
PITCH_MODELS_CALIBRATION_FILE = PHASE1_RESULTS_DIR / "pitch_models_cv_wide_calibration.csv"
PITCH_MODELS_CV_FIRST_RUN_FILE = PHASE1_RESULTS_DIR / "pitch_models_cv.json"
# Written by the first run; a later run checks its data summary is identical and leaves the file alone.
SWING_AWAY_DATA_SUMMARY_FILE = PHASE1_RESULTS_DIR / "swing_away_data_summary.json"
CALIBRATION_BINS = 10                 # speed and xwOBA deciles in the calibration check
PITCH_MODELS_QUICK_SHARE = 0.05       # --quick: share of batters, to check the run end to end
# D081's evidence: what a rarely-bunting filter (turned down) would keep. A batter's rate is his 2023-2025
# regular-season bunt-attempt PAs / PAs. "Fast" = top quarter of speed and "low xwOBA" = bottom half, over pitches.
RARE_BUNT_RATE_THRESHOLDS = (0.0, 0.005, 0.01, 0.02)
FAST_SPEED_QUANTILE = 0.75
LOW_XWOBA_QUANTILE = 0.5

# --- Phase 1.5b: per-batter shifts to the swing-away cell rates (PLAN 1.5; D082 part 2; docs/doc.md D091-) ---
SHIFT_TRAIN_SEASONS = (2023, 2024)    # shifts are estimated on these seasons...
SHIFT_TEST_SEASON = 2025              # ...and scored on this one (D082). 2026 is never read (D054).
SHIFT_FORMS = ("overall", "by_zone")  # one shift per batter, or one per zone (D091)
SHIFT_TARGETS = ("similar", "league") # A1b's similar-hitters target is the main version; league is the comparison
KNN_K_GRID = (5, 10, 25, 50, 100)     # k for the similar-hitters target, chosen by marginal likelihood on 2023-24
AGHQ_NODES = 15                       # adaptive Gauss-Hermite nodes per dimension
AGHQ_MAX_DIM = 2                      # exact integration up to this many shift dimensions; Laplace above it
NEWTON_MAX_ITER = 100                 # per-batter posterior mode: Newton steps...
NEWTON_TOL = 1e-10                    # ...until the largest step (log-odds) is below this
NEWTON_MAX_HALVINGS = 50              # step halvings allowed when a Newton step lowers the log posterior
SHIFT_INIT_SD = 0.1                   # starting SD (log-odds) of batters' shifts for the marginal-likelihood search
SHIFT_FIT_MAX_ITER = 500              # L-BFGS-B iterations for the prior's settings
SHIFT_FIT_MAX_FUN = 50000             # ...and objective evaluations (central differences cost 2 per parameter)
# Stop when every parameter's slope of the log marginal likelihood is below this (nats per unit). SciPy's default
# relative rule stopped the first full run early: with |f| near 7e5 nats it accepts any step gaining < 0.002 nats,
# which left the flat beta near its start (D093). ftol is set so low that only the gradient rule applies.
SHIFT_FIT_GTOL = 1e-3
SHIFT_FIT_FTOL = 1e-15
SHIFT_BETA_RESTARTS = (0.1, 0.9)      # the chosen similar-hitters fit is refitted from these starting betas
# Floor on every SD in a prior covariance (log-odds; 0.01 is about a quarter of a percentage point at a 50% rate).
# Without it the 5% trial pushed a season-to-season correlation to 1, the covariance became singular and Newton's
# method stalled (D093). Fits that end on the floor are reported.
SHIFT_MIN_SD = 0.01
HESSIAN_STEP = 1e-4                   # finite-difference step for the numerical Hessian behind the CIs
CI_LEVEL = 0.95
SPREAD_QUANTILE = 0.9                 # spreads are reported for 10th- and 90th-percentile batters
HISTORY_BIN_EDGES = (0, 500, 2000, 5000)  # 2023-24 pitches behind a 2025 batter: none, 1-500, 501-2,000, 2,001-5,000, more
SHIFT_CHUNK = 100                     # batters per block in the quadrature, to bound memory
# The second run (gradient stopping rule, D093) writes _v2 files. The first run's batter_shifts.json,
# _calibration.csv and _estimates.csv are kept unchanged as the record of its early stop.
BATTER_SHIFTS_FILE = PHASE1_RESULTS_DIR / "batter_shifts_v2.json"
BATTER_SHIFTS_CALIBRATION_FILE = PHASE1_RESULTS_DIR / "batter_shifts_v2_calibration.csv"
BATTER_SHIFTS_ESTIMATES_FILE = PHASE1_RESULTS_DIR / "batter_shifts_v2_estimates.csv"
BATTER_SHIFTS_FIRST_RUN_FILE = PHASE1_RESULTS_DIR / "batter_shifts.json"
# Refits of 1.5b's unconverged fits (Thomas, 2026-11-24): fit_prior restarted from its own answer until the projected
# gradient is <= SHIFT_FIT_GTOL. The by-zone result fits used 388-500 of the 500 iterations, so each round gets more.
SHIFT_REFIT_MAX_ITER = 2000
SHIFT_REFIT_MAX_ROUNDS = 10
SHIFT_REFIT_START_BETA = 0.02         # k = 25 and 50 start here (small, positive): k = 25 had stalled at beta ~ 0
SHIFT_REFIT_CHECK_TOL = 0.05          # nats: re-evaluating a stored fit at its stored (6-decimal) settings must match
BATTER_SHIFTS_REFIT_FILE = PHASE1_RESULTS_DIR / "batter_shifts_v2_refit.json"
BATTER_SHIFTS_REFIT_PARTIAL_FILE = PHASE1_RESULTS_DIR / "batter_shifts_v2_refit_partial.json"

# --- Phase 1.5c: the chosen swing-away models, fitted on 2023-2025 (A9; docs/doc.md D101-) ---
TAKE_RESULT_CLASSES = ("ball", "called_strike", "hit_by_pitch")   # a take's result: zone x count cell rates (D082, D102)
TAKE_MODEL_FILE = PHASE1_RESULTS_DIR / "take_model.json"
TAKE_MODEL_RATES_FILE = PHASE1_RESULTS_DIR / "take_model_rates.csv"
SHIFT_FORM_CHOSEN = "by_zone"                  # C1 (D098): a shift per batter in each attack zone
SHIFT_K_CHOSEN = {"swing": 100, "result": 10}  # similar-hitters k: 1.5b's choice (D096), result k kept after D099-D100
SHIFT_MODELS_FILE = PHASE1_RESULTS_DIR / "shift_models.json"
SHIFT_MODELS_ESTIMATES_FILE = PHASE1_RESULTS_DIR / "shift_models_estimates.csv"
SHIFT_MODELS_CELL_RATES_FILE = PHASE1_RESULTS_DIR / "shift_models_cell_rates.csv"
SHIFT_MODELS_PARTIAL_FILE = PHASE1_RESULTS_DIR / "shift_models_partial.json"
SHIFT_VALIDATION_SEASON = 2026                 # 1.5c-3: the held-out season whose PAs get shifts for 1.8 (D105)
SHIFTS_2026_FILE = DERIVED_DIR / "batter_shifts_2026.parquet"     # one row per 2026 regular-season PA
SHIFTS_2026_CHECKS_FILE = PHASE1_RESULTS_DIR / "batter_shifts_2026_checks.json"
SWING_AWAY_CALIBRATION_FILE = PHASE1_RESULTS_DIR / "swing_away_calibration.csv"   # 1.5c-4 (D107)
SWING_AWAY_CHECKS_FILE = PHASE1_RESULTS_DIR / "swing_away_checks.json"
SHIFT_REPRODUCE_TOL = 1e-4   # largest |recomputed - stored| prior mean (log-odds); the JSON rounds settings to 6 places

# --- Phase 1.6: balls in play and runner advancement (PLAN 1.6; docs/doc.md D109-) ---
# Swing-away ball-in-play outcome classes from the final pitch's `events` (Thomas, D110).
BIP_CLASS_EVENTS = {
    "out": ("field_out", "force_out", "fielders_choice_out"),
    "double_play": ("grounded_into_double_play", "double_play", "sac_fly_double_play", "triple_play"),
    "sac_fly": ("sac_fly",),
    "single": ("single",), "double": ("double",), "triple": ("triple",), "home_run": ("home_run",),
    "error": ("field_error", "fielders_choice", "catcher_interf"),
}
BIP_SEASONS = (2023, 2024, 2025, 2026)          # 2023-2025 to fit (A9), 2026 kept for the 1.8 check
BIP_TABLE_FILE = DERIVED_DIR / "bip_table.parquet"
BIP_TABLE_CHECKS_FILE = PHASE1_RESULTS_DIR / "bip_table_checks.json"
BIP_RUN_VALUES_FILE = PHASE1_RESULTS_DIR / "bip_run_values.csv"   # mean run value by base-out state x class
BIP_MODELS_CV_FILE = PHASE1_RESULTS_DIR / "bip_models_cv.json"   # 1.6b first run, candidates a-b (D113-D114); kept
BIP_MODELS_CV_ALL_FILE = PHASE1_RESULTS_DIR / "bip_models_cv_all.json"   # 1.6b, all four candidates (D115)
BIP_HGB_LEAF_GRID = (3, 7, 15, 31, 63)   # ball-in-play boosting leaves; 3 added after 7 won at the low end (D117)
BIP_MODELS_CV_FIXED_FILE = PHASE1_RESULTS_DIR / "bip_models_cv_fixed.json"   # 1.6b re-run with D116's fix (D117)
BIP_CV_REPRODUCE_TOL = 1e-6   # same folds and seeds must give the same fold log loss; the JSON rounds to 6 places
RUNNER_ADVANCEMENT_FILE = PHASE1_RESULTS_DIR / "runner_advancement.csv"   # 1.6c (D120-D121)
RUNNER_ADVANCEMENT_CHECKS_FILE = PHASE1_RESULTS_DIR / "runner_advancement_checks.json"
BIP_MODEL_FILE = PHASE1_RESULTS_DIR / "bip_logit.pkl"                 # 1.6e: the fitted ball-in-play logit (D119)
BIP_MODEL_COEF_FILE = PHASE1_RESULTS_DIR / "bip_logit_coefficients.json"
BIP_MODEL_CHECKS_FILE = PHASE1_RESULTS_DIR / "bip_model_checks.json"
BIP_MODEL_CALIBRATION_FILE = PHASE1_RESULTS_DIR / "bip_model_calibration.csv"
BIP_BOOT_REPS = 200        # batter-cluster bootstrap reps for the Strategic effect's CI
BIP_BOOT_SEED = 0
BUNT_TABLE_FILE = DERIVED_DIR / "bunt_table.parquet"           # 1.7a: one row per bunt-attempt PA (D125-)
BUNT_TABLE_CHECKS_FILE = PHASE1_RESULTS_DIR / "bunt_table_checks.json"
FIRST_ATTEMPT_COUNTS_FILE = PHASE1_RESULTS_DIR / "first_attempt_counts.csv"   # 1.7b
FIRST_ATTEMPT_COUNTS_CHECKS_FILE = PHASE1_RESULTS_DIR / "first_attempt_counts.json"
# Fair-bunt outcome classes from the final pitch's `events` (Thomas, D130 Q15).
BUNT_CLASS_EVENTS = {
    "sac": ("sac_bunt",),
    "safe": ("single", "double", "field_error", "fielders_choice"),
    "out": ("field_out",),
    "lead_runner_out": ("force_out", "fielders_choice_out"),
    "double_play": ("double_play", "grounded_into_double_play"),
}
BUNT_NO_RUNS_WHEN_ENDING = ("out", "lead_runner_out", "double_play")   # three-out rule for bunts (D130)
# A rule-allowed bunt row of these classes with no advancement data anywhere is filled with "runners hold":
# batter out, +1 out, 0 runs (Thomas, D140; replaces D132 for the bases-loaded out rows).
BUNT_HOLD_FILL_CLASSES = ("out",)
BUNT_OUTCOMES_FILE = PHASE1_RESULTS_DIR / "bunt_outcomes.csv"            # 1.7d
BUNT_ADVANCEMENT_FILE = PHASE1_RESULTS_DIR / "bunt_advancement.csv"
BUNT_OUTCOMES_CHECKS_FILE = PHASE1_RESULTS_DIR / "bunt_outcomes.json"
BUNT_PITCH_MODELS_FILE = PHASE1_RESULTS_DIR / "bunt_pitch_models.csv"   # 1.7c (D128)
BUNT_PITCH_MODELS_CHECKS_FILE = PHASE1_RESULTS_DIR / "bunt_pitch_models.json"
BUNT_CALIBRATION_FILE = PHASE1_RESULTS_DIR / "bunt_calibration.csv"     # 1.7e (D133)
BUNT_CHECKS_FILE = PHASE1_RESULTS_DIR / "bunt_checks.json"
BUNT_VALIDATION_TRAIN = (2023, 2024)   # the 1.5b-style check: fit on these, score on SHIFT_TEST_SEASON (2025)
# --- Phase 1.8a: beliefs and the 2023-2025 zone mix for validation (D135-D137) ---
VALIDATION_RHO = 0.03                 # forget rate for the validation zone fit (D136 Q20); Phase 2 refits at rho-hat
BELIEFS_VALIDATION_FILE = DERIVED_DIR / "beliefs_rho_0.03.parquet"   # b entering every 2023-2026 regular-season PA
ZONE_INNING_CAP = 10                  # innings 10 and later share one level
ZONE_SCORE_DIFF_CAP = 5               # score differential clipped to +-5 runs
ZONE_C_GRID = (0.01, 0.1, 1.0, 10.0)  # ridge settings tried on the inner hold-out
ZONE_B_REFERENCE = 0.2                # Delta h is also reported as the change from b = 0 to this b (PLAN Test 3)
ZONE_MIX_VALIDATION_FILE = PHASE1_RESULTS_DIR / "zone_mix_2023_2025.pkl"
ZONE_MIX_CHECKS_FILE = PHASE1_RESULTS_DIR / "zone_mix_2023_2025.json"
PA_CHAIN_CHECKS_FILE = PHASE1_RESULTS_DIR / "pa_chain_checks.json"        # 1.8b
PA_CHAIN_LEAGUE_FILE = PHASE1_RESULTS_DIR / "pa_chain_league_average.csv"
PA_CHAIN_MC_FILE = PHASE1_RESULTS_DIR / "pa_chain_monte_carlo.csv"      # 1.8c
PA_CHAIN_MC_CHECKS_FILE = PHASE1_RESULTS_DIR / "pa_chain_monte_carlo.json"
PA_CHAIN_MC_PAS = 10_000              # simulated PAs per configuration
PA_CHAIN_MC_SEED = 0
PA_CHAIN_MC_STATES = ("___ 0", "1__ 0", "_2_ 1", "1_3 1", "123 0", "___ 2")
PA_CHAIN_MC_HIGH_B = 0.1              # b used with Strategic configurations (b0 with Normal)
PA_CHAIN_CONTROL_ROWS = 200           # sampled 2023-2025 situations per base-out state for the league-average check
PA_CHAIN_LOG_EVERY = 20_000           # solve_many reports progress after this many PAs
# --- Phase 1.8d: the 2026 validation (PLAN 1.8; D054, D133, D137) ---
VALIDATION_SEASON = SHIFT_VALIDATION_SEASON   # held out: every piece is fitted on SIM_FIT_SEASONS
VALIDATION_SHIFT_TARGET = "similar"   # A1b's similar-hitters shifts, the main version (D098)
VALIDATION_DECILES = 10               # RE24 is compared by deciles of as-of speed and xwOBA
VALIDATION_CHUNK = 20_000             # PAs per solve_many call (progress is saved after each)
VALIDATION_QUICK_PAS = 2_000          # --quick: a random sample of this many PAs
VALIDATION_QUICK_SEED = 0
VALIDATION_ZONE_ROWS_PER_BLOCK = 2_400  # averaged version: (PA x count) rows per matrix product (memory ~ rows x situations)
# Statcast events mapped to the simulator's endings (pa_chain.ENDINGS); anything else is counted as "other".
VALIDATION_STRIKEOUT_EVENTS = ("strikeout", "strikeout_double_play")   # the double play part is mid-PA baserunning
VALIDATION_WALK_EVENTS = ("walk",)
VALIDATION_DROP_EVENTS = ("intent_walk",)   # PAs ending in an intentional walk are left out (Thomas, D149)
VALIDATION_HBP_EVENTS = ("hit_by_pitch",)
VALIDATION_PREDICTIONS_FILE = DERIVED_DIR / "validation_2026_predictions.parquet"   # one row per validated PA
VALIDATION_PARTIAL_DIR = DERIVED_DIR / "validation_2026_partial"      # per-chunk saves, for --resume
VALIDATION_ENDINGS_FILE = PHASE1_RESULTS_DIR / "validation_2026_endings.csv"
VALIDATION_RE24_STATE_FILE = PHASE1_RESULTS_DIR / "validation_2026_re24_by_state.csv"
VALIDATION_RE24_DECILE_FILE = PHASE1_RESULTS_DIR / "validation_2026_re24_by_decile.csv"
VALIDATION_COUNT_REACH_FILE = PHASE1_RESULTS_DIR / "validation_2026_count_reach.csv"
VALIDATION_BUNT_FILE = PHASE1_RESULTS_DIR / "validation_2026_bunt.csv"
VALIDATION_CHECKS_FILE = PHASE1_RESULTS_DIR / "validation_2026.json"
BUNT_HOLDOUT_FILE = PHASE1_RESULTS_DIR / "bunt_holdout.csv"     # 1.8d-2 part 2: shrunk vs. raw bunt pieces on 2026 (D151)
BUNT_HOLDOUT_JSON = PHASE1_RESULTS_DIR / "bunt_holdout.json"
RE288_COMPARE_FILE = PHASE1_RESULTS_DIR / "re288_compare.csv"   # 1.8d-2 part 3: average hitter vs. RE288 (D152)
RE288_COMPARE_JSON = PHASE1_RESULTS_DIR / "re288_compare.json"
WALK_RATES_FILE = PHASE1_RESULTS_DIR / "walk_rates_by_season.json"   # D154: the 2026 walk change behind D142's gap
BUNT_VERSIONS_FILE =PHASE1_RESULTS_DIR / "bunt_versions_2026.csv"   # 1.8d-2 part 4: bunt metrics per bunt-piece version (D153)
# 1.8d-1 follow-up (D143): which bunt piece misses the fair-bunt share by situation (2023-2025, in sample)
BUNT_SITUATION_CHECK_FILE = PHASE1_RESULTS_DIR / "bunt_situation_check.csv"
BUNT_SITUATION_CHECK_JSON = PHASE1_RESULTS_DIR / "bunt_situation_check.json"
# Option A (D144): attempt result and after-attempt action by situation x zone x count, fitted on SIM_FIT_SEASONS
BUNT_PITCH_MODELS_SITUATION_FILE = PHASE1_RESULTS_DIR / "bunt_pitch_models_situation.csv"
BUNT_PITCH_MODELS_SITUATION_JSON = PHASE1_RESULTS_DIR / "bunt_pitch_models_situation.json"
BUNT_AFTER_D144_FILE = PHASE1_RESULTS_DIR / "bunt_after_attempt_d144.csv"   # the after-attempt piece without strikes (D153)
# D146: where the over-predicted bunt strikeouts come from (by situation and strikes; 2023-2025 and 2026)
BUNT_STRIKEOUT_CHECK_FILE = PHASE1_RESULTS_DIR / "bunt_strikeout_check.csv"
BUNT_STRIKEOUT_CHECK_JSON = PHASE1_RESULTS_DIR / "bunt_strikeout_check.json"
MID_PA_BASERUNNING_FILE = PHASE1_RESULTS_DIR / "mid_pa_baserunning.csv"   # 1.6d, by start state
MID_PA_BASERUNNING_CHECKS_FILE = PHASE1_RESULTS_DIR / "mid_pa_baserunning.json"
ADVANCEMENT_SPARSE_PLAYS = 30   # a row with fewer plays is listed as sparse in the checks (as BIP_PLOT_MIN_PLAYS)
BIP_PLOT_MIN_PLAYS = 30      # a state x class cell with fewer plays is left blank in the 3D chart (too noisy to read)

# --- MDP (CLAUDE.md, "The model"; approved Oct 16) ---------------------------------------
N_BASE_OUT = 24                       # 8 runner configurations x 3 outs
B_MIN, B_MAX, B_STEP = 0.0, 0.5, 0.005   # belief grid: 101 points
GAMMA = 0.999                         # discount factor (effective horizon ~1,000 PAs)
GAMMA_ROBUST = 0.995                  # robustness check
SEASON_PAS = 600                      # "runs per 600 PAs" (PLAN, metric 1)

# --- Opponent memory sweep (CLAUDE.md, "Opponent responses") -----------------------------
RHO_SWEEP = (0.01, 0.03, 0.10)        # half-lives of about 69, 23 and 7 PAs

# --- Phase 2: opponent tests (PLAN Phase 2) ----------------------------------------------
PHASE2_RESULTS_DIR = RESULTS_DIR / "phase2"
# Spray angle from Statcast hit coordinates (ASK B3). Home plate in the hc_x / hc_y frame:
# Petti, Hardball Times, 2017-04-28 (credited to Jeff and Darrell Zimmerman); Albert et al.,
# Analyzing Baseball Data with R 3e, Appendix C. Petti multiplies the angle by 0.75; Albert does not.
SPRAY_HOME_X = 125.42
SPRAY_HOME_Y = 198.27
SPRAY_PETTI_SCALE = 0.75
FOUL_LINE_DEG = 45.0                  # a correct formula puts the foul lines near +/-45 degrees
SPRAY_CHECK_QUANTILES = (0.001, 0.005, 0.01, 0.99, 0.995, 0.999)
SPRAY_LINE_PHRASES = {"left": "down the left-field line", "right": "down the right-field line"}
SPRAY_CHECK_JSON = PHASE2_RESULTS_DIR / "spray_angle_check.json"
# Test 1 (D159): rho grid = 20 log-spaced values (PLAN) plus the sweep points; a no-b baseline is fit too.
TEST1_RHO_LOG_GRID = (0.005, 0.2, 20)          # (low, high, count), log-spaced
TEST1_RHO_GRID = tuple(sorted({round(TEST1_RHO_LOG_GRID[0] * (TEST1_RHO_LOG_GRID[1] / TEST1_RHO_LOG_GRID[0])
                                      ** (i / (TEST1_RHO_LOG_GRID[2] - 1)), 6) for i in range(TEST1_RHO_LOG_GRID[2])}
                               | set(RHO_SWEEP)))
TEST1_FIT_SEASONS = (2023, 2024, 2025)         # D156: fit on 2023-25, check on 2026
TEST1_CHECK_SEASON = 2026
TEST1_MAX_ITER = 100                           # Newton iterations
TEST1_BOOTSTRAP_REPS = 200                     # batter bootstrap for rho-hat (D159), if timing allows
BELIEFS_GRID_FILE = DERIVED_DIR / "beliefs_rho_grid.parquet"   # b entering every PA at each grid rho
TEST1_DATA_CHECKS_JSON = PHASE2_RESULTS_DIR / "test1_data_checks.json"
TEST1_PROFILE_CSV = PHASE2_RESULTS_DIR / "test1_profile.csv"       # 2.1b: one row per rho (and the no-b baseline)
TEST1_PROFILE_JSON = PHASE2_RESULTS_DIR / "test1_profile.json"
TEST1_PARAMS_JSON = PHASE2_RESULTS_DIR / "test1_params_2023_2025.json"   # full-fit parameters per rho (bootstrap warm starts)
TEST1_PROFILE_LOG = PHASE2_RESULTS_DIR / "test1_profile.log"
# D162: 2.1b's best rho sat at the grid's low end, so the grid is extended down, plus the rho -> 0 limit model,
# whose b is replaced by (bunts so far - b0 x PAs so far). Written to separate files; the first run's are kept.
TEST1_RHO_EXTENSION = (0.0005, 0.001, 0.002, 0.003)   # half-lives about 1,386, 693, 347, 231 PAs
TEST1_RHO_GRID_EXTENDED = tuple(sorted(set(TEST1_RHO_GRID) | set(TEST1_RHO_EXTENSION)))
TEST1_PROFILE_EXT_CSV = PHASE2_RESULTS_DIR / "test1_profile_extended.csv"
TEST1_PROFILE_EXT_JSON = PHASE2_RESULTS_DIR / "test1_profile_extended.json"
TEST1_PARAMS_EXT_JSON = PHASE2_RESULTS_DIR / "test1_params_2023_2025_extended.json"
# D163 plan A: two beliefs (slow b and the recent-minus-long-run gap d), with a decision rule fixed in advance.
TWO_BELIEF_RHO_SLOW = ("limit", 0.0005, 0.001, 0.002)      # "limit" = the rho -> 0 running count (D162)
# every other point of the 20-point log grid (0.005 ... 0.164707), plus the sweep points
TWO_BELIEF_RHO_FAST = tuple(sorted([r for r in TEST1_RHO_GRID if r not in RHO_SWEEP][::2] + list(RHO_SWEEP)))
TWO_BELIEF_SINGLE_REFERENCE = 0.0005                       # the single-belief best on D162's grid
TWO_BELIEF_WALD_ALPHA = 0.05
TWO_BELIEF_CV_SE_MULTIPLIER = 1.0                          # the CV gain must exceed this many paired SEs
TWO_BELIEF_CSV = PHASE2_RESULTS_DIR / "test1_two_beliefs.csv"
TWO_BELIEF_JSON = PHASE2_RESULTS_DIR / "test1_two_beliefs.json"
# D166 substep c-3: rho_s fixed; fast rates below plan A's lowest (0.005), which was its best
RHO_S = 0.0005
TWO_BELIEF_RHO_FAST_REFINE = (0.0015, 0.002, 0.003, 0.004)
TWO_BELIEF_REFINE_CSV = PHASE2_RESULTS_DIR / "test1_two_beliefs_refine.csv"
TWO_BELIEF_REFINE_JSON = PHASE2_RESULTS_DIR / "test1_two_beliefs_refine.json"
# 2.1c-1: the 2026 check, Delta P(Strategic) and collinearity at rho-hat_f (read from TWO_BELIEF_REFINE_JSON)
TEST1_B_REFERENCE = 0.2                  # Delta P from b_f = 0 to this value, b_s fixed (PLAN Test 1 step 4)
TEST1_EFFECT_SAMPLE = 200_000            # fitting rows used for the Delta P averages (seeded)
TEST1_PARAM_DRAWS = 1000                 # draws from the clustered covariance for Delta P's 95% CIs
TEST1_VIF_WARN = 10.0                    # warn when a belief term's variance inflation factor exceeds this
TEST1_BIN_EDGES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 1.0)   # b_f bins for the 2026 calibration table
TEST1_SPEED_GROUPS = 4                   # Delta P by speed quartile (the belief x speed terms)
TEST1_CHECK_CSV = PHASE2_RESULTS_DIR / "test1_check_2026.csv"
TEST1_CHECK_JSON = PHASE2_RESULTS_DIR / "test1_check_2026.json"
# D169 option 1: rho_f profile fit on each season alone (a diagnostic; 2026 in-sample is not used for prediction)
TEST1_BY_SEASON_CSV = PHASE2_RESULTS_DIR / "test1_by_season.csv"
TEST1_BY_SEASON_JSON = PHASE2_RESULTS_DIR / "test1_by_season.json"
# D171 / 2.1c-2: season-specific belief coefficients, DerSimonian-Laird shrinkage, center for 2026 and the MDP
TEST1_LR_CRITICAL = 3.84                 # chi-square(1) 95% point; the profile interval scales it by the design effect
TEST1_SEASONAL_CSV = PHASE2_RESULTS_DIR / "test1_seasonal.csv"
TEST1_SEASONAL_JSON = PHASE2_RESULTS_DIR / "test1_seasonal.json"
# D173 (Thomas, option 2): choose rho_f on 2025 from a 2023-24 fit, then test once on 2026 with the 2023-25 fit
TEST1_SELECT_FIT_SEASONS = (2023, 2024)
TEST1_SELECT_SEASON = 2025
TEST1_SELECT_CSV = PHASE2_RESULTS_DIR / "test1_seasonal_select.csv"
TEST1_SELECT_JSON = PHASE2_RESULTS_DIR / "test1_seasonal_select.json"
# 2.1d (D174): the saved alignment piece at rho-hat_f (validation version, fitted on 2023-25; refit in Phase 3, A1)
ALIGNMENT_MODEL_VALIDATION_FILE = PHASE2_RESULTS_DIR / "alignment_model_2023_2025.pkl"
# D199 (Thomas, option A): b_s and rho_s removed; one belief b_f. Test 1 is refit with the gap d = b_f - b0 alone (the
# b_s term drops; implemented as b_s = b0 for every hitter, so AlignmentDraw and mdp.py are unchanged) and rho_f is
# re-picked by D173's protocol over TEST1_RHO_GRID_EXTENDED.
TEST1_ONE_BELIEF_CSV = PHASE2_RESULTS_DIR / "test1_one_belief_select.csv"
TEST1_ONE_BELIEF_JSON = PHASE2_RESULTS_DIR / "test1_one_belief_select.json"
ALIGNMENT_MODEL_ONE_BELIEF_FILE = PHASE2_RESULTS_DIR / "alignment_model_one_belief_2023_2025.pkl"
# D201 diagnostic: 2025 calibration of every rho_f, binned on one common recent-bunting measure (b_f at this rho)
TEST1_CALIB_REF_RHO = 0.03
TEST1_ONE_BELIEF_CALIB_CSV = PHASE2_RESULTS_DIR / "test1_one_belief_calib.csv"
# D202 (Thomas): walk-forward Test 1. Weekly refits through 2026, each on data before its date; rho_f chosen by the log
# loss of the last 4 weeks of play before the date (fit on what came before them). One MDP set per month of 2026.
TEST1_WF_STEP_DAYS = 7
TEST1_WF_WINDOW_DAYS = 28
TEST1_WF_DIR = PHASE2_RESULTS_DIR / "walkforward"
TEST1_WF_CSV = PHASE2_RESULTS_DIR / "test1_walkforward.csv"
TEST1_WF_JSON = PHASE2_RESULTS_DIR / "test1_walkforward.json"
TEST1_WF_PREDICTIONS = DERIVED_DIR / "test1_walkforward_predictions.parquet"
TEST1_WF_COMMON_RHO = 0.005               # D206 flatness check: the most-picked weekly value, as a common reference
TEST1_WF_FLATNESS_CSV = PHASE2_RESULTS_DIR / "test1_walkforward_flatness.csv"
TEST1_WF_VS_STATIC_CSV = PHASE2_RESULTS_DIR / "test1_walkforward_vs_static.csv"
# D207 (Thomas): b_f from each batter's most recent N PAs (rolling window across seasons); the MDP updates it with
# rho_f = 1/N (the window's Markov approximation). Window lengths compared on the 2023-24 -> 2025 test.
TEST1_WINDOW_GRID = (25, 50, 75, 100, 150, 200, 300, 400)
TEST1_WINDOW_EXP_REF = (0.005, 0.01)       # exponential beliefs, for reference
BELIEFS_WINDOW_FILE = DERIVED_DIR / "beliefs_window.parquet"
TEST1_WINDOW_CSV = PHASE2_RESULTS_DIR / "test1_window_select.csv"
# D209 (Thomas, option 2): defenses' response strength learned from a recent window of league play (days with games)
TEST1_RESPONSE_BELIEF_WINDOW = 300          # b_f window, D208
TEST1_RESPONSE_WINDOWS = (14, 28, 56, 84)
TEST1_RESPONSE_CSV = PHASE2_RESULTS_DIR / "test1_response_window.csv"
TEST1_RESPONSE_JSON = PHASE2_RESULTS_DIR / "test1_response_window.json"
TEST1_RESPONSE_CHOSEN_W = 28                # D211 (Thomas): chosen on the 2025 walk-forward (D210)
ALIGNMENT_MODEL_RECENT_FILE = PHASE2_RESULTS_DIR / "alignment_model_recent_2026.pkl"   # the MDP's alignment draw
ALIGNMENT_MODEL_RECENT_JSON = PHASE2_RESULTS_DIR / "alignment_model_recent_2026.json"
ALIGNMENT_MODEL_CHECKS_JSON = PHASE2_RESULTS_DIR / "alignment_model_2023_2025.json"

# --- Phase 3: MDP inputs (D191-D192) ---
PHASE3_RESULTS_DIR = RESULTS_DIR / "phase3"
MDP_SEASON = 2026                          # situations, slots and hand mixes come from 2026; models code it as their last season
MDP_INPUTS_FILE = {"validation": DERIVED_DIR / "mdp_inputs_validation.npz", "final": DERIVED_DIR / "mdp_inputs_final.npz",
                   "window300": DERIVED_DIR / "mdp_inputs_window300.npz",
                   "window300_skill": DERIVED_DIR / "mdp_inputs_window300_skill.npz",
                   "window300_volume": DERIVED_DIR / "mdp_inputs_window300_volume.npz",
                   "sacrifice": DERIVED_DIR / "mdp_inputs_window300_skill.npz",      # D222: same inputs as window300_skill
                   "speed_safe": DERIVED_DIR / "mdp_inputs_speed_safe.npz",
                   "pooled_safe": DERIVED_DIR / "mdp_inputs_pooled_safe.npz",
                   "situation_safe": DERIVED_DIR / "mdp_inputs_situation_safe.npz",
                   "sacrifice_safe": DERIVED_DIR / "mdp_inputs_sacrifice_safe.npz",
                   "midpoint_safe": DERIVED_DIR / "mdp_inputs_midpoint_safe.npz",
                   "depth_safe": DERIVED_DIR / "mdp_inputs_depth_safe.npz", "depth35_safe": DERIVED_DIR / "mdp_inputs_depth35_safe.npz", "depth35_full": DERIVED_DIR / "mdp_inputs_depth35_full.npz", "depth35_skill": DERIVED_DIR / "mdp_inputs_depth35_skill.npz",
                   "safe33": DERIVED_DIR / "mdp_inputs_safe33.npz", "safe42": DERIVED_DIR / "mdp_inputs_safe42.npz"}
MDP_HITTERS_FILE = {"validation": DERIVED_DIR / "mdp_hitters_validation.parquet", "final": DERIVED_DIR / "mdp_hitters_final.parquet",
                    "window300": DERIVED_DIR / "mdp_hitters_window300.parquet",
                    "window300_skill": DERIVED_DIR / "mdp_hitters_window300_skill.parquet",
                    "window300_volume": DERIVED_DIR / "mdp_hitters_window300_volume.parquet",
                    "sacrifice": DERIVED_DIR / "mdp_hitters_window300_skill.parquet",
                    "speed_safe": DERIVED_DIR / "mdp_hitters_speed_safe.parquet",
                    "pooled_safe": DERIVED_DIR / "mdp_hitters_pooled_safe.parquet",
                    "situation_safe": DERIVED_DIR / "mdp_hitters_situation_safe.parquet",
                    "sacrifice_safe": DERIVED_DIR / "mdp_hitters_sacrifice_safe.parquet",
                    "midpoint_safe": DERIVED_DIR / "mdp_hitters_midpoint_safe.parquet",
                    "depth_safe": DERIVED_DIR / "mdp_hitters_depth_safe.parquet", "depth35_safe": DERIVED_DIR / "mdp_hitters_depth35_safe.parquet", "depth35_full": DERIVED_DIR / "mdp_hitters_depth35_full.parquet", "depth35_skill": DERIVED_DIR / "mdp_hitters_depth35_skill.parquet",
                    "safe33": DERIVED_DIR / "mdp_hitters_safe33.parquet", "safe42": DERIVED_DIR / "mdp_hitters_safe42.parquet"}
# D199-D212: the redesigned MDP ("window300"): one belief b_f = last-300-PA bunt share (MDP update rho_f = 1/300, b_s = b0),
# the end-of-2026 recent-window defense (D211), the one-belief zone mix (D212), bunt-success adjustments (D212), the
# thin-state mask and the season cap (D205). The "validation" version (D191-D198) is kept as recorded.
MDP_VERSION_PIECES = {"validation": dict(alignment=None, zone=None, bunt_success=False, belief="exponential"),
                      "window300": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                        bunt_success=True, belief="window"),
                      # D217 (Thomas): no b_f slopes on bunts; a per-batter bunt skill on P(fair) instead
                      "window300_skill": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                              bunt_success=False, bunt_skill=True, belief="window",
                                              reuse_swing_from="window300", cap_rates="both"),   # D218
                      # D221 (Thomas, D220 option 2): the skill prior depends on the hitter's bunt-attempt rate
                      "window300_volume": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                               bunt_success=False, bunt_skill=True, belief="window",
                                               skill_csv="BUNT_SKILL_VOLUME_CSV", reuse_swing_from="window300",
                                               cap_rates="both"),
                      # D222 (Thomas, D221 option 1): the window300_skill MDP with bunting only in the sacrifice
                      # situations (runner on first and/or second, none on third, 0-1 out) and no cap. Bunting for a
                      # hit is out of the action set (its outcomes are selected, D221); a speed-based P(safe) for it is
                      # the planned next step (D221 option 2).
                      "sacrifice": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                        bunt_success=False, bunt_skill=True, belief="window",
                                        bunt_situations=("sacrifice",), cap=False),
                      # D223 (Thomas, D221 option 2): window300_skill with bunt-for-a-hit P(safe) rising with speed
                      "speed_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                         bunt_success=False, bunt_skill=True, bunt_speed=True, belief="window",
                                         reuse_swing_from="window300", cap_rates="both"),
                      # D224 (Thomas, option a): one P(safe) for sacrifices and bunts for a hit (speed slope, Strategic)
                      "pooled_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                          bunt_success=False, bunt_skill=True, bunt_safe_pooled=True, belief="window",
                                          reuse_swing_from="window300", cap_rates="both"),
                      # D225 (Thomas, option 2): pooled_safe with separate safe levels for sacrifices and bunts for a hit
                      "situation_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                             bunt_success=False, bunt_skill=True,
                                             bunt_safe_pooled="BUNT_SITUATION_SAFE_JSON", belief="window",
                                             reuse_swing_from="window300", cap_rates="both"),
                      # D226 (Thomas, option 1): one safe level fit on sacrifices only, used for bunts for a hit too
                      "sacrifice_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                             bunt_success=False, bunt_skill=True,
                                             bunt_safe_pooled="BUNT_SACRIFICE_SAFE_JSON", belief="window",
                                             reuse_swing_from="window300", cap_rates="both"),
                      # D227 (Thomas): sacrifice_safe, but bunts for a hit get a level halfway between the two
                      "midpoint_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                            bunt_success=False, bunt_skill=True,
                                            bunt_safe_pooled="BUNT_MIDPOINT_SAFE_JSON", belief="window",
                                            reuse_swing_from="window300", cap_rates="both"),
                      # D238 (Thomas): midpoint_safe's average safe rates, the 0.189 speed slope, and P(safe) falling as the
                      # third baseman moves in on hitters who bunt more (depth depends on b_f)
                      "depth_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                         bunt_success=False, bunt_skill=True,
                                         bunt_safe_pooled="BUNT_DEPTH_SAFE_JSON", belief="window",
                                         reuse_swing_from="window300", cap_rates="both"),
                      "depth35_safe": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                         bunt_success=False, bunt_skill=True,
                                         bunt_safe_pooled="BUNT_DEPTH35_SAFE_JSON", belief="window",
                                         reuse_swing_from="window300", cap_rates="both"),
                      # D240 (Thomas): depth35_safe with bunt-for-a-hit safe skill: all of the observed edge, or each hitter's own record
                      "depth35_full": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                         bunt_success=False, bunt_skill=True,
                                         bunt_safe_pooled="BUNT_DEPTH35_FULL_SAFE_JSON", belief="window",
                                         reuse_swing_from="window300", cap_rates="both"),
                      "depth35_skill": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                         bunt_success=False, bunt_skill=True, safe_skill=True,
                                         bunt_safe_pooled="BUNT_DEPTH35_SAFE_JSON", belief="window",
                                         reuse_swing_from="window300", cap_rates="both"),
                      # D229 (Thomas): the sweep's other points (bunt-for-a-hit average safe 0.33 and 0.42)
                      **{f"safe{t}": dict(alignment="ALIGNMENT_MODEL_RECENT_FILE", zone="TEST3_ONE_BELIEF_PKL",
                                          bunt_success=False, bunt_skill=True,
                                          bunt_safe_pooled=f"BUNT_SAFE_T{t}_JSON", belief="window",
                                          reuse_swing_from="window300", cap_rates="both") for t in (33, 42)}}
MDP_PARTIAL_DIR = DERIVED_DIR / "mdp_partial"     # per-hitter saves while the rewards run (resume)
POLICIES_CSV = PHASE3_RESULTS_DIR / "policies_validation.csv"        # one row per hitter (3d)
POLICIES_NPZ = DERIVED_DIR / "policies_validation.npz"                # optimal policy arrays and W per hitter
POLICIES_JSON = PHASE3_RESULTS_DIR / "policies_validation.json"
# D194 (Thomas): squeezes are out of scope (a different strategy), so no bunt action in Phase 1's squeeze situations:
# a runner on third with 0 or 1 out (bunts.situation). The simulator also mis-valued bunts in four of them.
GATE_JSON = PHASE3_RESULTS_DIR / "validation_gate.json"            # 3.7 environment validation
GATE_HITTERS_CSV = PHASE3_RESULTS_DIR / "validation_gate_hitters.csv"
GATE_AGREEMENT_CSV = PHASE3_RESULTS_DIR / "agreement_by_state.csv"   # D193: followed the model vs. not, by state
GATE_RARE_BUNTER_RATE = 0.01               # "rarely bunting" hitters for the never-bunt check (2026 attempt rate below this)
GATE_SIM_SEED = 0                          # belief-dynamics simulation seed
BUNT_SQUEEZE_STATES = ("__3 0", "1_3 0", "_23 0", "123 0", "__3 1", "1_3 1", "_23 1", "123 1")   # D194
# D205 (Thomas): also no bunt action in base-out states with fewer than BUNT_THIN_MIN real 2023-25 bunt-attempt PAs
# (results/phase3/bunt_counts_by_state.csv): _23 2 (19) and 123 2 (6).
BUNT_THIN_MIN = 25
BUNT_THIN_STATES = ("_23 2", "123 2")
BUNT_DISALLOWED_STATES = BUNT_SQUEEZE_STATES + BUNT_THIN_STATES
# D245 (Thomas, D244 option 1): versions named <base>_no3 also have no bunt with a runner on third and two outs, so no bunt
# whenever third is occupied. Only the allowed actions change: they read the base version's rewards and hitters.
BUNT_THIRD_TWO_OUT_STATES = ("__3 2", "1_3 2")
# D255 (Thomas): power (barrel rate in the ball-in-play model) and the lineup behind the hitter (his own run values), in full credit
# (the main version) and own record. The swing rewards change, so full credit computes both actions and own record reuses its swings.
POWER_LINEUP_PKL = PHASE3_RESULTS_DIR / "power_lineup.pkl"
for _v, _reuse in (("depth35_full", None), ("depth35_skill", "depth35_full_pl")):
    MDP_VERSION_PIECES[f"{_v}_pl"] = dict(MDP_VERSION_PIECES[_v], power_lineup=True, reuse_swing_from=_reuse)
    MDP_INPUTS_FILE[f"{_v}_pl"] = DERIVED_DIR / f"mdp_inputs_{_v}_pl.npz"
    MDP_HITTERS_FILE[f"{_v}_pl"] = DERIVED_DIR / f"mdp_hitters_{_v}_pl.parquet"
# D253: the weaker, two-way third-base reaction (each hitter's own starting depth, same-hitter slopes) on top of power and lineup; only
# the bunt rewards differ from depth35_full_pl
BUNT_WEAK_FULL_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_weak_full_safe.json"
DEPTH_OWN_CSV = PHASE3_RESULTS_DIR / "depth_own_hitters.csv"                 # per batter: depth_s (mean sqrt(b_f)), depth_u (feet)
MDP_VERSION_PIECES["depth35_full_plw"] = dict(MDP_VERSION_PIECES["depth35_full_pl"], bunt_safe_pooled="BUNT_WEAK_FULL_SAFE_JSON",
                                              own_depth=True, reuse_swing_from="depth35_full_pl")
MDP_INPUTS_FILE["depth35_full_plw"] = DERIVED_DIR / "mdp_inputs_depth35_full_plw.npz"
MDP_HITTERS_FILE["depth35_full_plw"] = DERIVED_DIR / "mdp_hitters_depth35_full_plw.parquet"
# D257 (Thomas): the main model's memory is 200 PAs. b_f = the last-200-PA share, rho_f = 1/200, and every piece that responds to b_f (zone
# mix, alignment, third-base depth and the safe levels that go with it) is refitted on that share (scripts/phase3_window200_fits.py).
W200_DIR = PHASE3_RESULTS_DIR / "w200"
ALIGNMENT_MODEL_RECENT_W200_FILE = W200_DIR / "alignment_model_recent_2026.pkl"
TEST3_ONE_BELIEF_W200_PKL = W200_DIR / "zone_mix_one_belief_2023_2025.pkl"
BUNT_DEPTH35_SAFE_W200_JSON = W200_DIR / "bunt_depth35_safe.json"
BUNT_DEPTH35_FULL_SAFE_W200_JSON = W200_DIR / "bunt_depth35_full_safe.json"
BUNT_SAFE_SKILL_W200_CSV = W200_DIR / "bunt_safe_skill.csv"
for _v, _safe, _reuse in (("depth35_full", "BUNT_DEPTH35_FULL_SAFE_W200_JSON", None), ("depth35_skill", "BUNT_DEPTH35_SAFE_W200_JSON", "depth35_full_pl200")):
    MDP_VERSION_PIECES[f"{_v}_pl200"] = dict(MDP_VERSION_PIECES[f"{_v}_pl"], window=200, alignment="ALIGNMENT_MODEL_RECENT_W200_FILE",
                                             zone="TEST3_ONE_BELIEF_W200_PKL", bunt_safe_pooled=_safe, safe_skill_csv="BUNT_SAFE_SKILL_W200_CSV",
                                             reuse_swing_from=_reuse)
    MDP_INPUTS_FILE[f"{_v}_pl200"] = DERIVED_DIR / f"mdp_inputs_{_v}_pl200.npz"
    MDP_HITTERS_FILE[f"{_v}_pl200"] = DERIVED_DIR / f"mdp_hitters_{_v}_pl200.parquet"
NO3_BASES = ("depth35_full", "depth35_safe", "depth35_skill", "depth35_full_pl", "depth35_skill_pl", "depth35_full_plw", "depth35_full_pl200",
             "depth35_skill_pl200")
for _v in NO3_BASES:
    MDP_VERSION_PIECES[f"{_v}_no3"] = dict(MDP_VERSION_PIECES[_v], no_bunt_extra=BUNT_THIRD_TWO_OUT_STATES)
    MDP_INPUTS_FILE[f"{_v}_no3"] = MDP_INPUTS_FILE[_v]
    MDP_HITTERS_FILE[f"{_v}_no3"] = MDP_HITTERS_FILE[_v]


def belief_window(version: str) -> int:
    """How many past PAs the opponent remembers in this MDP version (D208: 300; D257: 200). rho_f = 1 / window."""
    return int(MDP_VERSION_PIECES.get(version, {}).get("window", TEST1_RESPONSE_BELIEF_WINDOW))


def no_bunt_states(version: str) -> tuple:
    """Base-out states with no bunt action in this MDP version."""
    return BUNT_DISALLOWED_STATES + tuple(MDP_VERSION_PIECES.get(version, {}).get("no_bunt_extra", ()))


# D199 / D204 / D205: the season's highest bunt-attempt rate among hitters with >= BUNT_CAP_MIN_PAS regular-season PAs,
# plus BUNT_CAP_MARGIN (percentage points), caps each hitter's discounted bunt rate (constrained MDP, a bunt price).
BUNT_CAP_MIN_PAS = 200
BUNT_CAP_MARGIN = 0.02
BUNT_CAP_TOL = 1e-4                        # bisection stops when the bunt price's bracket is this narrow (runs)
# D233: for capped hitters, a search over priced optimal and myopic policies at these many prices (geometric from
# CAP_SEARCH_MIN_PRICE runs per bunt to a price no bunt can pay), best single policy or two-policy mix meeting both caps
CAP_SEARCH_PRICES = 60
CAP_SEARCH_MIN_PRICE = 1e-4
DP_TIE_TOL = 1e-12                       # Q differences this small are ties (policy iteration keeps the current action)
DP_VI_EPS = 1e-6                           # value iteration's epsilon (runs), Puterman's stopping rule
LONG_RUN_EPS = 1e-6                       # D218: Abel-limit weight for the long-run distribution from a start (rho = 1/300 mixes over ~1e3-1e4 PAs)
MDP_INPUTS_JSON = {"validation": PHASE3_RESULTS_DIR / "mdp_inputs_validation.json",
                   "final": PHASE3_RESULTS_DIR / "mdp_inputs_final.json",
                   "window300": PHASE3_RESULTS_DIR / "mdp_inputs_window300.json",
                   "window300_skill": PHASE3_RESULTS_DIR / "mdp_inputs_window300_skill.json",
                   "window300_volume": PHASE3_RESULTS_DIR / "mdp_inputs_window300_volume.json",
                   "speed_safe": PHASE3_RESULTS_DIR / "mdp_inputs_speed_safe.json",
                   "pooled_safe": PHASE3_RESULTS_DIR / "mdp_inputs_pooled_safe.json",
                   "situation_safe": PHASE3_RESULTS_DIR / "mdp_inputs_situation_safe.json",
                   "sacrifice_safe": PHASE3_RESULTS_DIR / "mdp_inputs_sacrifice_safe.json",
                   "midpoint_safe": PHASE3_RESULTS_DIR / "mdp_inputs_midpoint_safe.json",
                   "depth_safe": PHASE3_RESULTS_DIR / "mdp_inputs_depth_safe.json", "depth35_safe": PHASE3_RESULTS_DIR / "mdp_inputs_depth35_safe.json", "depth35_full": PHASE3_RESULTS_DIR / "mdp_inputs_depth35_full.json", "depth35_skill": PHASE3_RESULTS_DIR / "mdp_inputs_depth35_skill.json",
                   "safe33": PHASE3_RESULTS_DIR / "mdp_inputs_safe33.json", "safe42": PHASE3_RESULTS_DIR / "mdp_inputs_safe42.json"}


for _v in ("depth35_full_pl", "depth35_skill_pl", "depth35_full_plw", "depth35_full_pl200", "depth35_skill_pl200"):    # D253-D257
    MDP_INPUTS_JSON[_v] = PHASE3_RESULTS_DIR / f"mdp_inputs_{_v}.json"


def version_file(path, version: str):
    """A results path for an MDP version: the validation version keeps the original names (D191-D198); others get a
    `_<version>` suffix, e.g. policies_window300.csv for policies_validation.csv."""
    if version == "validation":
        return path
    return path.with_name(path.name.replace("_validation", f"_{version}") if "_validation" in path.name
                          else f"{path.stem}_{version}{path.suffix}")
# D195 (Thomas, option 1): D171's bias check of design (c). A few hitters solved with BOTH beliefs in the state (b_s moves
# at RHO_S too), b_s on the same 0-0.5 grid in 0.005 steps as b_f (101 x 101 belief pairs, nothing truncated).
BUNT_SUCCESS_JSON = PHASE3_RESULTS_DIR / "bunt_success_fit.json"   # D212: bunt-success adjustments by b_f and speed
# D217 (Thomas, replaces D212's slopes): P(fair) per attempt = the league cell shifted by a per-batter skill, shrunk to the
# league by empirical Bayes; P(safe | fair) = the cells' state x speed tercile x alignment only.
BUNT_SKILL_GH_NODES = 40
BUNT_SKILL_CSV = PHASE3_RESULTS_DIR / "bunt_skill.csv"
BUNT_SKILL_JSON = PHASE3_RESULTS_DIR / "bunt_skill.json"
# D221 (Thomas, D220 option 2): the skill prior's mean depends on the batter's bunt-attempt rate, so non-bunters get the
# skill the data imply at zero bunting instead of the bunters' mean.
BUNT_SKILL_VOLUME_CSV = PHASE3_RESULTS_DIR / "bunt_skill_volume.csv"
BUNT_SKILL_VOLUME_JSON = PHASE3_RESULTS_DIR / "bunt_skill_volume.json"
BUNT_SPEED_SLOPES_JSON = PHASE3_RESULTS_DIR / "bunt_speed_slopes.json"   # D223: P(safe) by speed, bunts vs. grounders
BUNT_SPEED_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_speed_safe.json"       # D223: bunt-for-hit P(safe) rising with speed
BUNT_POOLED_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_pooled_safe.json"     # D224: one P(safe) for sacrifices and bunts for a hit
BUNT_SITUATION_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_situation_safe.json"   # D225: D224 with a safe level per situation
BUNT_SACRIFICE_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_sacrifice_safe.json"   # D226: one safe level fit on sacrifices only
BUNT_MIDPOINT_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_midpoint_safe.json"     # D227: bunt-for-hit level halfway (log-odds)
BUNT_DEPTH_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_depth_safe.json"     # D238: midpoint's averages, third-base depth by b_f
BUNT_DEPTH35_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_depth35_safe.json"   # D238: the same with the stronger slope below
BUNT_DEPTH35_FULL_SAFE_JSON = PHASE3_RESULTS_DIR / "bunt_depth35_full_safe.json"   # D240: the same, observed safe level (0.506)
BUNT_SAFE_SKILL_JSON = PHASE3_RESULTS_DIR / "bunt_safe_skill.json"       # D240: per-batter safe skill on bunts for a hit
BUNT_SAFE_SKILL_CSV = PHASE3_RESULTS_DIR / "bunt_safe_skill.csv"
BUNT_DEPTH_STRONG_PER_10FT = 0.35         # D237: slope of D237's full depth prediction on slow third-base-lane grounders
BUNT_SPEED_SLOPE_SLOW = 0.189              # D236 (Thomas): log-odds of safe per ft/s, grounders under 60 mph, 2023-25 (D234)
# D229 (Thomas): a sweep of the bunt-for-a-hit safe rate; each point's level is set so its average predicted safe rate
# over the real 2023-25 bunt-for-a-hit fair bunts equals the target. Version safe33 -> BUNT_SAFE_T33_JSON, etc.
BUNT_SAFE_SWEEP_TARGETS = (0.33, 0.42)
def bunt_target_safe_json(target: float):
    return PHASE3_RESULTS_DIR / f"bunt_safe_t{round(target * 100)}.json"
BUNT_SAFE_T33_JSON = bunt_target_safe_json(0.33)
BUNT_SAFE_T42_JSON = bunt_target_safe_json(0.42)
BOTH_BELIEFS_N_HITTERS = 3                # the first 3 validation hitters = D194's --quick test hitters (Crow-Armstrong first)
BOTH_BELIEFS_EXTRA_BATTERS = (666152, 696285)   # Thomas: also David Hamilton (D196) and Jacob Young (D197)
BOTH_BELIEFS_PARTIAL_DIR = DERIVED_DIR / "mdp_partial" / "both_beliefs"   # one file per (hitter, b_s grid point), resume
BOTH_BELIEFS_CSV = PHASE3_RESULTS_DIR / "both_beliefs_check.csv"
BOTH_BELIEFS_JSON = PHASE3_RESULTS_DIR / "both_beliefs_check.json"

# --- 2.4: Phase 2 outputs (figures and the estimates table) ---
PHASE2_ALIGNMENT_BY_BF_CSV = PHASE2_RESULTS_DIR / "alignment_by_b_f.csv"
PHASE2_ZONES_BY_BF_CSV = PHASE2_RESULTS_DIR / "zones_by_b_f.csv"
PHASE2_ESTIMATES_CSV = PHASE2_RESULTS_DIR / "phase2_estimates.csv"

# --- Test 3 (D186): pitchers' zone mix on b_s and the gap d, pooled with season dummies, batter-group jackknife ---
TEST3_JACKKNIFE_GROUPS = 20                # batter groups for the delete-a-group jackknife (penalty fixed at the main fit's)
TEST3_EFFECT_SAMPLE = 200_000              # fitting pitches used for the zone-share contrasts (seeded)
TEST3_SLOPE_STEP = 0.01                    # b_f step for the average slope
TEST3_MAIN_PKL = PHASE2_RESULTS_DIR / "zone_mix_test3_2023_2025.pkl"
TEST3_JSON = PHASE2_RESULTS_DIR / "test3_2023_2025.json"
TEST3_JACKKNIFE_PARTIAL = PHASE2_RESULTS_DIR / "test3_jackknife_partial.json"
TEST3_LOG = PHASE2_RESULTS_DIR / "test3.log"
TEST3_PENALTY_CHECK_JSON = PHASE2_RESULTS_DIR / "test3_penalty_check.json"
# D212: one-belief zone mix (b = last-300-PA bunt share - b0), fit on 2023-25 (D204: pitch pieces stay on 2023-25)
TEST3_ONE_BELIEF_PKL = PHASE2_RESULTS_DIR / "zone_mix_one_belief_2023_2025.pkl"
TEST3_ONE_BELIEF_JSON = PHASE2_RESULTS_DIR / "test3_one_belief.json"
TEST3_RAW_BINS_CSV = PHASE2_RESULTS_DIR / "test3_raw_bins.csv"     # D214: raw zone shares by b_f bin, 2023-25
# D215 (Thomas): within-hitter zone mix (batter indicators) and jackknife CIs, queued after the window300 rebuild
TEST3_FE_HOLDOUT = 0.2                     # share of random PAs held out to tune C for the within-hitter model
TEST3_CHECK_B_INSIDE = 0.1                 # a b_f inside the data: about 0.4% of 2023-25 pitches lie above it, 15 batters (D214)
TEST3_CHECKS_JSON = PHASE2_RESULTS_DIR / "test3_checks.json"
TEST3_CHECKS_PARTIAL = PHASE2_RESULTS_DIR / "test3_checks_partial.json"   # D187: contrasts at C = 10 vs. the tuned C

# --- Test 2 (D175): alignment effect on reaching safely, grounders and fair bunts; gives m ---
TEST2_LANE_DEG = 30.0                      # B3: 3B lane below -30 degrees, 1B lane above +30 (D156)
TEST2_SAFE_EVENTS = HIT_EVENTS + ("field_error", "fielders_choice")   # reach with no out (D175; as D130's bunt "safe")
TEST2_GROUNDERS_FILE = DERIVED_DIR / "test2_grounders.parquet"
TEST2_BUNTS_FILE = DERIVED_DIR / "test2_bunts.parquet"
TEST2_ROWS_JSON = PHASE2_RESULTS_DIR / "test2_rows.json"
TEST2_XBA_BINS = 50                        # D180: league-quantile bins for each hitter's earlier xBA distribution
TEST2_XBA_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)   # D180: the hitter's percentiles entered in the grounder model
TEST2_K_DIAGNOSTIC_BINS = (3, 5, 10, 20, 50)   # D181: fitted prior strength by number of bins (a diagnostic)
TEST2_K_FIT_BINS = 5                       # D182 (Thomas): the xBA blend strength is fitted on 5 equal-mass bins
TEST2_PROFILE_FILE = DERIVED_DIR / "test2_grounders_profile.parquet"
TEST2_PROFILE_JSON = PHASE2_RESULTS_DIR / "test2_profile.json"
TEST2_PARAM_DRAWS = 1000                  # coefficient draws (clustered covariance) for the P(safe) changes and m
TEST2_FALLBACK_M = (1, 2, 4)               # PLAN's approved sweep if the bunt effect can't be pinned down
TEST2_JSON = PHASE2_RESULTS_DIR / "test2_2023_2025.json"                 # run 1 (D177; post-swing controls)
TEST2_PRESWING_JSON = PHASE2_RESULTS_DIR / "test2_preswing_2023_2025.json"   # run 2 (D180-D183; pre-swing controls)
# D163 plan B: batter fixed-effects robustness check over TEST1_RHO_GRID_EXTENDED (plus a no-b baseline)
FE_TIMING_RHO = 0.0005                     # the first, timed fit
FE_MAX_FIT_SECONDS = 600                   # if the timed fit takes longer, stop and bring the cost to Thomas
FE_PROFILE_CSV = PHASE2_RESULTS_DIR / "test1_batter_fe.csv"
FE_PROFILE_JSON = PHASE2_RESULTS_DIR / "test1_batter_fe.json"
SPRAY_RADIUS_BINS = 10               # ground balls split into deciles of pickup distance from home (hc units)

# --- Reproducibility (CLAUDE.md, "Coding standards") -------------------------------------
SEEDS = tuple(range(20))              # learning curves use seeds 0-19

# --- Phase 3: the final 2026 test with rolling inputs (D261) ---
ROLLING_BLOCK_PAS = 10                    # xwOBA, swing shifts, bunt skills and barrel rate refresh every 10 of the hitter's PAs (Thomas)
ROLLING_B_NODES = (0, 1, 3, 7, 14, 25, 45, 70, 100)   # b_f grid points with exact rewards; the rest by spline
ROLLING_INPUTS_FILE = DERIVED_DIR / "rolling_inputs_2026.parquet"
ROLLING_BLOCKS_FILE = DERIVED_DIR / "rolling_blocks_2026.parquet"

# --- Phase 7: playoff series (D263-D264) ---
PHASE7_RESULTS_DIR = RESULTS_DIR / "phase7"
SERIES_PAS = 28                           # fixed length: 7 games x about 4 PAs (Thomas)
SERIES_GAMMA = 1.0                        # no discounting inside the series (Thomas)
SERIES_MEMORIES = (5, 10, 25, 50, 100)    # how many past PAs the playoff opponent remembers (Thomas); rho = 1 / memory
SERIES_MEMORY_REF = 200                   # the season model's memory, as the comparison point
SERIES_B_MAX = 1.0                        # belief grid top for the series: short memories pass 0.5 after a few bunts
SERIES_BELIEFS_FILE = DERIVED_DIR / "beliefs_window_series.parquet"   # last-N-PA bunt shares, regular-season PAs (as BELIEFS_WINDOW_FILE)
SERIES_LOGIT_PRIOR_SDS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)         # log-odds: prior SDs of the postseason's departure from the regular season
SERIES_SWING_PRIOR_SDS = (0.0025, 0.005, 0.01, 0.02, 0.04)             # runs per PA, the same for swing-away values
SERIES_B_NODES = (0, 1, 3, 7, 14, 25, 45, 70, 100, 150, 200)           # points of the 0-to-1 belief grid with exact rewards; the rest by spline
SERIES_EXACT_MEMORIES = (5, 10)          # D267: memories solved exactly, the last N actions in the state (2^N histories)
SERIES_SIMS = 20000                       # simulated series per hitter in the check against the true last-N-PA share
SERIES_SEED = 0

# --- Phase 8: sensitivity, player table, map, figures (D268) ---
PHASE8_RESULTS_DIR = RESULTS_DIR / "phase8"
FINAL_RESULTS_DIR = RESULTS_DIR / "final"
PHASE8_BUNT_CUTS = (0.01, 0.02, 0.035)    # runs taken off every bunt's expected value (G1; Thomas kept the proposed cuts)
MAP_SPEEDS = (25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0)          # ft/s, made-up hitters for the speed x xwOBA map
MAP_XWOBAS = (0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40)
MAP_SLOT = 6                              # their lineup slot (base-out mix and game situations): the middle of the order
PLANNING_MEANINGFUL = 0.5                 # runs per 600 PAs: a planning value at least this large counts as meaningful for H1

# --- Phase 4 ---
PHASE4_RESULTS_DIR = RESULTS_DIR / "phase4"
PHASE4_VERSION = "depth35_full_pl200_no3" # the main MDP version (D257, approved by Thomas 2026-12-03; before: depth35_full_no3); scripts take --version to use another
PHASE4_CHOICES_JSON = PHASE4_RESULTS_DIR / "choices.json"                  # numbers behind the simulation, D1-D3 and E1 choices
PHASE4_CANDIDATES_CSV = PHASE4_RESULTS_DIR / "candidate_hitters.csv"
PHASE4_WRONG_MODELS_CSV = PHASE4_RESULTS_DIR / "wrong_model_planners.csv"
# Candidates for D1 (not yet chosen): Tovar, W. Castro, Burger, Raley, Hamilton, J. Rodriguez, Witt
PHASE4_CANDIDATES = (678662, 650489, 669394, 670042, 666152, 677594, 677951)
PHASE4_TIMING_PAS = {"rebuild": 300, "cached_simulate": 5_000, "env": 200_000, "exact_endings": 200_000}
PHASE4_TIMING_SEED = 0
PHASE4_EPSILONS = (0.05, 0.1, 0.2)        # exploration rates compared in the budget estimate
PHASE4_BUDGETS = (10**5, 10**6, 10**7, 10**8, 10**9)                        # PAs
PHASE4_START_B_MAX = 0.2                  # episodes variant: starting b_f uniform on the grid from 0 to this
PHASE4_WRONG_RHO_FACTORS = (1 / 3, 3)     # PLAN E1's examples
PHASE4_WRONG_RESPONSE_FACTORS = (0, 0.5, 2)
# Thomas's Phase 4 choices (2026-12-03, D272): pitch by pitch with stored pieces; 30 hitters; alpha = 1/n^0.8; epsilon 0.1;
# starting values 0 if affordable; 600-PA episodes starting at b_f in [0, 0.2]; learned = within 0.1 runs per 600 PAs and staying
Q_OMEGA = 0.8
Q_EPSILON = 0.1
LEARNED_GAP = 0.1                         # runs per 600 PAs (D3, option A)
PHASE4_HITTERS = (802415, 676609, 676356, 695578, 664761, 666152, 696285, 682928, 671277, 668930, 691718, 694212, 680777,
                  669224, 670764, 670770, 623168, 663968, 664983, 656537, 666023, 607208, 677594, 621439, 677951, 678882,
                  680977, 514888, 670042, 592450)
PILOT_HITTER = 670042                     # Luke Raley: the cap doesn't bind, and planning ahead is worth 1.44 runs
PILOT_SEEDS = (100, 101, 102)             # outside SEEDS
PILOT_CHECKPOINTS = tuple(600 * round(x * 10**6 / 600) for x in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 50, 70, 100))   # PAs
PILOT_WORKERS = 12
PILOT_CSV = PHASE4_RESULTS_DIR / "pilot.csv"
PILOT_RATES_CSV = PHASE4_RESULTS_DIR / "pilot_rates.csv"
PILOT_OMEGAS = (0.5, 0.6, 0.7)            # learning-rate powers compared with Q_OMEGA = 0.8 after the first pilot
PILOT_OMEGA_ZERO = 0.6                    # the one also tried from zeros
# The full run (Thomas, D275): 30 hitters, SEEDS, both learners, 100 million PAs; cap-bound hitters also with the bunt price
Q_RUN_PAS = 100_000_200                   # a whole number of 600-PA episodes
Q_RUN_CHECKPOINTS = tuple(600 * round(x * 10**6 / 600) for x in
                          (0.1, 0.2, 0.5, 1, 2, 3, 5, 7.5, 10, *range(15, 101, 5)))                                      # PAs
Q_RUN_UNITS_PER_GROUP = 3                 # a unit is one hitter x reward (plain or priced), 2 learners x 20 seeds = 40 runs
Q_RUN_SAVE_PAS = 999_600                  # save the full state (tables, counts, random generator) about every million PAs
Q_RUN_DIR = DERIVED_DIR / "q_runs"        # per version: one state file and one csv per group
Q_CURVES_CSV = PHASE4_RESULTS_DIR / "q_curves.csv"                                                                   # all runs
Q_RUN_JSON = PHASE4_RESULTS_DIR / "q_run.json"
PHASE4_TIE = 1e-6                         # runs per 600 PAs; closer than this counts as a tie (phase4_analysis.py)
# The coarse learner (Thomas, D278): Q-learning that sees only which range of b_f it is in. Lower ends of the ranges; the pilot
# compares four sets on four kinds of hitter, seeds outside SEEDS. Rule, fixed before the pilot: the lowest mean loss at the
# last checkpoint, averaged over the four hitters.
COARSE_PILOT_EDGES = {
    "6 ranges": (0, 0.015, 0.04, 0.08, 0.15, 0.25),
    "10 ranges": (0, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3),
    "11 ranges, equal 0.02": (0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2),
    "20 ranges": (0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4)}
COARSE_PILOT_HITTERS = (668930, 676609, 670042, 691718)       # Turang (optimum: never), Caballero 3%, Raley 11%, Crow-Armstrong (heavy)
COARSE_PILOT_SEEDS = (100, 101, 102, 103, 104)
COARSE_PILOT_PAS = 49_999_800
COARSE_PILOT_CSV = PHASE4_RESULTS_DIR / "pilot_coarse.csv"
COARSE_CHOICE = "10 ranges"               # picked by the rule above from the pilot (D279)
COARSE_EDGES = COARSE_PILOT_EDGES[COARSE_CHOICE]
