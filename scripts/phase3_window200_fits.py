"""D257 (Thomas): the pieces that respond to b_f, refitted with b_f = the bunt share over the last 200 PAs (main model's memory).

Runs the existing fitting scripts unchanged with the belief window set to 200 and every output sent to results/phase3/w200/:
  phase2_test1_save_recent   the end-of-2026 alignment draw (last 28 days with games; that window is kept, D211)
  phase2_test3_one_belief    the pitch-zone mix (2023-25)
  phase3_corner_depth        third-base depth by speed, xwOBA and sqrt(b_f) (2023-25)
  phase3_bunt_depth_safe     P(safe) with depth, 0.035 per foot (--strong), levels refitted
  phase3_bunt_safe_skill     full credit's level and each hitter's own safe record
The 300-PA files are not touched; their hashes are checked before and after. Usage: python scripts/phase3_window200_fits.py
"""
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402

MAIN = config.PHASE3_RESULTS_DIR
KEEP = [config.ALIGNMENT_MODEL_RECENT_FILE, config.ALIGNMENT_MODEL_RECENT_JSON, config.TEST3_ONE_BELIEF_PKL, config.TEST3_ONE_BELIEF_JSON, MAIN / "corner_depth.json",
        config.BUNT_DEPTH35_SAFE_JSON, config.BUNT_DEPTH35_FULL_SAFE_JSON, config.BUNT_SAFE_SKILL_CSV, config.BUNT_SAFE_SKILL_JSON]
# GitHub copy: the 300-PA files are hashed only to prove this run leaves them alone. A fresh rebuild never makes them,
# so a missing one is skipped (nothing to protect).
digest = lambda: {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p in KEEP if p.exists()}


def main() -> None:
    before = digest()
    W = config.W200_DIR
    W.mkdir(exist_ok=True)
    if (MAIN / "heavy_bunters_2026.csv").exists():                             # phase3_bunt_safe_skill prints these hitters
        shutil.copy2(MAIN / "heavy_bunters_2026.csv", W)                       # (GitHub copy: may be missing, see that script)
    config.TEST1_RESPONSE_BELIEF_WINDOW = 200
    config.PHASE3_RESULTS_DIR = W
    config.ALIGNMENT_MODEL_RECENT_FILE, config.ALIGNMENT_MODEL_RECENT_JSON = config.ALIGNMENT_MODEL_RECENT_W200_FILE, W / "alignment_model_recent_2026.json"
    config.TEST3_ONE_BELIEF_PKL, config.TEST3_ONE_BELIEF_JSON = config.TEST3_ONE_BELIEF_W200_PKL, W / "test3_one_belief.json"
    config.BUNT_DEPTH_SAFE_JSON, config.BUNT_DEPTH35_SAFE_JSON = W / "bunt_depth_safe.json", config.BUNT_DEPTH35_SAFE_W200_JSON
    config.BUNT_DEPTH35_FULL_SAFE_JSON = config.BUNT_DEPTH35_FULL_SAFE_W200_JSON
    config.BUNT_SAFE_SKILL_CSV, config.BUNT_SAFE_SKILL_JSON = config.BUNT_SAFE_SKILL_W200_CSV, W / "bunt_safe_skill.json"
    import phase2_test1_save_recent as a
    import phase2_test3_one_belief as z
    import phase3_bunt_depth_safe as s
    import phase3_bunt_safe_skill as k
    import phase3_corner_depth as c
    sys.argv = [sys.argv[0], "--strong"]
    for m in (a, c, s, k, z):
        print(f"\n===== {m.__name__}", flush=True)
        m.main()
    assert digest() == before, "a 300-PA file changed"
    print("\n300-PA files unchanged")


if __name__ == "__main__":
    main()
