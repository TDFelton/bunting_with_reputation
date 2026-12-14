"""D264: the pieces that respond to b_f, refitted on regular-season data for one playoff memory N (last-N-PA bunt share).

The same five fitting scripts as scripts/phase3_window200_fits.py, unchanged, with every output sent to results/phase7/w<N>/:
alignment draw, pitch-zone mix, third-base depth, P(safe) levels (full credit and own record) and each hitter's safe skill.
--beliefs first writes the last-N shares for every memory (the season file stops at 25 PAs). The season model's files are checked
to be unchanged. The postseason then moves some of these pieces (scripts/phase7_postseason_fits.py).
Usage: python scripts/phase7_window_fits.py --beliefs, then --window 5 (10, 25, 50, 100)
"""
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from buntrl import config  # noqa: E402
from buntrl.data import PA_KEY  # noqa: E402
from buntrl.opponent import window_beliefs  # noqa: E402


def beliefs() -> None:
    h = pd.read_parquet(config.BUNT_HISTORY_FILE).sort_values(["batter", "seq"]).reset_index(drop=True)
    b0 = float(h.loc[h["season"].isin(config.SIM_FIT_SEASONS), "bunt_attempt"].mean())
    out = h[PA_KEY].copy()
    for n in (*config.SERIES_MEMORIES, config.SERIES_MEMORY_REF):
        out[f"bw_{n}"] = window_beliefs(h["batter"].to_numpy(), h["bunt_attempt"].to_numpy(), n, b0)
    old = out[PA_KEY].merge(pd.read_parquet(config.BELIEFS_WINDOW_FILE, columns=PA_KEY + ["bw_200"]), on=PA_KEY, validate="1:1")
    assert (old["bw_200"] - out["bw_200"]).abs().max() < 1e-12
    out.to_parquet(config.SERIES_BELIEFS_FILE)
    print(out.describe().iloc[:, 2:].round(4))


def main(n: int) -> None:
    from phase3_window200_fits import digest
    assert n in config.SERIES_MEMORIES
    season = digest()
    w200 = {p: hashlib.md5(p.read_bytes()).hexdigest() for p in config.W200_DIR.iterdir()}
    main_dir, W = config.PHASE3_RESULTS_DIR, config.PHASE7_RESULTS_DIR / f"w{n}"
    W.mkdir(parents=True, exist_ok=True)
    if (main_dir / "heavy_bunters_2026.csv").exists():   # GitHub copy: only printed (phase3_bunt_safe_skill); may be missing
        shutil.copy2(main_dir / "heavy_bunters_2026.csv", W)
    config.TEST1_RESPONSE_BELIEF_WINDOW = n
    config.BELIEFS_WINDOW_FILE = config.SERIES_BELIEFS_FILE
    config.PHASE3_RESULTS_DIR = W
    config.ALIGNMENT_MODEL_RECENT_FILE, config.ALIGNMENT_MODEL_RECENT_JSON = W / "alignment_model_recent_2026.pkl", W / "alignment_model_recent_2026.json"
    config.TEST3_ONE_BELIEF_PKL, config.TEST3_ONE_BELIEF_JSON = W / "zone_mix_one_belief_2023_2025.pkl", W / "test3_one_belief.json"
    config.BUNT_DEPTH_SAFE_JSON, config.BUNT_DEPTH35_SAFE_JSON = W / "bunt_depth_safe.json", W / "bunt_depth35_safe.json"
    config.BUNT_DEPTH35_FULL_SAFE_JSON = W / "bunt_depth35_full_safe.json"
    config.BUNT_SAFE_SKILL_CSV, config.BUNT_SAFE_SKILL_JSON = W / "bunt_safe_skill.csv", W / "bunt_safe_skill.json"
    import phase2_test1_save_recent as a
    import phase2_test3_one_belief as z
    import phase3_bunt_depth_safe as s
    import phase3_bunt_safe_skill as k
    import phase3_corner_depth as c
    sys.argv = [sys.argv[0], "--strong"]
    for m in (a, c, s, k, z):
        print(f"\n===== {m.__name__}", flush=True)
        m.main()
    assert w200 == {p: hashlib.md5(p.read_bytes()).hexdigest() for p in config.W200_DIR.iterdir()}, "a 200-PA file changed"
    for p, x in season.items():
        assert hashlib.md5(Path(p).read_bytes()).hexdigest() == x, f"{p} changed"
    print("\nseason files unchanged; done")


if __name__ == "__main__":
    beliefs() if "--beliefs" in sys.argv else main(int(sys.argv[sys.argv.index("--window") + 1]))
