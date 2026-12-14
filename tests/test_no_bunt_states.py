"""D245: the _no3 versions take the bunt away whenever third base is occupied, and change nothing else."""
from buntrl import config
from buntrl.data import BASE_OUT_STATES


def test_no3_versions_have_no_bunt_with_third_occupied():
    third = {s for s in BASE_OUT_STATES if s[2] == "3"}
    for v in config.NO3_BASES:
        assert set(config.no_bunt_states(f"{v}_no3")) == third
        assert set(config.no_bunt_states(v)) == third - {"__3 2", "1_3 2"}          # the base version is untouched


def test_no3_versions_reuse_the_base_rewards():
    for v in config.NO3_BASES:
        assert config.MDP_INPUTS_FILE[f"{v}_no3"] == config.MDP_INPUTS_FILE[v]
        assert config.MDP_HITTERS_FILE[f"{v}_no3"] == config.MDP_HITTERS_FILE[v]
        extra = {k: x for k, x in config.MDP_VERSION_PIECES[f"{v}_no3"].items() if k != "no_bunt_extra"}
        assert extra == config.MDP_VERSION_PIECES[v]
        assert config.version_file(config.POLICIES_CSV, f"{v}_no3") != config.version_file(config.POLICIES_CSV, v)
