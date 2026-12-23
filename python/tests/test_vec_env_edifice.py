"""VecEnv plays whole Edifice games: joining, Ur's pawns, the penalties."""

import numpy as np
import py7wonders
import pytest

BASE_OBSERVATION, BASE_ACTION = 309, 46
LEADERS_OBSERVATION, LEADERS_ACTION = 5 + 7 * 59 + 2 * 55, 6
EDIFICES, PENALTY_PICKS = 15, slice(29, 31)
JOINS, COST, LAST, PICKS, CERTAIN = 0, 1, 2, slice(4, 7), 10


def make(players=4, num_envs=8, seed=3, **options):
    options = {"wonder_sides": "random", "canonical_payments": True, "edifice": True} | options
    return py7wonders.VecEnv(num_envs=num_envs, players=players, seed=seed, **options)


def observe(venv):
    counts, obs, features, ids = venv.observe()
    counts = np.frombuffer(counts, np.int32)
    obs = np.frombuffer(obs, np.float32).reshape(-1, venv.observation_size)
    features = np.frombuffer(features, np.float32).reshape(-1, venv.action_size)
    return counts, obs, features, np.frombuffer(ids, np.int32)


@pytest.mark.parametrize("leaders", ["off", "random"])
@pytest.mark.parametrize("players", [3, 5, 7])
def test_games_finish_and_every_choice_is_shown(players, leaders):
    venv = make(players, num_envs=32, leaders=leaders)
    has_leaders = leaders != "off"
    obs_at = BASE_OBSERVATION + LEADERS_OBSERVATION * has_leaders
    act_at = BASE_ACTION + LEADERS_ACTION * has_leaders
    first_removed = make(players, 1, edifice=False, leaders=leaders).card_vocab_size
    rng = np.random.default_rng(0)
    finished, joined, picks = 0, 0, np.zeros(3)
    for _ in range(70):
        counts, obs, features, ids = observe(venv)
        assert np.isfinite(obs).all() and np.isfinite(features).all()
        assert ids.min() >= 1, "0 is padding, which a network cannot choose"
        assert ids.max() < venv.card_vocab_size
        assert (obs[:, obs_at : obs_at + EDIFICES].sum(axis=1) == 3).all(), "an Edifice per Age"
        edifice = features[:, act_at:]
        np.testing.assert_array_equal(ids >= first_removed, edifice[:, PICKS].any(axis=1))
        np.testing.assert_array_equal(ids == venv.card_vocab_size - 1, edifice[:, PICKS][:, [0, 2]].any(axis=1))
        joined += int(edifice[:, JOINS].sum())
        assert (edifice[edifice[:, JOINS] == 1, COST] > 0).all()
        assert (edifice[edifice[:, LAST] == 1, CERTAIN] == 1).all()
        picks += edifice[:, PICKS].sum(axis=0)
        choices = np.where(counts > 0, rng.integers(0, np.maximum(counts, 1)), -1).astype(np.int32)
        done, _, scores = venv.step(choices.tobytes())
        done = np.frombuffer(done, np.uint8) == 1
        if done.any():
            finished += int(done.sum())
            totals = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(-1, players, 7)[done]
            np.testing.assert_array_equal(totals[:, :, 6], np.frombuffer(scores, np.float32).reshape(-1, players)[done])
            np.testing.assert_array_equal(totals[:, :, :6].sum(axis=2), totals[:, :, 6])
    assert finished >= 32
    assert joined > 0
    assert (picks > 0).all(), f"Ur's Age, a card and tokens: {picks}"


@pytest.mark.parametrize("leaders", ["off", "random"])
def test_the_moves_of_one_choice_never_look_alike(leaders):
    """With leaders, a recruitment's stages may join the coming Age's Edifice too."""
    venv = make(players=5, num_envs=64, leaders=leaders)
    act_at = BASE_ACTION + LEADERS_ACTION * (leaders != "off")
    recruits_joining = 0
    rng = np.random.default_rng(1)
    for _ in range(60):
        counts, _, features, ids = observe(venv)
        if leaders != "off":
            recruits = features[:, BASE_ACTION : act_at].any(axis=1)
            recruits_joining += int((recruits & (features[:, act_at + JOINS] == 1)).sum())
        ends = np.cumsum(counts)
        for start, end in zip(ends - counts, ends):
            rows = {(int(i), row.tobytes()) for i, row in zip(ids[start:end], features[start:end])}
            assert len(rows) == end - start
        choices = np.where(counts > 0, rng.integers(0, np.maximum(counts, 1)), -1).astype(np.int32)
        venv.step(choices.tobytes())
    assert (recruits_joining > 0) == (leaders != "off")


@pytest.mark.parametrize("agent", ["greedy", "heuristic", "tuned"])
def test_the_built_in_agents_finish_games(agent):
    venv = make(num_envs=16)
    finished = 0
    for _ in range(40):
        venv.observe()
        done, _, _ = venv.step(venv.agent_choices(agent))
        finished += sum(done)
    assert finished >= 16


def test_the_other_columns_match_the_base_game():
    base, edifice = make(edifice=False), make()
    assert (base.observation_size, base.action_size) == (BASE_OBSERVATION, BASE_ACTION)
    counts, obs, features, _ = observe(edifice)
    assert edifice.edifice and not base.edifice
    stages = features[:, 1] > 0
    assert (features[~stages, BASE_ACTION:] == 0).all(), "only a stage or a pick touches an Edifice"


def test_worlds_keep_the_edifices():
    venv = make(num_envs=1)
    worlds = venv.branch([0] * 8, [0] * 8, list(range(8)))
    _, obs, _, _ = observe(worlds)
    flags = obs[:, BASE_OBSERVATION : BASE_OBSERVATION + EDIFICES]
    assert (flags == flags[0]).all()


def test_pass_gain_is_refused():
    with pytest.raises(ValueError, match="pass_gain"):
        make(pass_gain=True, canonical_payments=False)
