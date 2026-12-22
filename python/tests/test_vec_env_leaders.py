"""VecEnv plays whole Leaders games: the draft, every recruitment, the cards."""

import numpy as np
import py7wonders
import pytest

BASE_OBSERVATION, BASE_ACTION = 309, 46
LEADERS = 55
LEADER_BLOCK = 6  # leader flag, keep, recruit, entomb, cost, points now


def make(players=4, num_envs=8, seed=3, **options):
    options = {"wonder_sides": "random", "canonical_payments": True, "leaders": "expert"} | options
    return py7wonders.VecEnv(num_envs=num_envs, players=players, seed=seed, **options)


def observe(venv):
    counts, obs, features, ids = venv.observe()
    counts = np.frombuffer(counts, np.int32)
    obs = np.frombuffer(obs, np.float32).reshape(-1, venv.observation_size)
    features = np.frombuffer(features, np.float32).reshape(-1, venv.action_size)
    return counts, obs, features, np.frombuffer(ids, np.int32)


def tuned(venv):
    return venv.agent_choices("tuned")


@pytest.mark.parametrize("players", [3, 5, 7])
def test_games_finish_and_every_input_is_finite(players):
    venv = make(players)
    first_leader = venv.card_vocab_size - LEADERS
    rng = np.random.default_rng(0)
    finished, phases = 0, set()
    for step in range(120):
        counts, obs, features, ids = observe(venv)
        assert np.isfinite(obs).all() and np.isfinite(features).all()
        assert ids.min() >= 1 and ids.max() < venv.card_vocab_size
        # An action plays a leader exactly when its id is one.
        np.testing.assert_array_equal(features[:, BASE_ACTION] == 1.0, ids >= first_leader)
        phases |= set(np.flatnonzero(obs[:, BASE_OBSERVATION : BASE_OBSERVATION + 4].any(axis=0)))
        choices = np.where(counts > 0, rng.integers(0, np.maximum(counts, 1)), -1).astype(np.int32)
        done, _, scores = venv.step(choices.tobytes())
        done = np.frombuffer(done, np.uint8)
        if done.any():
            finished += int(done.sum())
            totals = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(-1, players, 7)
            scores = np.frombuffer(scores, np.float32).reshape(-1, players)
            np.testing.assert_array_equal(totals[done == 1][:, :, 6], scores[done == 1])
            np.testing.assert_array_equal(totals[done == 1][:, :, :6].sum(axis=2), scores[done == 1])
    assert finished >= 8
    assert phases == {0, 1, 2, 3}, "cards, draft, recruitment and a board's leader power"


def test_the_draft_offers_the_hand_and_the_kept_leader_is_held():
    venv = make(num_envs=1)
    first_leader = venv.card_vocab_size - LEADERS
    counts, obs, _, ids = observe(venv)
    assert counts.tolist() == [4, 4, 4, 4]
    own_hand = BASE_OBSERVATION + 5 + 7 * (LEADERS + 4)
    draft = np.flatnonzero(obs[0, own_hand + LEADERS :])
    assert sorted(ids[:4] - first_leader) == draft.tolist()
    venv.step(np.zeros(4, np.int32).tobytes())
    counts, obs, _, _ = observe(venv)
    assert counts.tolist() == [3, 3, 3, 3]
    assert np.flatnonzero(obs[0, own_hand : own_hand + LEADERS]).tolist() == [ids[0] - first_leader]


def test_branches_keep_the_viewers_leaders_and_what_they_saw():
    venv = make(players=3, num_envs=1)
    first_leader = venv.card_vocab_size - LEADERS
    seen = set()
    for _ in range(4):
        counts, _, _, ids = observe(venv)
        seen |= set(ids[: counts[0]].tolist())
        venv.step(tuned(venv))
    worlds = venv.branch([0] * 40, [0] * 40, list(range(40)))
    counts, obs, _, _ = observe(worlds)
    own_hand = BASE_OBSERVATION + 5 + 7 * (LEADERS + 4)
    hands = obs[:, own_hand : own_hand + LEADERS].reshape(40, 3, LEADERS)
    assert (hands[:, 0] == hands[0, 0]).all(), "the viewer's own leaders never change"
    assert (hands[:, 1] != hands[0, 1]).any(), "the others' are redrawn"
    assert (hands.sum(axis=(1, 2)) == 12).all()
    # The viewer saw 4 + 3 + 2 of the 12 leaders in play (their first hand comes
    # back in round 4): all of them are held in every world.
    assert len(seen) == 9
    held = hands.sum(axis=1)
    assert (held[:, [leader - first_leader for leader in seen]] == 1).all()
    assert len({tuple(np.flatnonzero(world)) for world in held}) > 1, "the three unseen ones vary"


def test_a_fresh_deal_redraws_the_draft():
    venv = make(num_envs=1)
    worlds = venv.branch([0] * 8, [0] * 8, list(range(8)), deal=True)
    _, obs, _, _ = observe(worlds)
    assert len({row.tobytes() for row in obs[::4]}) == 8
    venv.step(tuned(venv) if venv.observe() else None)
    with pytest.raises(ValueError, match="very start"):
        venv.branch([0], [0], [0], deal=True)


def test_the_base_columns_match_the_base_game():
    base = make(leaders="off")
    assert (base.observation_size, base.action_size) == (BASE_OBSERVATION, BASE_ACTION)
    leaders = make()
    assert leaders.action_size == BASE_ACTION + LEADER_BLOCK
    assert leaders.card_vocab_size == base.card_vocab_size + LEADERS


def test_a_random_deck_deals_both():
    def dealt(leaders):
        venv = make(num_envs=64, leaders=leaders)
        ids = observe(venv)[3] - (venv.card_vocab_size - LEADERS)
        return ids.reshape(64, -1).max(axis=1) >= 40  # the Expert leaders are 40 to 54

    assert not dealt("standard").any()
    assert dealt("expert").all()
    assert 16 <= dealt("random").sum() <= 48


def test_options_that_do_not_fit_together_are_refused():
    with pytest.raises(ValueError, match="leaders takes"):
        make(leaders="yes")
    with pytest.raises(ValueError, match="pass_gain"):
        make(pass_gain=True)
    with pytest.raises(ValueError, match="GPU engine"):
        make().export_states()
