"""Smoke tests for the py7wonders Python bindings.

Run with:
    uv run pytest python/test_bindings.py -v
or:
    uv run python python/test_bindings.py
"""

import py7wonders


def test_env_creation():
    env = py7wonders.SevenWondersEnv(players=7, seed=42)
    assert env.num_players == 7
    assert env.age is None  # not started
    assert not env.is_done()


def test_reset_and_observation():
    env = py7wonders.SevenWondersEnv(players=3, seed=1)
    obs_list = env.reset()
    assert len(obs_list) == 3
    assert env.age == "I"
    assert env.turn == 1

    obs = env.observation(player=0)
    assert obs["age"] == "I"
    assert obs["turn"] == 1
    assert obs["num_players"] == 3
    assert obs["viewer"] == 0
    assert len(obs["hand"]) == 7
    assert "self" in obs
    assert "left" in obs
    assert "right" in obs
    assert obs["self"]["coins"] == 3


def test_legal_actions():
    env = py7wonders.SevenWondersEnv(players=3, seed=1)
    env.reset()
    actions = env.legal_actions(player=0)
    assert len(actions) > 0
    # Every action is a tuple starting with "build", "wonder", or "discard"
    for a in actions:
        assert a[0] in ("build", "wonder", "discard")


def test_step_with_explicit_actions():
    env = py7wonders.SevenWondersEnv(players=3, seed=1)
    env.reset()
    # Get legal actions for all players and submit them
    all_actions = []
    for p in range(3):
        acts = env.legal_actions(player=p)
        if not acts:  # seat sits this step out
            all_actions.append(None)
            continue
        all_actions.append(acts[0])  # pick first legal action
    over = env.step(all_actions)
    assert env.turn == 2 or env.age != "I" or over


def test_autoplay_random():
    env = py7wonders.SevenWondersEnv(players=7, seed=42, agents=["random"] * 7)
    env.reset()
    env.play()
    assert env.is_done()
    result = env.result()
    assert result is not None
    assert len(result["scores"]) == 7
    assert len(result["ranks"]) == 7
    assert result["winner"] >= 0 and result["winner"] < 7
    assert min(result["ranks"]) == 1


def test_determinism():
    """Same seed produces same game."""
    env1 = py7wonders.SevenWondersEnv(players=7, seed=99, agents=["random"] * 7)
    env1.reset()
    env1.play()
    r1 = env1.result()

    env2 = py7wonders.SevenWondersEnv(players=7, seed=99, agents=["random"] * 7)
    env2.reset()
    env2.play()
    r2 = env2.result()

    assert r1["scores"] == r2["scores"]
    assert r1["ranks"] == r2["ranks"]
    assert r1["winner"] == r2["winner"]


def test_score_breakdown():
    env = py7wonders.SevenWondersEnv(players=3, seed=1, agents=["heuristic"] * 3)
    env.reset()
    env.play()
    result = env.result()
    for bd in result["breakdowns"]:
        total = (
            bd["civilian"]
            + bd["military"]
            + bd["treasury"]
            + bd["science"]
            + bd["commercial"]
            + bd["guild"]
            + bd["wonder"]
            + bd.get("leader", 0)
            + bd.get("debt", 0)
            + bd.get("cities", 0)
            + bd.get("naval", 0)
            + bd.get("edifice", 0)
            + bd.get("babel", 0)
        )
        assert bd["total"] == total


def test_batch():
    batch = py7wonders.SevenWondersBatch(
        num_envs=4, players=7, seed=0, agents=["random"] * 7
    )
    assert batch.num_envs == 4
    batch.reset()
    batch.play()
    results = batch.results()
    assert len(results) == 4
    for r in results:
        assert r is not None
        assert len(r["scores"]) == 7


def test_card_and_wonder_names():
    env = py7wonders.SevenWondersEnv(players=3, seed=1)
    card_names = env.card_names()
    assert len(card_names) > 0
    assert "Lumber Yard" in card_names

    wonder_names = env.wonder_names()
    assert len(wonder_names) >= 7
    assert "Gizah" in wonder_names


def test_hand():
    env = py7wonders.SevenWondersEnv(players=3, seed=1)
    env.reset()
    hand = env.hand(0)
    assert len(hand) == 7


def test_schema_v1():
    """Test ML observation/action schema v1."""
    version = py7wonders.SevenWondersEnv.schema_version()
    assert version[0] == "observation_schema_v1"
    assert version[1] == "action_schema_v1"
    assert version[2] == "reward_schema_v1"

    obs_size = py7wonders.SevenWondersEnv.observation_size()
    assert obs_size == 369
    act_size = py7wonders.SevenWondersEnv.action_size()
    assert act_size == 30

    env = py7wonders.SevenWondersEnv(players=7, seed=42)
    env.reset()
    tensor = env.observation_tensor(player=0)
    assert len(tensor) == obs_size
    assert tensor[0] == 1.0  # Age I one-hot

    action_tensors = env.action_tensors(player=0)
    assert len(action_tensors) > 0
    for at in action_tensors:
        assert len(at) == act_size

    mask = env.legal_mask(player=0)
    assert all(mask)

    env2 = py7wonders.SevenWondersEnv(players=3, seed=1, agents=["random"] * 3)
    env2.reset()
    env2.play()
    rewards = env2.rewards()
    assert len(rewards) == 3
    assert 1.0 in rewards
    score_rewards = env2.score_rewards()
    assert len(score_rewards) == 3


def test_leaders_expansion():
    env = py7wonders.SevenWondersEnv(players=3, seed=42, leaders=True, agents=["random"] * 3)
    obs = env.reset()
    assert obs is not None
    env.play()
    result = env.result()
    assert result is not None
    for bd in result.get("breakdowns", []):
        assert "leader" in bd


def test_cities_expansion():
    env = py7wonders.SevenWondersEnv(players=3, seed=42, cities=True, agents=["random"] * 3)
    env.reset()
    env.play()
    result = env.result()
    assert result is not None


def test_armada_expansion():
    env = py7wonders.SevenWondersEnv(players=3, seed=42, armada=True, agents=["random"] * 3)
    env.reset()
    env.play()
    result = env.result()
    assert result is not None


def test_all_expansions():
    env = py7wonders.SevenWondersEnv(
        players=4, seed=99, leaders=True, cities=True, armada=True, edifice=True, babel=True,
        agents=["random"] * 4,
    )
    env.reset()
    env.play()
    result = env.result()
    assert result is not None
    scores = result.get('scores', [])
    assert len(scores) == 4


def test_expansion_batch():
    batch = py7wonders.SevenWondersBatch(
        num_envs=4, players=3, seed=0, leaders=True, agents=["random"] * 3
    )
    batch.play()
    results = batch.results()
    assert len(results) == 4


def test_expansion_determinism():
    env1 = py7wonders.SevenWondersEnv(
        players=3, seed=42, leaders=True, cities=True, agents=["random"] * 3
    )
    env1.reset()
    env1.play()
    r1 = env1.result()

    env2 = py7wonders.SevenWondersEnv(
        players=3, seed=42, leaders=True, cities=True, agents=["random"] * 3
    )
    env2.reset()
    env2.play()
    r2 = env2.result()

    assert r1['scores'] == r2['scores']


def test_builtin_action_index_matches_autoplay():
    """Seat-by-seat builtin_action_index reproduces agents= autoplay."""
    auto = py7wonders.SevenWondersEnv(players=4, seed=5, agents=["heuristic"] * 4)
    auto.play()

    env = py7wonders.SevenWondersEnv(players=4, seed=5)
    env.reset()
    while not env.is_done():
        joint = []
        for p in range(4):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                joint.append(None)
                continue
            joint.append(legal[env.builtin_action_index("heuristic", p)])
        env.step(joint)
    assert env.result()["scores"] == auto.result()["scores"]

    try:
        env.builtin_action_index("nope", 0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unknown agent name must be rejected")


def test_benchmark_mirror_match_is_parity():
    """The heuristic against itself scores exactly 50 (seat rotation + ties)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from py7wonders_ml import benchmark

    suite = benchmark.Suite("t", 3, "heuristic", deals=3, headline=True)
    r = benchmark.run_suite(benchmark.load_agent("heuristic"), suite)
    assert r["rank_score"] == 0.5 and r["avg_margin"] == 0.0


def test_vec_env_heuristic_matches_autoplay():
    """VecEnv driven by its heuristic choices reproduces agents= autoplay."""
    import numpy as np

    venv = py7wonders.VecEnv(num_envs=4, players=3, seed=10)
    seeds = venv.seeds()
    finished = {}
    for _ in range(200):
        if len(finished) == venv.num_envs:
            break
        venv.observe()
        done, _, scores = venv.step(venv.agent_choices("heuristic"))
        done = np.frombuffer(done, np.uint8)
        scores = np.frombuffer(scores, np.float32).reshape(venv.num_envs, 3)
        for e in np.nonzero(done)[0]:
            finished.setdefault(seeds[e], scores[e].tolist())
        seeds = venv.seeds()
    assert len(finished) >= venv.num_envs
    for seed, scores in finished.items():
        auto = py7wonders.SevenWondersEnv(players=3, seed=seed, agents=["heuristic"] * 3)
        auto.play()
        assert [float(x) for x in auto.result()["scores"]] == scores, seed


def test_vec_env_observe_shapes_and_validation():
    import numpy as np

    venv = py7wonders.VecEnv(num_envs=2, players=4, seed=3)
    rows = venv.num_envs * venv.players

    def unpack(observation):
        counts, obs, features, ids = observation
        return (
            np.frombuffer(counts, np.int32),
            np.frombuffer(obs, np.float32).reshape(-1, venv.observation_size),
            np.frombuffer(features, np.float32).reshape(-1, venv.action_size),
            np.frombuffer(ids, np.int32),
        )

    counts, obs, features, ids = unpack(venv.observe())
    assert len(counts) == rows and len(obs) == (counts > 0).sum()
    assert len(features) == len(ids) == counts.sum()
    assert (ids > 0).all()  # every action carries a card id; nothing is padding

    # A mask encodes only its rows, identical to the full encoding's.
    mask = np.arange(rows) % 2 == 0
    m_counts, m_obs, m_features, m_ids = unpack(venv.observe(mask.astype(np.uint8).tobytes()))
    assert (m_counts == counts).all()
    kept = mask[counts > 0]
    assert (m_obs == obs[kept]).all()
    action_kept = np.repeat(mask, counts)
    assert (m_features == features[action_kept]).all() and (m_ids == ids[action_kept]).all()
    try:
        venv.observe(bytes(rows - 1))
        raise AssertionError("a mask of the wrong length must be rejected")
    except ValueError:
        pass
    venv.observe(bytes(rows))  # an empty mask still observes every row's count

    def rejected(choices):
        try:
            venv.step(np.asarray(choices, np.int32).tobytes())
        except (ValueError, RuntimeError):
            return True
        return False

    assert rejected([0] * (rows - 1))  # wrong length
    assert rejected([int(counts[0])] + [0] * (rows - 1))  # out of range
    assert rejected([-1] + [0] * (rows - 1))  # -1 only for seats that sit out
    venv.step(np.zeros(rows, np.int32).tobytes())  # valid choices still step


def test_vec_env_observe_matches_single_env():
    """VecEnv's batched observe, which scores and encodes each seat once per
    table, equals the single-table encoders for every seat of a whole game."""
    import numpy as np

    rng = np.random.default_rng(0)
    for players, seed in ((3, 5), (7, 6)):
        venv = py7wonders.VecEnv(num_envs=1, players=players, seed=seed, canonical_payments=True, pass_gain=True)
        env = py7wonders.SevenWondersEnv(players=players, seed=seed)
        env.reset()
        for _ in range(64):
            counts, obs, features, ids = venv.observe()
            counts = np.frombuffer(counts, np.int32)
            obs = np.frombuffer(obs, np.float32).reshape(-1, venv.observation_size)
            features = np.frombuffer(features, np.float32).reshape(-1, venv.action_size)
            ids = np.frombuffer(ids, np.int32)
            row = start = 0
            choices, actions = [], []
            for seat in range(players):
                legal = env.legal_actions(seat, canonical=True)
                assert counts[seat] == len(legal)
                if not legal:
                    choices.append(-1)
                    actions.append(None)
                    continue
                single_features, single_ids = env.action_features_v3(seat, canonical=True, pass_gain=True)
                end = start + len(legal)
                assert np.array_equal(obs[row], np.asarray(env.observation_tensor_v3(seat), np.float32))
                assert np.array_equal(features[start:end].ravel(), np.asarray(single_features, np.float32))
                assert ids[start:end].tolist() == list(single_ids)
                pick = int(rng.integers(len(legal)))
                choices.append(pick)
                actions.append(legal[pick])
                row, start = row + 1, end
            done, _, _ = venv.step(np.asarray(choices, np.int32).tobytes())
            env.step(actions)
            if np.frombuffer(done, np.uint8)[0]:
                break
        else:
            raise AssertionError("game did not finish")


def test_vec_env_branch_determinizes_and_freezes():
    """branch keeps the viewer's view, resamples what it cannot see by world
    seed, and its copies sit out after game over instead of re-dealing."""
    import numpy as np

    venv = py7wonders.VecEnv(num_envs=2, players=3, seed=7, canonical_payments=True)

    def rows(observation, size):
        """Per row: (count, obs, features) of an observe() of every seat."""
        counts, obs, features, _ = observation
        counts = np.frombuffer(counts, np.int32)
        obs = np.frombuffer(obs, np.float32).reshape(-1, venv.observation_size)
        features = np.frombuffer(features, np.float32).reshape(-1, venv.action_size)
        ends = np.cumsum(counts)
        assert len(counts) == size and (counts > 0).all()
        return [(counts[i], obs[i], features[ends[i] - counts[i] : ends[i]]) for i in range(size)]

    original = rows(venv.observe(), 6)
    # Table 1 as seat 0 sees it, in worlds 5, 5 and 6.
    branch = venv.branch([1, 1, 1], [0, 0, 0], [5, 5, 6])
    copies = rows(branch.observe(), 9)
    viewer = original[3]
    for c in range(3):
        count, obs, features = copies[3 * c]
        assert count == viewer[0] and (obs == viewer[1]).all() and (features == viewer[2]).all()
    seat_features = [np.concatenate([copies[3 * c + s][2].ravel() for s in (1, 2)]) for c in range(3)]
    assert np.array_equal(seat_features[0], seat_features[1]), "equal world seeds give equal worlds"
    assert not np.array_equal(seat_features[0], seat_features[2]), "another seed resamples the hidden hands"

    finished = np.zeros(3, int)
    for _ in range(64):
        counts = np.frombuffer(branch.observe()[0], np.int32)
        if (counts == 0).all():
            break
        done, _, _ = branch.step(np.where(counts > 0, 0, -1).astype(np.int32).tobytes())
        finished += np.frombuffer(done, np.uint8)
    assert (finished == 1).all(), "each copy reports done once and is not re-dealt"
    done, _, _ = branch.step(np.full(9, -1, np.int32).tobytes())
    assert not np.frombuffer(done, np.uint8).any()

    # A retired copy has no moves and stands still; the others play on.
    branch = venv.branch([0, 1], [0, 0], [1, 2])
    branch.observe()
    branch.retire([1])
    points = np.frombuffer(branch.points(), np.float32).copy()
    finished = 0
    for _ in range(64):
        counts = np.frombuffer(branch.observe()[0], np.int32)
        if (counts == 0).all():
            break
        assert (counts[3:] == 0).all()
        done, _, _ = branch.step(np.where(counts > 0, 0, -1).astype(np.int32).tobytes())
        finished += np.frombuffer(done, np.uint8)
    assert finished.tolist() == [1, 0], "the live copy finishes, the retired one never reports done"
    after = np.frombuffer(branch.points(), np.float32)
    assert (after[3:] == points[3:]).all() and (after[:3] != points[:3]).any()
    for bad_retire in ((venv, [0]), (branch, [2])):
        try:
            bad_retire[0].retire(bad_retire[1])
            raise AssertionError(f"retire{bad_retire[1]} must be rejected")
        except ValueError:
            pass

    for bad in (([0, 1], [0], [1, 2]), ([2], [0], [1]), ([0], [3], [1])):
        try:
            venv.branch(*bad)
            raise AssertionError(f"branch{bad} must be rejected")
        except ValueError:
            pass


def test_vec_env_hands_remember_only_held_hands():
    """hands() shows a hand once the seat has held it, and oracle shows all;
    pass_gain widens every action by its block and leaves the v3 part alone."""
    import numpy as np

    venv = py7wonders.VecEnv(num_envs=2, players=3, seed=7, canonical_payments=True)

    def hands(oracle):
        raw = np.frombuffer(venv.hands(None, oracle=oracle), np.int32)
        return raw.reshape(6, 12 if oracle else 6, 7)

    counts = np.frombuffer(venv.observe()[0], np.int32)
    first = hands(True)
    assert (first[:, :6] == 0).all(), "nothing is remembered on turn 1"
    assert ((first[:, 6:8] > 0).sum(2) == 7).all() and (first[:, 8:] == 0).all(), "oracle: both real hands"
    for _ in range(2):
        venv.step(np.zeros(len(counts), np.int32).tobytes())
        venv.observe()
    third = hands(True)
    assert (third[:, :6] == third[:, 6:]).all(), "by turn 3 of 3 players every hand was held"

    wide = py7wonders.VecEnv(num_envs=2, players=3, seed=7, canonical_payments=True, pass_gain=True)
    plain = py7wonders.VecEnv(num_envs=2, players=3, seed=7, canonical_payments=True)
    a = np.frombuffer(wide.observe()[2], np.float32).reshape(-1, wide.action_size)
    b = np.frombuffer(plain.observe()[2], np.float32).reshape(-1, plain.action_size)
    assert wide.action_size == plain.action_size + 25
    assert (a[:, : plain.action_size] == b).all() and a[:, plain.action_size :].any()


if __name__ == "__main__":
    test_env_creation()
    print("  test_env_creation passed")
    test_reset_and_observation()
    print("  test_reset_and_observation passed")
    test_legal_actions()
    print("  test_legal_actions passed")
    test_step_with_explicit_actions()
    print("  test_step_with_explicit_actions passed")
    test_autoplay_random()
    print("  test_autoplay_random passed")
    test_determinism()
    print("  test_determinism passed")
    test_score_breakdown()
    print("  test_score_breakdown passed")
    test_batch()
    print("  test_batch passed")
    test_card_and_wonder_names()
    print("  test_card_and_wonder_names passed")
    test_hand()
    print("  test_hand passed")
    test_schema_v1()
    print("  test_schema_v1 passed")
    test_leaders_expansion()
    print("  test_leaders_expansion passed")
    test_cities_expansion()
    print("  test_cities_expansion passed")
    test_armada_expansion()
    print("  test_armada_expansion passed")
    test_all_expansions()
    print("  test_all_expansions passed")
    test_expansion_batch()
    print("  test_expansion_batch passed")
    test_expansion_determinism()
    print("  test_expansion_determinism passed")
    test_builtin_action_index_matches_autoplay()
    print("  test_builtin_action_index_matches_autoplay passed")
    test_benchmark_mirror_match_is_parity()
    print("  test_benchmark_mirror_match_is_parity passed")
    test_vec_env_heuristic_matches_autoplay()
    print("  test_vec_env_heuristic_matches_autoplay passed")
    test_vec_env_observe_shapes_and_validation()
    test_vec_env_observe_matches_single_env()
    print("  test_vec_env_observe_shapes_and_validation passed")
    test_vec_env_branch_determinizes_and_freezes()
    print("  test_vec_env_branch_determinizes_and_freezes passed")
    test_vec_env_hands_remember_only_held_hands()
    print("  test_vec_env_hands_remember_only_held_hands passed")
    print("\nAll Python binding tests passed!")
