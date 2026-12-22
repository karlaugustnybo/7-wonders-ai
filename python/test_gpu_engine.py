"""The GPU engine plays exactly as Rust: a small lockstep run per configuration.

The full 100k-game run is `python -m py7wonders_ml.gpu_diff --games 100000`
on molab; this keeps every player count and side choice covered locally.
"""

import pytest

from py7wonders_ml.gpu_diff import lockstep
from py7wonders_ml.gpu_engine import SIDES, Content


@pytest.fixture(scope="module")
def content():
    return Content("cpu")


@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("players", [3, 4, 5, 6, 7])
def test_lockstep_matches_rust(content, players, sides):
    # 48 tables over 96 games: every table is re-dealt at least once.
    stats = lockstep(
        players,
        sides,
        games=96,
        num_envs=48,
        seed=players * 1000,
        device="cpu",
        content=content,
    )
    assert stats["games"] >= 96


@pytest.mark.parametrize("players", [3, 5, 7])
def test_lockstep_matches_rust_with_carthage(players):
    stats = lockstep(players, "random", games=128, num_envs=64, seed=players * 1000, device="cpu", additional_wonders=True)
    assert stats["games"] >= 128
    assert stats["second_effect_seats"] > 0


@pytest.mark.parametrize("divisor", [2, 3, 4, 5, 6, 7, 10, 20, 50])
def test_ratio_rounds_as_rust(divisor):
    """Schema-v3 divides small integers and halves; Rust rounds the f32
    quotient once. CUDA computes a division by a scalar as a multiply by
    the reciprocal, so the float64 route must round right even that way."""
    import numpy as np
    import torch

    from py7wonders_ml.gpu_engine import _ratio

    x = np.arange(-400, 2001, dtype=np.float32) / np.float32(2)  # -200 to 1000 in halves
    rust = x / np.float32(divisor)
    by_reciprocal = (torch.from_numpy(x).double() * (1 / divisor)).float().numpy()
    np.testing.assert_array_equal(by_reciprocal.view(np.int32), rust.view(np.int32))
    np.testing.assert_array_equal(_ratio(torch.from_numpy(x), divisor).numpy().view(np.int32), rust.view(np.int32))
    # The f32 reciprocal, what CUDA did before, is off for some values.
    if divisor & (divisor - 1):
        assert ((x * (np.float32(1) / np.float32(divisor))) != rust).any()


@pytest.mark.parametrize(("players", "additional_wonders"), [(3, False), (7, False), (3, True), (7, True)])
def test_search_rollouts_match_cpu(players, additional_wonders):
    """`--rollout-device gpu` values the same worlds as the VecEnv path:
    random roots and forced moves at several depths into Age I and II."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import trainer
    from py7wonders_ml.action_net import ActionScoringNet

    torch.manual_seed(players)
    model = ActionScoringNet(309, 46, 150, canonical_payments=True).eval()
    rng = np.random.default_rng(players)
    venv = py7wonders.VecEnv(num_envs=8, players=players, seed=players, wonder_sides="random", canonical_payments=True, additional_wonders=additional_wonders)
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    for _ in range(9):
        counts = np.frombuffer(venv.observe(None)[0], np.int32)
        acting = np.flatnonzero(counts > 0)
        roots = rng.choice(acting, size=32)
        forced = rng.integers(counts[roots])
        seeds = rng.integers(2**40, size=32).tolist()
        tables, seats = (roots // players).tolist(), roots % players
        values = {}
        for device in ("cpu", "gpu"):
            branch = venv.branch(tables, seats.tolist(), seeds)
            if device == "gpu":
                # GPU rollouts play several branches as one batch.
                branch = [venv.branch(tables[:20], seats[:20].tolist(), seeds[:20]), venv.branch(tables[20:], seats[20:].tolist(), seeds[20:])]
            values[device] = trainer.rollout_values(
                model, branch, seats, forced, counts[roots], SimpleNamespace(**vars(args), rollout_device=device)
            )
        np.testing.assert_array_equal(values["cpu"], values["gpu"])
        pick = np.floor(rng.random(len(counts)) * np.maximum(counts, 1)).astype(np.int32)
        venv.step(np.where(counts > 0, pick, -1).astype(np.int32).tobytes())


def test_gpu_search_labels_match_cpu(monkeypatch):
    """GPU labelling forks a chunk in several branches and plays them as one
    batch; its labels match VecEnv's, which forks one branch per chunk."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import offline_exit, trainer
    from py7wonders_ml.action_net import ActionScoringNet

    # 2 candidates x 4 worlds: VecEnv's chunk is 2 rows; the GPU's 6 rows in 3 branches.
    monkeypatch.setattr(trainer, "BRANCH_TABLES_MAX", 16)
    monkeypatch.setattr(trainer, "GPU_SEARCH_TABLES_MAX", 48)
    torch.manual_seed(4)
    model = ActionScoringNet(309, 46, 150, canonical_payments=True).eval()
    venv = py7wonders.VecEnv(num_envs=4, players=4, seed=4, wonder_sides="random", canonical_payments=True)
    rows, seat_index = trainer.observe_rows(venv, None, half=False)
    open_rows = np.arange(len(seat_index))
    labels = {}
    for device in ("cpu", "gpu"):
        args = SimpleNamespace(
            candidates=2,
            worlds=4,
            search_worlds_max=0,
            search_oracle=False,
            rollout="network",
            rollout_depth=0,
            rollout_sample=False,
            rollout_opponent_temperature=0.0,
            value_model=None,
            rollout_device=device,
        )
        labels[device] = offline_exit.search_labels(args, model, venv, rows, seat_index, open_rows, np.random.default_rng(4))
    assert len(open_rows) == 16
    for key in ("candidates", "mean", "z", "worlds_played"):
        np.testing.assert_array_equal(labels["cpu"][key], labels["gpu"][key])


def _sharp_net(seed: int):
    """A random ActionScoringNet whose logits spread over several units, so
    temperatures and anchor weights change which moves it plays."""
    import torch

    from py7wonders_ml.action_net import ActionScoringNet

    torch.manual_seed(seed)
    model = ActionScoringNet(309, 46, 150, canonical_payments=True).eval()
    with torch.no_grad():
        model.scorer[-1].weight.mul_(300.0)
    return model


def test_gpu_greedy_personas_match_cpu():
    """Greedy personas on two networks, one per seat: the GPU plays exactly
    as VecEnv, as with one network."""
    from types import SimpleNamespace

    import numpy as np

    import py7wonders
    from py7wonders_ml import trainer
    from py7wonders_ml.personas import Persona

    players = 5
    model, other = _sharp_net(1), _sharp_net(2)
    cast = [Persona(model), Persona(other)]
    rng = np.random.default_rng(5)
    venv = py7wonders.VecEnv(num_envs=8, players=players, seed=5, wonder_sides="random", canonical_payments=True)
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    for _ in range(6):
        counts = np.frombuffer(venv.observe(None)[0], np.int32)
        roots = rng.choice(np.flatnonzero(counts > 0), size=48)
        forced = rng.integers(counts[roots])
        seeds = rng.integers(2**40, size=48).tolist()
        tables, seats = (roots // players).tolist(), roots % players
        continuation = rng.integers(len(cast), size=(48, players))
        values = {}
        for device in ("cpu", "gpu"):
            branch = venv.branch(tables, seats.tolist(), seeds)
            values[device] = trainer.rollout_values(
                model,
                branch,
                seats,
                forced,
                counts[roots],
                SimpleNamespace(**vars(args), rollout_device=device),
                rng=np.random.default_rng(0),
                personas=cast,
                continuation=continuation,
            )
        np.testing.assert_array_equal(values["cpu"], values["gpu"])
        venv.step(np.where(counts > 0, rng.integers(np.maximum(counts, 1)), -1).astype(np.int32).tobytes())


def test_gpu_rated_personas_match_cpu():
    """Greedy personas that read a BGA rating: the GPU folds the rating
    column into the state encoder and plays exactly as VecEnv, with two
    ratings on one network kept apart."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import action_net, trainer
    from py7wonders_ml.personas import Persona

    players = 4
    model = _sharp_net(8)
    action_net.add_rating_input(model)
    with torch.no_grad():
        # Zero-initialised by add_rating_input; make the rating matter.
        model.state_encoder[0][0].weight[:, -1].normal_(0.0, 3.0)
    cast = [Persona(model, rating=1300.0), Persona(model, rating=1900.0)]
    rng = np.random.default_rng(9)
    venv = py7wonders.VecEnv(num_envs=8, players=players, seed=9, wonder_sides="random", canonical_payments=True)
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    rows, _ = trainer.observe_rows(venv, None, half=False)
    low, high = (np.asarray(persona.logits(rows)) for persona in cast)
    assert not np.allclose(low, high), "the test needs ratings that change the logits"
    for _ in range(4):
        counts = np.frombuffer(venv.observe(None)[0], np.int32)
        roots = rng.choice(np.flatnonzero(counts > 0), size=32)
        forced = rng.integers(counts[roots])
        seeds = rng.integers(2**40, size=32).tolist()
        tables, seats = (roots // players).tolist(), roots % players
        continuation = rng.integers(len(cast), size=(32, players))
        values = {}
        for device in ("cpu", "gpu"):
            branch = venv.branch(tables, seats.tolist(), seeds)
            values[device] = trainer.rollout_values(
                model,
                branch,
                seats,
                forced,
                counts[roots],
                SimpleNamespace(**vars(args), rollout_device=device),
                rng=np.random.default_rng(0),
                personas=cast,
                continuation=continuation,
            )
        np.testing.assert_array_equal(values["cpu"], values["gpu"])
        venv.step(np.where(counts > 0, rng.integers(np.maximum(counts, 1)), -1).astype(np.int32).tobytes())


def test_gpu_personas_sample_as_cpu():
    """At one position copied 4096 times, each sampled persona (one anchored)
    plays each move about as often as softmax(its CPU logits / T)."""
    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import gpu_rollout, trainer
    from py7wonders_ml.gpu_engine import Content, Engine
    from py7wonders_ml.personas import Persona

    players, copies = 4, 4096
    model, other = _sharp_net(3), _sharp_net(4)
    cast = [Persona(model, 0.7, anchor=other, anchor_weight=0.5), Persona(other, 1.5)]
    venv = py7wonders.VecEnv(num_envs=1, players=players, seed=7, wonder_sides="random", canonical_payments=True)
    branch = venv.branch([0] * copies, [0] * copies, [0] * copies, oracle=True, future=True)
    engine = Engine(Content("cpu"), players, "day", "eager")
    words = np.frombuffer(branch.export_states(), np.int32).reshape(copies, -1).copy()
    seat_persona = np.array([0, 0, 1, 0])  # seat 0 is the root
    with torch.no_grad():
        state = engine.from_words(torch.from_numpy(words))
        roots = torch.zeros(copies, dtype=torch.int64)
        policy = gpu_rollout.mixed_policy(model, cast, np.tile(seat_persona, (copies, 1)), 0.0, roots, players, seed=11)
        d = engine.derive(state)
        legal = engine.legal(state, d)
        choice = policy.choose(engine, state, d, legal)
    rows, seat_index = trainer.observe_rows(venv, None, half=False)
    assert list(seat_index) == list(range(players))
    for seat in range(1, players):
        persona = cast[seat_persona[seat]]
        logits = np.asarray(persona.logits(rows.select(torch.tensor([seat]))), np.float64) / persona.temperature
        expected = np.exp(logits - logits.max())
        expected /= expected.sum()
        # VecEnv's k-th action is the k-th legal slot.
        mask = legal.mask[:, seat]
        action = (mask.long().cumsum(1) - 1)[torch.arange(copies), choice[:, seat]].numpy()
        seen = np.bincount(action, minlength=len(expected)) / copies
        assert len(seen) == len(expected)
        assert expected.max() < 0.95, "the test needs a spread distribution"
        np.testing.assert_array_less(np.abs(seen - expected), 5 * np.sqrt(expected * (1 - expected) / copies) + 2e-3)


def test_gpu_bury_keeps_each_kind_odds():
    """With a bury network, each sampled persona seat discards, stages and
    builds as often as its own softmax says, but within discards and within
    stages draws the card from the bury network's softmax."""
    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import gpu_rollout, trainer
    from py7wonders_ml.gpu_engine import Content, Engine
    from py7wonders_ml.personas import Persona

    players, copies = 4, 4096
    model, bury = _sharp_net(3), _sharp_net(5)
    cast = [Persona(model, 0.7)]
    venv = py7wonders.VecEnv(num_envs=1, players=players, seed=7, wonder_sides="random", canonical_payments=True)
    branch = venv.branch([0] * copies, [0] * copies, [0] * copies, oracle=True, future=True)
    engine = Engine(Content("cpu"), players, "day", "eager")
    words = np.frombuffer(branch.export_states(), np.int32).reshape(copies, -1).copy()
    with torch.no_grad():
        state = engine.from_words(torch.from_numpy(words))
        roots = torch.zeros(copies, dtype=torch.int64)
        continuation = np.zeros((copies, players), np.int64)
        policy = gpu_rollout.mixed_policy(model, cast, continuation, 0.0, roots, players, seed=11, bury=bury)
        d = engine.derive(state)
        legal = engine.legal(state, d)
        choice = policy.choose(engine, state, d, legal)
    rows, _ = trainer.observe_rows(venv, None, half=False)
    for seat in range(1, players):
        row = rows.select(torch.tensor([seat]))
        own = np.asarray(cast[0].logits(row), np.float64) / cast[0].temperature
        other = np.asarray(Persona(bury, 1.0).logits(row), np.float64)
        p = np.exp(own - own.max())
        p /= p.sum()
        kind = (legal.mask[0, seat].nonzero().squeeze(1) % 3).numpy()  # VecEnv's k-th action is the k-th legal slot
        expected = p.copy()
        for verb in (0, 2):  # discard, wonder stage
            inside = kind == verb
            if inside.any():
                q = np.exp(other[inside] - other[inside].max())
                expected[inside] = p[inside].sum() * q / q.sum()
        assert (kind == 0).any(), "a discard is always open"
        mask = legal.mask[:, seat]
        action = (mask.long().cumsum(1) - 1)[torch.arange(copies), choice[:, seat]].numpy()
        seen = np.bincount(action, minlength=len(expected)) / copies
        np.testing.assert_allclose(expected.sum(), 1.0)
        np.testing.assert_array_less(np.abs(seen - expected), 5 * np.sqrt(expected * (1 - expected) / copies) + 2e-3)
        for verb in (0, 1, 2):
            np.testing.assert_allclose(expected[kind == verb].sum(), p[kind == verb].sum())


def test_soft_score_runs_from_rank_wins_to_a_coin_flip():
    """Tiny noise gives the pairwise win share (ties half); at noise 1 a
    margin of m points counts Phi(m); huge noise gives one half."""
    import torch

    from py7wonders_ml.gpu_rollout import soft_score

    points = torch.tensor([[50.0, 40.0, 50.0, 60.0], [30.0, 31.0, 29.0, 30.0]])
    roots = torch.tensor([0, 1])
    sharp = soft_score(points, roots, torch.full((2,), 1e-6, dtype=torch.float64))
    torch.testing.assert_close(sharp, torch.tensor([(1 + 0.5) / 3, 1.0]))
    one = soft_score(points, roots, torch.ones(2, dtype=torch.float64))
    phi = torch.special.ndtr(torch.tensor([1.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(one[1], ((2 * phi[0] + phi[1]) / 3).float())  # margins 1, 2 and 1
    flat = soft_score(points, roots, torch.full((2,), 1e9, dtype=torch.float64))
    torch.testing.assert_close(flat, torch.full((2,), 0.5))


def test_gpu_own_network_plays_only_the_root():
    """`--rollout-self`: with personas in the other seats, rolling out
    `model` with `own` plays exactly as rolling out `own` itself, and not as
    `model` alone."""
    from types import SimpleNamespace

    import numpy as np

    import py7wonders
    from py7wonders_ml import trainer
    from py7wonders_ml.personas import Persona

    players = 4
    model, own, other = _sharp_net(7), _sharp_net(8), _sharp_net(9)
    cast = [Persona(other, 0.5)]
    rng = np.random.default_rng(3)
    venv = py7wonders.VecEnv(num_envs=8, players=players, seed=3, wonder_sides="random", canonical_payments=True)
    counts = np.frombuffer(venv.observe(None)[0], np.int32)
    roots = rng.choice(np.flatnonzero(counts > 0), size=64)
    forced = rng.integers(counts[roots])
    seeds = rng.integers(2**40, size=64).tolist()
    tables, seats = (roots // players).tolist(), roots % players
    continuation = np.zeros((64, players), np.int64)
    args = dict(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0, rollout_device="gpu")
    values = {}
    for name, root, self_network in (("own", model, own), ("as own", own, None), ("model", model, None)):
        branch = venv.branch(tables, seats.tolist(), seeds)
        values[name] = trainer.rollout_values(
            root,
            branch,
            seats,
            forced,
            counts[roots],
            SimpleNamespace(**args, rollout_self=self_network),
            rng=np.random.default_rng(0),
            personas=cast,
            continuation=continuation,
        )
    np.testing.assert_array_equal(values["own"], values["as own"])
    assert (values["own"] != values["model"]).any(), "another network at the root plays differently"


def test_nested_search_without_its_gate_plays_as_one_ply():
    """`--inner-candidates`: when the inner search's gate never opens, the
    root's next move is the network's top move, so the two-ply values equal
    plain rollouts; with the gate open, the inner search changes some."""
    from types import SimpleNamespace

    import numpy as np

    import py7wonders
    from py7wonders_ml import trainer
    from py7wonders_ml.personas import Persona

    players, roots_count = 3, 16
    model = _sharp_net(7)
    cast = [Persona(_sharp_net(9)), Persona(_sharp_net(10))]
    rng = np.random.default_rng(3)
    venv = py7wonders.VecEnv(num_envs=4, players=players, seed=3, wonder_sides="random", canonical_payments=True)
    counts = np.frombuffer(venv.observe(None)[0], np.int32)
    roots = rng.choice(np.flatnonzero(counts > 0), size=roots_count)
    forced = rng.integers(counts[roots])
    seeds = rng.integers(2**40, size=roots_count).tolist()
    tables, seats = (roots // players).tolist(), roots % players
    continuation = rng.integers(len(cast), size=(roots_count, players))
    args = dict(
        rollout="network",
        rollout_depth=0,
        value_model=None,
        rollout_sample=False,
        rollout_opponent_temperature=0.0,
        rollout_device="gpu",
        search_worlds_max=0,
        search_oracle=False,
        search_future=False,
        inner_worlds=4,
    )
    values = {}
    for name, inner, z in (("one ply", 0, 0.0), ("shut", 2, 1e9), ("open", 2, 0.0)):
        branch = venv.branch(tables, seats.tolist(), seeds)
        values[name] = trainer.rollout_values(
            model,
            branch,
            seats,
            forced,
            counts[roots],
            SimpleNamespace(**args, inner_candidates=inner, search_z=z),
            rng=np.random.default_rng(0),
            personas=cast,
            continuation=continuation,
        )
    np.testing.assert_array_equal(values["shut"], values["one ply"])
    assert (values["open"] != values["one ply"]).any(), "an inner search changes some later moves"


def test_gpu_persona_rollouts_value_as_cpu():
    """Sampled, anchored personas in full rollouts: per root, the GPU's mean
    rank score over 768 shared worlds matches VecEnv's within noise."""
    from types import SimpleNamespace

    import numpy as np

    import py7wonders
    from py7wonders_ml import trainer
    from py7wonders_ml.personas import Persona

    players, worlds = 4, 768
    model, other = _sharp_net(5), _sharp_net(6)
    cast = [Persona(other, 1.0, anchor=model, anchor_weight=0.5), Persona(model, 0.5)]
    venv = py7wonders.VecEnv(num_envs=2, players=players, seed=9, wonder_sides="random", canonical_payments=True)
    roots = np.repeat([1, 6], worlds)  # seat 1 of table 0, seat 2 of table 1
    tables, seats = roots // players, roots % players
    counts = np.frombuffer(venv.observe(None)[0], np.int32)
    forced = np.zeros(len(roots), np.int64)
    seeds = np.tile(np.arange(worlds), 2).tolist()
    continuation = np.random.default_rng(1).integers(len(cast), size=(len(roots), players))
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    values = {}
    for device in ("cpu", "gpu"):
        branch = venv.branch(tables.tolist(), seats.tolist(), seeds)
        values[device] = trainer.rollout_values(
            model,
            branch,
            seats,
            forced,
            counts[roots],
            SimpleNamespace(**vars(args), rollout_device=device),
            rng=np.random.default_rng(2),
            personas=cast,
            continuation=continuation,
        ).reshape(2, worlds)
    assert (values["cpu"] != values["gpu"]).any(), "sampled seats draw differently on each path"
    difference = values["gpu"] - values["cpu"]  # paired by world: the same deal
    standard_error = difference.std(1, ddof=1) / np.sqrt(worlds)
    np.testing.assert_array_less(np.abs(difference.mean(1)), 4 * standard_error)


def test_gpu_blocked_draft_logits_match_unblocked(monkeypatch):
    """Scoring legal pairs in blocks of PAIRS_MAX gives one pass's logits, at
    every step of a game and with a seat mask: the same legal slots and best
    moves, each logit within 1e-5. Not bit for bit: how BLAS splits a
    matmul's rows depends on their count. Over one age at 5p, blocks of 64,
    1000, 1024 and 4096 rows matched one pass's bits at 15, 0, 35 and 36 of
    36 checks, the rest off by about 1e-6."""
    import torch

    from py7wonders_ml import gpu_rollout
    from py7wonders_ml.gpu_engine import Content, Engine

    players, tables = 5, 512
    engine = Engine(Content("cpu"), players, "random", "eager")
    policy = gpu_rollout.GreedyPolicy(_sharp_net(7), engine.c)
    seats = torch.arange(tables * players) % 3 != 0
    with torch.no_grad():
        state = engine.setup(list(range(tables)))
        for _ in range(8):
            d = engine.derive(state)
            legal = engine.legal(state, d)
            h = policy.state(engine.observe(state, d).reshape(tables * players, -1))
            dynamic = engine.action_dynamic(state, d, legal)
            pairs = int(legal.mask.sum())
            whole = [policy.draft_logits(h, state, legal, dynamic), policy.draft_logits(h, state, legal, dynamic, seats)]
            monkeypatch.setattr(gpu_rollout, "PAIRS_MAX", 1000)
            assert pairs > 1000 * 4, "the test needs many blocks"
            blocked = [policy.draft_logits(h, state, legal, dynamic), policy.draft_logits(h, state, legal, dynamic, seats)]
            monkeypatch.undo()
            for one, many in zip(whole, blocked, strict=True):
                assert torch.equal(torch.isfinite(one), torch.isfinite(many))
                assert torch.equal(one.argmax(1), many.argmax(1))
                legal_slots = torch.isfinite(one)
                torch.testing.assert_close(many[legal_slots], one[legal_slots], rtol=0.0, atol=1e-5)
            engine.step(state, d, legal, gpu_rollout.choose(engine, state, d, legal, policy))


@pytest.mark.parametrize(("device", "index"), [("cuda", 3), ("cuda:1", 1)])
def test_share_device_caps_an_indexed_device(monkeypatch, device, index):
    """molab passes a bare "cuda", which torch's cap rejects without an index."""
    import torch
    from torch._utils import _get_device_index

    from py7wonders_ml import gpu_rollout

    calls = []

    def cap(fraction, target):
        calls.append((fraction, _get_device_index(target, optional=False)))

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", cap)
    gpu_rollout.share_device(device)
    gpu_rollout.share_device("cpu")
    assert calls == [(gpu_rollout.GPU_MEMORY_SHARE_MAX, index)]
