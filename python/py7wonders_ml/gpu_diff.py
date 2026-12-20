"""Differential test of the GPU engine against Rust's `VecEnv`.

Both play the same deals in lockstep with uniformly random legal moves.
Every step compares the legal-action counts, observations, action features
and card ids (bit for bit), then the step results and the full state words
(including the RNG). Any difference raises with the table, seat and values.

    python -m py7wonders_ml.gpu_diff --games 100000 --device cuda
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import py7wonders

from . import gpu_rollout, trainer
from .gpu_rollout import GreedyPolicy
from .gpu_engine import (
    ACTION_FEATURES,
    ENGINE_MODES,
    OBSERVATION_SIZE,
    PHASE_DISCARD_BUILD,
    SIDES,
    SLOTS,
    Content,
    Engine,
    State,
)

STEPS_MAX = 100_000_000  # a guard on the play loop, far above any run


def packed_actions(engine: Engine, state: State):
    """The GPU's legal actions packed as `VecEnv.observe(None)` packs them.

    Returns (counts [T*N] int64 numpy, obs [rows, 309], features
    [actions, 46], ids [actions], slot of each action [actions], with a
    discard build's pile position in place of a slot) with rows and actions
    in table, seat, slot order. The counts are the one read back from the
    device; the rest stays there.
    """
    t, n = state.tables, state.players
    dev = engine.device
    d = engine.derive(state)
    legal = engine.legal(state, d)
    obs = engine.observe(state, d)
    feat, ids = engine.features(state, d, legal)
    mask = legal.mask.reshape(t * n, SLOTS)
    counts = mask.sum(1)
    db_tables = (
        ((state.phase == PHASE_DISCARD_BUILD) & ~state.retired).nonzero().squeeze(1)
    )
    db_rows = db_feat = db_ids = db_mask = None
    if db_tables.numel():
        builder, db_mask = engine.discard_builds(state, d, db_tables)
        db_feat, db_ids = engine.discard_build_features(state, d, db_tables, builder)
        db_rows = db_tables * n + builder
        counts[db_rows] = db_mask.sum(1)
    offsets = counts.cumsum(0) - counts
    counts_host = counts.cpu().numpy().astype(np.int64)
    total = int(counts_host.sum())
    out_feat = torch.zeros((total, ACTION_FEATURES), device=dev)
    out_ids = torch.zeros(total, dtype=torch.int64, device=dev)
    out_slot = torch.zeros(total, dtype=torch.int64, device=dev)
    rank = mask.long().cumsum(1) - 1
    row, slot = mask.nonzero(as_tuple=True)
    at = offsets[row] + rank[row, slot]
    out_feat[at] = feat.reshape(t * n, SLOTS, ACTION_FEATURES)[row, slot]
    out_ids[at] = ids.reshape(t * n, SLOTS)[row, slot]
    out_slot[at] = slot
    if db_rows is not None:
        rank = db_mask.long().cumsum(1) - 1
        k, pos = db_mask.nonzero(as_tuple=True)
        at = offsets[db_rows[k]] + rank[k, pos]
        out_feat[at] = db_feat[k, pos]
        out_ids[at] = db_ids[k, pos]
        out_slot[at] = pos
    # Indices from the host's counts: a mask would read its size back again.
    acting = torch.from_numpy(np.flatnonzero(counts_host > 0)).to(dev)
    out_obs = obs.reshape(t * n, OBSERVATION_SIZE)[acting]
    return counts_host, out_obs, out_feat, out_ids, out_slot, (d, legal)


def _compare(name, rust, gpu, rows=None):
    rust = np.asarray(rust)
    gpu = np.asarray(gpu)
    if rust.shape != gpu.shape:
        raise AssertionError(f"{name}: shape {rust.shape} (Rust) vs {gpu.shape} (GPU)")
    if rust.dtype == np.float32:
        same = rust.view(np.int32) == gpu.astype(np.float32).view(np.int32)
    else:
        same = rust == gpu
    if same.all():
        return
    where = np.argwhere(~same)
    first = tuple(where[0])
    detail = ""
    if rust.dtype == np.float32:
        # Says at once whether a difference is rounding (1 ulp) or a real one.
        ulps = np.abs(rust.view(np.int32).astype(np.int64) - gpu.astype(np.float32).view(np.int32).astype(np.int64))[~same]
        columns = np.unique(where[:, -1]) if rust.ndim > 1 else []
        detail = f", max {int(ulps.max())} ulp, columns {list(columns[:20])}"
    raise AssertionError(
        f"{name}: {len(where)} differences{detail}, first at {first}: "
        f"Rust {rust[first[0]]} vs GPU {gpu[first[0]]}"
        + (f" (row {rows[first[0]]})" if rows is not None else "")
    )


def lockstep(
    players: int,
    sides: str,
    games: int,
    num_envs: int,
    seed: int,
    device: str,
    content: Content | None = None,
    model=None,
    mode: str = "eager",
) -> dict:
    """Play `games` finished games in lockstep; raise on the first difference.

    Moves are uniformly random, or with `model` (an `ActionScoringNet`)
    `trainer.greedy_act`'s on Rust's rows. Then `gpu_rollout.GreedyPolicy`
    also picks on the GPU's rows, and the stats count the decisions where it
    picked differently (a float near-tie); both engines play Rust's pick.
    """
    assert sides in SIDES
    content = content or Content(device)
    engine = Engine(content, players, sides, mode)
    venv = py7wonders.VecEnv(
        num_envs=num_envs,
        players=players,
        seed=seed,
        wonder_sides=sides,
        canonical_payments=True,
    )
    state = engine.setup(list(range(seed, seed + num_envs)))
    next_seed = seed + num_envs
    choice_rng = np.random.default_rng(seed)
    policy = None if model is None else GreedyPolicy(model.to(device), engine.c)
    finished = steps = decisions = actions_seen = discard_builds = disagreements = 0
    words = state_words_rust(venv, num_envs)
    _compare("initial state words", words, engine.to_words(state).cpu().numpy())
    for _ in range(STEPS_MAX):
        if finished >= games:
            break
        rows_rust, index = trainer.observe_rows(venv, None, half=False)
        counts = np.zeros(num_envs * players, np.int32)
        counts[index] = rows_rust.counts.numpy()
        obs = rows_rust.obs.numpy()
        features = rows_rust.action_features.numpy()
        ids = rows_rust.action_ids.numpy().astype(np.int32)
        g_counts, g_obs, g_feat, g_ids, g_slot, (d, legal) = packed_actions(
            engine, state
        )
        _compare("counts", counts, g_counts)
        rows = np.flatnonzero(counts > 0)
        _compare("observations", obs, g_obs.cpu().numpy(), rows)
        action_rows = np.repeat(np.arange(len(counts)), counts)
        _compare("action features", features, g_feat.cpu().numpy(), action_rows)
        _compare("card ids", ids, g_ids.cpu().numpy(), action_rows)

        acting = counts > 0
        offsets = np.cumsum(counts) - counts
        slots = g_slot.cpu().numpy()
        if model is None:
            # Uniform random legal moves, the same for both.
            pick = np.floor(choice_rng.random(len(counts)) * np.maximum(counts, 1)).astype(np.int64)
        else:
            pick = np.zeros(len(counts), np.int64)
            pick[index] = trainer.greedy_act(model, rows_rust)[0].numpy()
            mine = gpu_rollout.choose(engine, state, d, legal, policy).flatten().cpu().numpy()
            # The GPU's pick as an index among the row's actions, in slot order.
            before = slots < np.repeat(mine, counts)
            gpu_pick = np.add.reduceat(before, offsets[acting]) if acting.any() else before[:0]
            disagreements += int((gpu_pick != pick[acting]).sum())
        choices = np.where(acting, pick, -1).astype(np.int32)
        gpu_choice = np.full(len(counts), -1, np.int64)
        gpu_choice[acting] = slots[offsets[acting] + pick[acting]]
        discard_builds += int((state.phase == PHASE_DISCARD_BUILD).sum())
        done, rank_score, scores = venv.step(choices.tobytes())
        g_done, g_rank, g_scores = engine.step(
            state,
            d,
            legal,
            torch.as_tensor(gpu_choice, device=engine.device).view(num_envs, players),
        )
        done = np.frombuffer(done, np.uint8)
        _compare("done", done.astype(bool), g_done.cpu().numpy())
        _compare(
            "rank_score",
            np.frombuffer(rank_score, np.float32),
            g_rank.flatten().cpu().numpy(),
        )
        _compare(
            "scores",
            np.frombuffer(scores, np.float32),
            g_scores.flatten().cpu().numpy(),
        )
        finished_tables = np.flatnonzero(done)
        if len(finished_tables):
            seeds = list(range(next_seed, next_seed + len(finished_tables)))
            next_seed += len(finished_tables)
            index = torch.as_tensor(finished_tables, device=engine.device)
            state.assign(index, engine.setup(seeds))
        _compare(
            "state words",
            state_words_rust(venv, num_envs),
            engine.to_words(state).cpu().numpy(),
        )
        finished += len(finished_tables)
        steps += 1
        decisions += int(acting.sum())
        actions_seen += int(counts.sum())
    return {
        "players": players,
        "sides": sides,
        "games": finished,
        "steps": steps,
        "decisions": decisions,
        "actions": actions_seen,
        "discard_build_steps": discard_builds,
        "policy_disagreements": disagreements,
    }


def state_words_rust(venv, num_envs: int) -> np.ndarray:
    return np.frombuffer(venv.export_states(), np.int32).reshape(num_envs, -1)


def main(argv: list[str] | None = None) -> None:
    from . import resources

    resources.apply_limits()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--games", type=int, default=1000, help="total over every configuration"
    )
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--players", type=int, nargs="*", default=[3, 4, 5, 6, 7])
    parser.add_argument("--sides", nargs="*", default=list(SIDES))
    parser.add_argument("--model", help="checkpoint whose greedy moves both engines play")
    parser.add_argument("--engine", choices=list(ENGINE_MODES), default="eager", help="gpu_engine.ENGINE_MODES")
    args = parser.parse_args(argv)
    content = Content(args.device)
    model = None
    if args.model:
        from . import action_net

        model = action_net.load(args.model).to(args.device).eval()
    configs = [(p, s) for p in args.players for s in args.sides]
    per = -(-args.games // len(configs))  # ceiling: the total is at least --games
    total = 0
    start = time.time()
    for i, (players, sides) in enumerate(configs):
        stats = lockstep(
            players,
            sides,
            per,
            args.num_envs,
            args.seed + i * 10_000_000,
            args.device,
            content,
            model,
            args.engine,
        )
        total += stats["games"]
        print(f"[gpu_diff] {stats}  {time.time() - start:.0f}s", flush=True)
    print(
        f"[gpu_diff] PASS ({args.engine}): {total} games identical to Rust over {len(configs)} configurations",
        flush=True,
    )


if __name__ == "__main__":
    main()
