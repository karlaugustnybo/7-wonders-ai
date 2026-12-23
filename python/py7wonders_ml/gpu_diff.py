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
    ENGINE_MODES,
    PHASE_DISCARD_BUILD,
    SIDES,
    Content,
    Engine,
    State,
)
from .gpu_edifice import PHASE_CHOICE, PHASE_PENALTY, EdificeContent, EdificeEngine
from .gpu_leaders import PHASE_POWER, LeadersContent, LeadersEngine

STEPS_MAX = 100_000_000  # a guard on the play loop, far above any run


def packed_actions(engine: Engine, state: State):
    """The GPU's legal actions packed as `VecEnv.observe(None)` packs them.

    Returns (counts [T*N], obs [rows, D], features [actions, F],
    ids [actions], slot of each action [actions]) with rows and actions in
    table, seat, slot order.
    """
    t, n = state.tables, state.players
    dev = engine.device
    d = engine.derive(state)
    legal = engine.legal(state, d)
    obs = engine.observe(state, d)
    feat, ids = engine.features(state, d, legal)
    mask = legal.mask.reshape(t * n, engine.c.slots)
    counts = mask.sum(1)
    blocks = engine.special_rows(state, d, legal)
    for rows, _, _, special in blocks:
        counts[rows] = special.sum(1)
    offsets = counts.cumsum(0) - counts
    total = int(counts.sum())
    width = feat.shape[3]
    out_feat = torch.zeros((total, width), device=dev)
    out_ids = torch.zeros(total, dtype=torch.int64, device=dev)
    out_slot = torch.zeros(total, dtype=torch.int64, device=dev)
    rank = mask.long().cumsum(1) - 1
    row, slot = mask.nonzero(as_tuple=True)
    at = offsets[row] + rank[row, slot]
    out_feat[at] = feat.reshape(t * n, engine.c.slots, width)[row, slot]
    out_ids[at] = ids.reshape(t * n, engine.c.slots)[row, slot]
    out_slot[at] = slot
    for rows, block_feat, block_ids, special in blocks:
        rank = special.long().cumsum(1) - 1
        k, pos = special.nonzero(as_tuple=True)
        at = offsets[rows[k]] + rank[k, pos]
        out_feat[at] = block_feat[k, pos]
        out_ids[at] = block_ids[k, pos]
        out_slot[at] = pos
    acting = counts > 0
    out_obs = obs.reshape(t * n, -1)[acting]
    return counts, out_obs, out_feat, out_ids, out_slot, (d, legal)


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
    # The first differing row's columns, rather than the whole row.
    here = where[where[:, 0] == first[0]][:12]
    values = ", ".join(f"[{', '.join(map(str, at[1:]))}] {rust[tuple(at)]} vs {gpu[tuple(at)]}" for at in here)
    raise AssertionError(
        f"{name}: {len(where)} differences{detail}, first in row {first[0]}, Rust vs GPU at {values}"
        + (f" (table seat {rows[first[0]]})" if rows is not None else "")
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
    leaders: str = "off",
    additional_wonders: bool = False,
    edifice: bool = False,
) -> dict:
    """Play `games` finished games in lockstep; raise on the first difference.

    Moves are uniformly random, or with `model` (an `ActionScoringNet`)
    `trainer.greedy_act`'s on Rust's rows. Then `gpu_rollout.GreedyPolicy`
    also picks on the GPU's rows, and the stats count the decisions where it
    picked differently (a float near-tie); both engines play Rust's pick.
    With `leaders` (`VecEnv`'s decks) both play Leaders, dealt by Rust, and
    with `additional_wonders` Carthage is among the boards; a `content` given
    must then deal it too. With `edifice` both play Edifice, dealt by Rust,
    whose tables always deal the additional wonders.
    """
    assert sides in SIDES
    content = content or make_content(device, leaders, additional_wonders, edifice)
    assert content.additional_wonders == (additional_wonders or edifice), "the content deals the same boards as Rust"
    engine = (EdificeEngine if edifice else Engine if leaders == "off" else LeadersEngine)(content, players, sides, mode)
    venv = py7wonders.VecEnv(
        num_envs=num_envs,
        players=players,
        seed=seed,
        wonder_sides=sides,
        canonical_payments=True,
        leaders=leaders,
        additional_wonders=additional_wonders,
        edifice=edifice,
    )

    def dealt(tables: np.ndarray, seeds: list[int]) -> State:
        if leaders == "off" and not edifice:
            return engine.setup(seeds)
        return engine.from_words(torch.from_numpy(state_words_rust(venv, num_envs)[tables]))

    state = dealt(np.arange(num_envs), list(range(seed, seed + num_envs)))
    next_seed = seed + num_envs
    choice_rng = np.random.default_rng(seed)
    policy = None if model is None else GreedyPolicy(model.to(device), engine.c)
    finished = steps = decisions = actions_seen = discard_builds = leader_powers = pawn_picks = penalty_picks = second_effects = disagreements = 0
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
        _compare("counts", counts, g_counts.cpu().numpy())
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
        leader_powers += int((state.phase == PHASE_POWER).sum())
        pawn_picks += int((state.phase == PHASE_CHOICE).sum())
        penalty_picks += int((state.phase == PHASE_PENALTY).sum())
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
        second_effects += int((engine.c.board_second_mask[state.wonder[torch.as_tensor(finished_tables, device=engine.device)]] > 0).sum())
        if len(finished_tables):
            seeds = list(range(next_seed, next_seed + len(finished_tables)))
            next_seed += len(finished_tables)
            index = torch.as_tensor(finished_tables, device=engine.device)
            state.assign(index, dealt(finished_tables, seeds))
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
        "leader_power_steps": leader_powers,
        "pawn_pick_steps": pawn_picks,
        "penalty_pick_steps": penalty_picks,
        "second_effect_seats": second_effects,
        "policy_disagreements": disagreements,
    }


def make_content(device: str, leaders: str, additional_wonders: bool, edifice: bool) -> Content:
    if edifice:
        assert leaders == "off", "the GPU engine does not play Leaders and Edifice together"
        return EdificeContent(device)
    return (Content if leaders == "off" else LeadersContent)(device, additional_wonders)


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
    parser.add_argument("--leaders", choices=("off", "standard", "expert", "random"), default="off")
    parser.add_argument("--additional-wonders", action="store_true", help="deal BGA's additional wonders (Carthage) too")
    parser.add_argument("--edifice", action="store_true", help="play Edifice, which deals the additional wonders and Ur")
    parser.add_argument("--model", help="checkpoint whose greedy moves both engines play")
    parser.add_argument("--engine", choices=list(ENGINE_MODES), default="eager", help="gpu_engine.ENGINE_MODES")
    args = parser.parse_args(argv)
    content = make_content(args.device, args.leaders, args.additional_wonders, args.edifice)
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
            args.leaders,
            args.additional_wonders,
            args.edifice,
        )
        total += stats["games"]
        print(f"[gpu_diff] {stats}  {time.time() - start:.0f}s", flush=True)
    print(
        f"[gpu_diff] PASS ({args.engine}): {total} games identical to Rust over {len(configs)} configurations",
        flush=True,
    )


if __name__ == "__main__":
    main()
