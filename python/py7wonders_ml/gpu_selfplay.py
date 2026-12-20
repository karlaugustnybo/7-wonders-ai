"""Self-play PPO with its tables on the GPU: ``selfplay --rollout-device gpu``.

``gpu_engine`` steps the tables on the network's device, so Rust no longer
caps how many decisions an iteration plays. Each step the engine packs its
acting seats' rows exactly as ``VecEnv.observe`` packs them
(``gpu_diff.packed_actions``, bit for bit), the trainer's own
``act_on_device_launch`` scores and samples them, and each chosen move
goes back into the engine as its slot. Everything after the games is the
VecEnv path's: ``settle_games`` (GAE with the shaping potential),
``finished_data`` and ``ppo_update``. A checkpoint trained here is the same
kind as one trained on VecEnv and plays the same in Rust
(``tests/test_gpu_selfplay.py`` checks the inputs, logits and sampling).

Each iteration deals ``--games`` fresh tables, split over the player
counts, and plays every one to its end, as ``--sync-tables`` does, so no
move is thrown away. The engine has no teacher (``tuned`` lives in Rust):
every seat is the learner's or a network opponent's (``check_args``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import action_net, gpu_rollout
from .action_net import ActionScoringNet
from .gpu_diff import packed_actions
from .gpu_engine import Content, Derived, Engine, Legal, State
from .trainer import (
    ROLLOUT_STEPS_MAX,
    League,
    Rows,
    Stopwatch,
    TablesPlayed,
    act_on_device,
    acting_hand_slots,
    aux_targets,
    device_of,
    final_reward,
    finished_data,
    learner_seats,
    opponent_table,
    point_margins,
    ppo_update,
    samples_on_device,
    settle_games,
)

# Tables per player count and iteration. At 7 players of self-play a table
# leaves ~140 learner rows of ~3 KB on the device until the update, so this
# bounds an iteration's rows near 3.5 GB, well inside share_device's cap.
TABLES_MAX = 8192
# Deals live far above VecEnv's training seeds (below 9e8) and the arena's
# held-out deals (from 9e8), 2^32 per player count, so none ever repeats.
DEALS_BASE = 1 << 40
DEALS_PER_COUNT = 1 << 32


def check_args(args) -> None:
    """Refuse what this path does not play. Its scope is the clean recipe:
    canonical payments, any wonder sides, --shaping, all-learner tables and
    network opponents. Called by ``trainer.parse_args``, before anything loads."""
    assert args.canonical_payments, "--rollout-device gpu needs --canonical-payments: gpu_engine lists only canonical payments"
    unsupported = {
        "--memory": args.memory,
        "--oracle": args.oracle,
        "--belief-coef": args.belief_coef,
        "--pass-gain": args.pass_gain,
        "--styles": args.styles,
        "--rnad": args.rnad,
        "--critic": args.critic,
        "--fork-groups": args.fork_groups,
        "--league-every": args.league_every,
        "--restart-share": args.restart_share,
        "--parallel-tables": args.parallel_tables,
    }
    used = [flag for flag, value in unsupported.items() if value]
    assert not used, f"selfplay --rollout-device gpu does not support {' '.join(used)}"
    assert args.self_play_share >= 1 or (args.opponent and args.opponent_share >= 1), (
        "selfplay --rollout-device gpu has no teacher (tuned runs in Rust), so every seat must be the learner's or a "
        "network's: pass --self-play-share 1.0, or --opponent with --opponent-share 1.0 (--self-play-share then sets "
        "the share of all-learner tables)"
    )
    tables = tables_per_count(args)
    assert 1 <= tables <= TABLES_MAX, f"--games gives {tables} tables per player count; at most {TABLES_MAX}"


def tables_per_count(args) -> int:
    return args.games // len(args.players)


@dataclass
class Tables:
    """One player count's engine and the deals it hands out."""

    engine: Engine
    count: int  # tables per iteration
    seed_base: int
    dealt: int = 0

    def deal(self) -> tuple[np.ndarray, State]:
        """``count`` fresh deals: their seeds (uint64) and dealt tables."""
        assert self.dealt + self.count <= DEALS_PER_COUNT, "this player count's deals are used up"
        seeds = self.seed_base + self.dealt + np.arange(self.count, dtype=np.uint64)
        self.dealt += self.count
        return seeds, self.engine.setup([int(s) for s in seeds])


def setup(args, model, opponents: League) -> list[Tables]:
    """One ``Tables`` per player count on the model's device, after checking
    that every network samples on the device and reads no hands."""
    assert type(model) is ActionScoringNet, "the GPU path trains a plain ActionScoringNet"
    assert action_net.hand_slots(model) == 0, "the GPU engine gives no hand inputs (--memory)"
    for name, member in zip(opponents.names, opponents.members):
        assert samples_on_device(member), f"opponent {name} needs the host (biases, styles, ratings or latents)"
        assert acting_hand_slots(member.model) == 0, f"opponent {name} reads hands, which the GPU engine does not give"
    device = device_of(model)
    # Other runs share the GPU: cap this one as the GPU rollouts do.
    gpu_rollout.share_device(device)
    content = Content(device)
    # Each count's tables keep one shape, so the engine compiles once per count.
    mode = "compiled" if device.type == "cuda" else "eager"
    return [
        Tables(Engine(content, players, args.wonder_sides, mode), tables_per_count(args), DEALS_BASE + (args.seed * len(args.players) + k) * DEALS_PER_COUNT)
        for k, players in enumerate(args.players)
    ]


def iteration(args, model, optimizer, tables: list[Tables], rng, clock: Stopwatch, opponents: League) -> dict:
    """``trainer.selfplay_iteration`` on GPU tables: play every count's
    fresh tables to their end, then one PPO update on all their rows."""
    weights = opponents.weights()
    parts = [play(args, model, t, opponents.members, weights, clock) for t in tables]
    with clock("book"):
        data, counts = finished_data([p for part in parts for p in part.played], [], device_of(model))
    with clock("update"):
        stats = ppo_update(args, model, optimizer, data, counts, rng)
    opponents.record(
        np.concatenate([m for part in parts for m in part.league_member]).astype(np.int64),
        np.concatenate([r for part in parts for r in part.league_rank]).astype(np.float64),
    )
    league = {"league": len(opponents), "league_rank_min": float(opponents.rank().min())} if len(opponents) else {}
    return {
        "games": sum(part.games for part in parts),
        "steps": sum(part.steps for part in parts),
        "learner_rank": float(np.concatenate([r for part in parts for r in part.learner_rank]).mean()),
        **league,
        **stats,
    }


def play(args, model, tables: Tables, members: list, weights: np.ndarray, clock: Stopwatch) -> TablesPlayed:
    """Deal ``tables``' fresh tables and play them all to their end,
    recording the learner's decisions; then settle their returns. Seats go
    to the learner and league members by seed, as on VecEnv."""
    players = tables.engine.players
    with clock("table"):
        seeds, state = tables.deal()
    table_learner = learner_seats(seeds, players, args.self_play_share)
    table_opponent = opponent_table(seeds, args.opponent_share, weights)
    seat_owner = np.where(table_learner.reshape(-1), -1, np.repeat(table_opponent, players))
    assert (table_learner.all(1) | (table_opponent >= 0)).all(), "a table would seat the teacher"
    played, outcomes = [], []
    for t in range(ROLLOUT_STEPS_MAX):
        with clock("table"):
            observed = observe(tables.engine, state)
        if observed is None:
            break
        with clock("act"):
            choices = np.full(len(seeds) * players, -1, np.int32)
            step_played = act_on_device(model, members, observed.rows, observed.seat_index, seat_owner[observed.seat_index], choices)
        if step_played is not None:
            if args.shaping:
                with clock("book"):
                    points = observed.derived.score.float().cpu().numpy()
                    step_played.potential = args.shaping * point_margins(points)[step_played.seat_index]
            step_played.step = t
            played.append(step_played)
        with clock("table"):
            outcomes.append(tables.engine.step(state, observed.derived, observed.legal, observed.engine_choices(choices)))
    else:
        raise AssertionError(f"tables still playing after {ROLLOUT_STEPS_MAX} steps")
    with clock("book"):
        return settle(args, played, outcomes, table_learner, table_opponent)


def settle(args, played: list, outcomes: list, table_learner: np.ndarray, table_opponent: np.ndarray) -> TablesPlayed:
    """Read the step results back in one copy and settle every game, each
    finished exactly once."""
    tables, players = table_learner.shape
    done, rank_score, scores = (torch.stack(part).cpu().numpy() for part in zip(*outcomes))
    assert (done.sum(0) == 1).all(), "every table finishes exactly once"
    finishes = {}
    for t in np.flatnonzero(done.any(1)):
        ended = np.flatnonzero(done[t])
        finishes[int(t)] = (ended, final_reward(args, rank_score[t, ended], scores[t, ended]), aux_targets(scores[t, ended]))
    settle_games(played, finishes, tables * players, players, args.gae_lambda)
    final_rank = rank_score.sum(0)  # zero but at each table's finish
    league = (table_opponent >= 0) & ~table_learner.all(1)
    return TablesPlayed(
        played=played,
        forked=[],
        games=tables,
        steps=len(outcomes),
        learner_rank=[final_rank[table_learner]],
        league_member=[table_opponent[league]],
        league_rank=[(final_rank * table_learner).sum(1)[league] / table_learner.sum(1)[league]],
    )


@dataclass
class Observed:
    """One step's acting rows as ``trainer.observe_rows`` gives them: the
    rows' counts and offsets on the host, everything else on the device."""

    rows: Rows
    seat_index: np.ndarray  # [rows] table * players + seat
    slot: torch.Tensor  # [actions] each action's slot, or pile position for a discard build
    derived: Derived
    legal: Legal
    seats: int

    def engine_choices(self, choices: np.ndarray) -> torch.Tensor:
        """``choices`` ([seats] index among each row's actions, -1 sitting
        out) as ``Engine.step`` reads them: [T, N] slots, -1 sitting out."""
        at = self.rows.offsets.numpy() + choices[self.seat_index]
        packed = torch.from_numpy(np.concatenate([self.seat_index, at])).to(self.slot.device)
        seat_d, at_d = packed.split(len(self.seat_index))
        out = torch.full((self.seats,), -1, dtype=torch.int64, device=self.slot.device)
        out[seat_d] = self.slot[at_d]
        return out.view(self.derived.score.shape)


def observe(engine: Engine, state: State) -> Observed | None:
    """The acting seats' rows, or None once every table is over."""
    counts, obs, features, ids, slot, (d, legal) = packed_actions(engine, state)
    seat_index = np.flatnonzero(counts > 0)
    if len(seat_index) == 0:
        return None
    kept = torch.from_numpy(counts[seat_index])
    empty = obs.new_empty(0)
    rows = Rows(
        obs=obs,
        action_features=features,
        action_ids=ids,
        offsets=torch.cumsum(kept, 0) - kept,
        counts=kept,
        target=empty,
        value_target=empty,
        logp=empty,
        value=empty,
        aux_target=empty,
        policy_target=empty,
        potential=empty,
        reward=empty,
        hands=torch.zeros((len(seat_index), 0, action_net.HAND_CARDS), dtype=torch.int16, device=obs.device),
    )
    return Observed(rows, seat_index, slot, d, legal, len(counts))
