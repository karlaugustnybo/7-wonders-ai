"""Offline expert iteration: pay for a wide search once, then reuse its labels.

Online ExIt (trainer ``exit``) labelled each decision with a 4 x 16 search and
used each label once; at 16 worlds most labels were noise. Here a ``label``
run plays greedy self-play and searches a share of the decisions with many
worlds (y10: 256 worlds resolve calls 16 cannot), and writes the positions
with each candidate's mean rank score and paired z-score to shards. A ``fit``
run then trains on those shards for several epochs, keeping a held-out split
of whole games.

    trainer label --init MODEL --players 3,7 --worlds 256 --minutes 90 --out DIR
    trainer label --init MODEL --worlds 16 --search-worlds-max 128 --rollout-depth 6 \
        --wonder-sides random --minutes 90 --out DIR

With ``--search-worlds-max`` a row adds ``--worlds`` worlds at a time while
its best alternative and the top move are within |z| < 2, so clear positions
stop at 16 worlds and the budget goes to the close calls the network gets
wrong (at 7p, 16-128 adaptive matched 256 fixed at a third of the time).
Stopping once |z| clears 2 inflates z a little at that bar; each row stores
the worlds it played. ``--rollout-depth 6`` scores rollouts with the value
head after six steps, as strong as full games and 1.6x faster (z6).

``--players 3,7`` plays one group of ``--num-envs`` tables per player count,
stepped in turn, so each shard mixes them (a 7p step gives more rows) and a
fit is not tuned to one table size; each row stores its player count.

    trainer fit --init MODEL --data DIR/labels-000.pt ... --out DIR

The fit target keeps the network's own distribution and moves only the mass
on the searched candidates: candidate ``k`` gets ``prior_k * exp(z_scale *
z_k)``, renormalised to the candidates' prior mass, where ``z_k`` is its
paired z-score against the policy's top move. Undecided calls (z near 0) leave
the policy as it was; with ``z_scale`` 1.7, ``exp(1.7 z)`` is about the odds
that ``k`` beats the top move. The value head learns the top move's mean
over the search's worlds, far less noisy than one game's result.

``label --planner pikl@LAMBDA:SPEC`` labels a people field that plans
(``search_arena``'s ``pikl@`` seat) instead: every seat is the planner,
draws its move as it does in the arena, and each row stores the planner's
candidates, their prior (logit / T) and mean rank score. ``fit`` on such
shards learns the planner's own distribution, softmax(prior + mean /
lambda) over its candidates, so the trainer can play the planning field as
one network without paying for its search:

    trainer label --init PEOPLE --planner 'pikl@0.03:PEOPLE@1^0.05:STRONG' \
        --candidates 4 --worlds 64 --players 3,4,5,6,7 --wonder-sides random --out DIR
    trainer fit --init PEOPLE --data DIR/labels-*.pt --out DIR

``label --games GAMES.json.gz --rollouts SPEC`` labels real positions
instead: every person's turn in exported BGA train games (``real_regret
export``), searched as the app searches, with the people persona ``SPEC``
in the other seats. A fit then corrects the network where people's games
go, which self-play never visits (outside review, 2026-12-21):

    trainer label --init B-REF --games hf:people/base-v2/base-v2-train-b-games.json.gz \
        --rollouts 'mix:PEOPLE@1^0.05:B-REF' --candidates 8 --worlds 64 --rollout-device gpu --out DIR

Shards keep the hands each seat remembers this age (``VecEnv.hands``). The
search's worlds keep those cards (``agents::rollout::determinize``), and in
3p every hand comes back to its seat within the age, so from the fourth
turn the search knows every hand while the network's observation does not.
``fit --memory`` gives the network those hands (zero-initialised, so it
starts as the init plays), to test whether that gap is why fits memorise
the search's corrections without generalising them (z2a, z8).
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import gzip  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net, bga_games  # noqa: E402
from .search_arena import Planned, Planner, load_field, planned, rollout_personas  # noqa: E402
from .trainer import (  # noqa: E402
    ARENA_DEAL_BASE,
    BRANCH_TABLES_MAX,
    Pending,
    Rows,
    acting_hand_slots,
    add_rollout_args,
    arena_strength,
    aux_targets,
    candidate_means,
    concat,
    device_of,
    observe_rows,
    observe_threads,
    paired_z,
    policy_act,
    search_tables_max,
    search_worlds,
    settle,
    step,
    teacher_policy,
    train_imitation,
    width_groups,
)

Z_LIMIT = 8.0  # |z| beyond this is certain; a constant difference reports 1e9
PRIOR_CHUNK_ROWS = 4096  # rows per forward pass when computing the prior
PROGRESS_SECONDS = 300  # label: a progress line at most this often
LABEL_SEED_BASE = 700_000_000  # label deals: away from the trainer's and the arenas'
LABEL_SEED_STRIDE = 10_000_000  # deal seeds per label run (per --seed)
LABEL_SEED_GROUP_STRIDE = 1_000_000  # per player count within a run; each finished table uses one


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.mode == "label" and args.games:
        label_games(args)
    elif args.mode == "label":
        label(args)
    else:
        fit(args)


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.trainer label|fit")
    ap.add_argument("mode", choices=["label", "fit"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", required=True, help="label: the network that plays and searches; fit: the network to train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=60.0, help="wall-clock budget")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # label
    ap.add_argument("--players", default="3", help="label: comma-separated player counts, one table group each")
    ap.add_argument("--num-envs", type=int, default=64, help="label: tables played at once")
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--label-share", type=float, default=1.0, help="label: share of open decisions searched")
    ap.add_argument(
        "--wonder-sides",
        choices=("day", "night", "random"),
        default="day",
        help="label: wonder sides of the labelled tables (random: a coin flip per board)",
    )
    ap.add_argument("--shard-minutes", type=float, default=15.0, help="label: write a shard this often")
    ap.add_argument("--planner", help="label: every seat plays this pikl@LAMBDA:SPEC planner and rows store its distribution (search_arena)")
    ap.add_argument("--games", help="label: search the positions of these exported BGA train games (real_regret export) instead of self-play")
    ap.add_argument("--rollouts", help="label --games: the other seats' persona in the search, a search_arena field spec with one persona")
    ap.add_argument("--games-max", type=int, default=1_000_000, help="label --games: label at most this many games")
    add_rollout_args(ap)
    # fit
    ap.add_argument("--data", nargs="+", default=[], help="fit: label shards")
    ap.add_argument("--epochs", type=int, default=20, help="fit: passes over the training split")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--z-scale", type=float, default=1.7, help="fit: candidate weight exp(z_scale * z) on the prior")
    ap.add_argument("--value-target", choices=["search", "outcome"], default="search")
    ap.add_argument("--heldout-every", type=int, default=10, help="fit: every Nth game is held out")
    ap.add_argument("--minibatch-slots", type=int, default=16_384)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--memory", action="store_true", help="fit: give the network the hands its seat remembers (zero-initialised)")
    args = ap.parse_args(argv)
    # train_imitation's knobs this mode does not expose.
    args.aux_coef = 0.0
    args.belief_coef = 0.0
    if args.mode == "label":
        # Real games come at every table size; --players picks self-play's.
        args.players = list(range(3, 8)) if args.games else [int(p) for p in args.players.split(",")]
        assert all(3 <= p <= 7 for p in args.players), "player counts are 3..7"
        assert len(set(args.players)) == len(args.players), "a player count is repeated"
        assert len(args.players) * LABEL_SEED_GROUP_STRIDE <= LABEL_SEED_STRIDE, "too many player counts for the seed block"
        assert args.worlds >= 2, "paired z-scores need two worlds"
        assert args.candidates * args.worlds <= BRANCH_TABLES_MAX, "one row forks too many worlds"
        assert args.mcts == 0, "label searches with rollouts"
        assert not args.search_oracle, "oracle labels are unlearnable (x6d)"
        if args.games:
            assert args.rollouts, "--games searches as the app does, with --rollouts in the other seats"
            assert not args.planner, "--games labels with the network's search, not a planner"
        if args.planner:
            assert args.planner.startswith("pikl@"), "--planner is pikl@LAMBDA:SPEC"
            assert args.search_worlds_max == 0, "a planner searches fixed worlds, as in the arena"
            assert args.rollout == "network" and args.rollout_depth == 0, "a planner plays its playouts to the end with its network"
            assert args.label_share == 1.0, "every seat plans, so every open decision is labelled"
    else:
        assert args.data, "fit needs --data"
    return args


# ---- label ------------------------------------------------------------------


@dataclass
class LabelTables:
    """One player count's tables: rows wait here until their games end."""

    venv: py7wonders.VecEnv
    pending: Pending
    game: np.ndarray  # game id per table, unique across the run so fit can hold out whole games
    waiting: list[tuple[Rows, dict[str, np.ndarray]]]


def label(args) -> None:
    if args.rollout_device == "gpu":
        from . import gpu_rollout

        gpu_rollout.share_device(args.device)
    planner = load_planner(args.planner, args.device) if args.planner else None
    # A planner's people network deals the tables (payments, action inputs) and plays.
    model = action_net.load(args.init).to(args.device).eval() if planner is None else planner.persona.model
    # At least the remembered hands, for fit --memory; a model without the
    # memory encoder ignores them.
    hand_slots = max(action_net.hand_slots(model), action_net.HAND_SEATS)
    assert LABEL_SEED_BASE + (args.seed + 1) * LABEL_SEED_STRIDE <= ARENA_DEAL_BASE, "label deals would reach the arena's"
    games = itertools.count()
    groups = [label_tables(args, model, k, players, games) for k, players in enumerate(args.players)]
    tables_total = args.num_envs * len(groups)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ready: list[tuple[Rows, dict[str, np.ndarray]]] = []
    shard = 0
    start = last_shard = time.time()
    labelled = 0
    print(
        f"label: players={args.players} tables={args.num_envs} per count, candidates={args.candidates} worlds={args.worlds}"
        f" worlds_max={max(args.worlds, args.search_worlds_max)} depth={args.rollout_depth} sides={args.wonder_sides} device={args.device}",
        flush=True,
    )
    steps = 0
    last_progress = start
    while time.time() - start < args.minutes * 60:
        for group in groups:
            labelled += label_step(args, model, hand_slots, group, games, rng, planner)
            ready += [w for w in group.waiting if not torch.isnan(w[0].value_target).any()]
            group.waiting = [w for w in group.waiting if torch.isnan(w[0].value_target).any()]
        steps += 1
        # Rows wait for their game to end, so a planner run can go an hour
        # without a shard; this line shows it is moving.
        if time.time() - last_progress >= PROGRESS_SECONDS:
            print(f"{time.time() - start:6.0f}s  step {steps}: {labelled} labelled, {len(ready)} steps ready", flush=True)
            last_progress = time.time()
        if time.time() - last_shard >= args.shard_minutes * 60 and ready:
            write_shard(out / f"labels-{shard:03d}.pt", ready, args, planner)
            print(f"{time.time() - start:6.0f}s  shard {shard}: {shard_summary(ready, args)}; {labelled} labelled", flush=True)
            shard, ready, last_shard = shard + 1, [], time.time()
    if ready:
        write_shard(out / f"labels-{shard:03d}.pt", ready, args, planner)
        print(f"{time.time() - start:6.0f}s  shard {shard}: {shard_summary(ready, args)} (last)", flush=True)
    games_done = next(games) - tables_total
    dropped = sum(len(group.waiting) for group in groups)
    print(f"done; {labelled} labelled, {games_done} games; {dropped} unfinished steps dropped", flush=True)


def label_tables(args, model, index: int, players: int, games: itertools.count) -> LabelTables:
    venv = py7wonders.VecEnv(
        num_envs=args.num_envs,
        players=players,
        seed=LABEL_SEED_BASE + args.seed * LABEL_SEED_STRIDE + index * LABEL_SEED_GROUP_STRIDE,
        wonder_sides=args.wonder_sides,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=action_net.uses_pass_gain(model),
        threads=observe_threads(),
    )
    game = np.fromiter(games, np.int64, count=args.num_envs)
    return LabelTables(venv=venv, pending=Pending(args.num_envs), game=game, waiting=[])


def label_step(args, model, hand_slots, group: LabelTables, games: itertools.count, rng, planner=None) -> int:
    """Play one greedy step on ``group``'s tables, searching a share of the
    open decisions, or one step of ``planner`` in every seat, labelling every
    open decision; returns how many rows it labelled."""
    venv, players = group.venv, group.venv.players
    rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
    choices = np.full(venv.num_envs * players, -1, np.int32)
    if planner is None:
        choices[seat_index] = policy_act(model, rows, sample=False)[0].numpy()
        open_rows = np.nonzero(rows.counts.numpy() > 1)[0]
        open_rows = open_rows[rng.random(len(open_rows)) < args.label_share]
        labels = search_labels(args, model, venv, rows, seat_index, open_rows, rng) if len(open_rows) else {}
    else:
        plan = planned(args, planner, venv, rows, seat_index, args.candidates, args.worlds, rng)
        choices[seat_index] = plan.choice
        open_rows = plan.open_rows
        labels = planner_labels(plan)
    if len(open_rows):
        labels["game"] = group.game[seat_index[open_rows] // players]
        labels["players"] = np.full(len(open_rows), players, np.int8)
        picked = rows.select(torch.from_numpy(open_rows))
        picked.action_features = picked.action_features.half()
        group.pending.add(picked, seat_index[open_rows], players)
        group.waiting.append((picked, labels))
    done, rank_score, scores = step(venv, choices)
    settle(group.pending, done, rank_score, scores)
    finished = np.nonzero(done)[0]
    group.game[finished] = np.fromiter(games, np.int64, count=len(finished))
    return len(open_rows)


# ---- label --games: real positions ---------------------------------------------


def label_games(args) -> None:
    """``label --games``: search the decisions people faced at BGA tables,
    as the app does (``--init`` advising, ``--rollouts`` in the other seats),
    and write them as ``label`` does, so ``fit`` moves the network toward
    the search where real games go rather than where self-play goes.

    Every seat's turn is a position, whatever that person then played: the
    label is the search's verdict, not the person's move. Positions of one
    player count wait until ``--num-envs`` of them fill a VecEnv, so one
    search round forks many rows. A row's outcome is the seat's real rank
    score at the table (share of opponents beaten, ties half by points; the
    engine breaks ties on coins, which an export does not keep)."""
    with gzip.open(args.games, "rt") as f:
        exported = json.load(f)
    assert exported["split"] == "train", "only train games are labelled: validation judges the fit"
    if args.rollout_device == "gpu":
        from . import gpu_rollout

        gpu_rollout.share_device(args.device)
    model = action_net.load(args.init).to(args.device).eval()
    personas = rollout_personas(args.rollouts, model, args.device, {})
    assert len(personas) == 1, "--rollouts names one persona, as the app's search plays"
    games = exported["games"][: args.games_max]
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    waiting: dict[int, list[tuple[int, dict, object, list[int]]]] = {}
    ready: list[tuple[Rows, dict[str, np.ndarray]]] = []
    shard, labelled, games_done = 0, 0, 0
    start = last_shard = time.time()
    print(f"label --games: {len(games)} games, candidates={args.candidates} worlds={args.worlds} worlds_max={max(args.worlds, args.search_worlds_max)} device={args.device}", flush=True)
    for number, game in enumerate(games):
        if time.time() - start >= args.minutes * 60:
            break
        players = len(game["wonders"])
        for state, seats in game_positions(game):
            batch = waiting.setdefault(players, [])
            batch.append((number, game, state, seats))
            if len(batch) == args.num_envs:
                ready.append(label_positions(args, model, personas, batch, rng))
                labelled += len(ready[-1][0])
                waiting[players] = []
        games_done += 1
        if time.time() - last_shard >= args.shard_minutes * 60 and ready:
            write_shard(out / f"labels-{shard:03d}.pt", ready, args)
            print(f"{time.time() - start:6.0f}s  shard {shard}: {shard_summary(ready, args)}; {labelled} labelled, {games_done} games", flush=True)
            shard, ready, last_shard = shard + 1, [], time.time()
    # Positions still waiting are a few hundred at most; label them so every finished game is whole.
    tail = [label_positions(args, model, personas, batch, rng) for batch in waiting.values() if batch]
    labelled += sum(len(rows) for rows, _ in tail)
    ready += tail
    if ready:
        write_shard(out / f"labels-{shard:03d}.pt", ready, args)
        print(f"{time.time() - start:6.0f}s  shard {shard}: {shard_summary(ready, args)} (last)", flush=True)
    print(f"done; {labelled} labelled, {games_done} games", flush=True)


def game_positions(game: dict):
    """Each turn of ``game`` before it is played: the state and the seats
    people played (skipped seats were not people)."""
    bga_games.replay(game)  # raises on a game the engine cannot replay
    for k, turn in enumerate(game["steps"]):
        if turn["type"] != "turn":
            continue
        seats = [p["seat"] for p in turn["plays"] if p["seat"] not in game["skipped"]]
        if seats:
            yield bga_games.replay(game, before=k), seats


def label_positions(args, model, personas, batch: list[tuple[int, dict, object, list[int]]], rng) -> tuple[Rows, dict[str, np.ndarray]]:
    """Search every open decision of ``batch``'s positions, one VecEnv
    table each; returns the rows with their labels and real outcomes."""
    players = len(batch[0][1]["wonders"])
    venv = py7wonders.VecEnv(
        len(batch),
        players=players,
        seed=0,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=action_net.uses_pass_gain(model),
        threads=observe_threads(),
    )
    encode = np.zeros(len(batch) * players, bool)
    for table, (_, _, state, seats) in enumerate(batch):
        venv.load(table, state)
        encode[[table * players + seat for seat in seats]] = True
    rows, seat_index = observe_rows(venv, encode, half=False, hand_slots=acting_hand_slots(model))
    open_rows = np.nonzero(rows.counts.numpy() > 1)[0]
    labels = search_labels(args, model, venv, rows, seat_index, open_rows, rng, personas=personas)
    tables, seats = seat_index[open_rows] // players, seat_index[open_rows] % players
    scores = np.array([batch[t][1]["scores"] for t in tables], np.float32)  # [rows, players]
    mine = scores[np.arange(len(tables)), seats]
    beaten = (mine[:, None] > scores).sum(1) + 0.5 * ((mine[:, None] == scores).sum(1) - 1)
    picked = rows.select(torch.from_numpy(open_rows))
    picked.action_features = picked.action_features.half()
    picked.value_target = torch.from_numpy((beaten / (players - 1)).astype(np.float32))
    picked.aux_target = torch.from_numpy(aux_targets(scores)[np.arange(len(tables)), seats].astype(np.float32))
    labels["game"] = np.array([batch[t][0] for t in tables], np.int64)
    labels["players"] = np.full(len(open_rows), players, np.int8)
    return picked, labels


def shard_summary(ready: list[tuple[Rows, dict[str, np.ndarray]]], args) -> str:
    worlds = np.concatenate([lab["worlds_played"] for _, lab in ready])
    players = np.concatenate([lab["players"] for _, lab in ready])
    counts = ", ".join(f"{p}p {np.sum(players == p)}" for p in args.players)
    return f"{len(worlds)} rows ({counts}), mean worlds {worlds.mean():.1f} ({np.mean(worlds > args.worlds):.0%} past {args.worlds})"


def search_labels(args, model, venv, rows: Rows, seat_index: np.ndarray, open_rows: np.ndarray, rng, personas: list | None = None) -> dict[str, np.ndarray]:
    """Search rows ``open_rows`` in chunks that fit one search round
    (``search_tables_max``: one branch, or several for GPU rollouts): per row its
    candidates (row action index, -1 where missing), each candidate's mean
    rank score, its paired z-score against the top move, and the worlds the
    row played (more than ``--worlds`` only with ``--search-worlds-max``).
    ``personas`` play the other seats of the worlds (``search_worlds``).
    Each round forks at most ``--worlds`` worlds per candidate, so a chunk
    sized for one round fits every round."""
    n, k = len(open_rows), args.candidates
    candidates = np.full((n, k), -1, np.int64)
    mean = np.full((n, k), np.nan, np.float32)
    z = np.zeros((n, k), np.float32)
    worlds_played = np.zeros(n, np.int16)
    chunk = search_tables_max(args) // (args.candidates * args.worlds)
    # Worlds are seeded per row, not per chunk, so GPU rollouts (larger
    # chunks) play the same worlds as VecEnv's.
    worlds_max = max(args.worlds, args.search_worlds_max)
    world_base = int(rng.integers(2**62 - n * worlds_max))
    for first in range(0, n, chunk):
        part = np.arange(first, min(n, first + chunk))
        picked = rows.select(torch.from_numpy(open_rows[part]))
        cand, valid, per_world = search_worlds(
            model, venv, picked, seat_index[open_rows[part]], args, rng, personas=personas, world_base=world_base + first * worlds_max
        )
        candidates[part] = np.where(valid, cand, -1)
        mean[part] = np.where(valid, candidate_means(per_world, valid), np.nan)
        worlds_played[part] = np.sum(~np.isnan(per_world[:, :, 0]), axis=1)
        for c in range(1, k):
            has = np.nonzero(valid[:, c])[0]
            if len(has):
                z[part[has], c] = np.clip(paired_z(per_world[has], np.full(len(has), c)), -Z_LIMIT, Z_LIMIT)
    assert (worlds_played >= args.worlds).all(), "a searched row played fewer worlds than one round"
    return {"candidates": candidates, "mean": mean, "z": z, "worlds_played": worlds_played}


def load_planner(spec: str, device) -> Planner:
    """``--planner``: one ``pikl@`` seat of ``search_arena``'s fields."""
    field = load_field(spec, device)
    assert len(field.styles) == 1, "--planner names one planner, not a mix"
    planner = field.styles[0]
    assert isinstance(planner, Planner), "--planner is a pikl@ seat"
    return planner


def planner_labels(plan: Planned) -> dict[str, np.ndarray]:
    """``search_labels``' fields for a planner's open rows, plus each
    candidate's prior (logit / T, 0 where missing), from which ``fit``
    rebuilds the planner's distribution."""
    valid = plan.valid
    k = valid.shape[1]
    z = np.zeros(valid.shape, np.float32)
    for c in range(1, k):
        has = np.nonzero(valid[:, c])[0]
        if len(has):
            z[has, c] = np.clip(paired_z(plan.per_world[has], np.full(len(has), c)), -Z_LIMIT, Z_LIMIT)
    return {
        "candidates": np.where(valid, plan.candidates, -1),
        "mean": np.where(valid, candidate_means(plan.per_world, valid), np.nan).astype(np.float32),
        "z": z,
        "worlds_played": np.full(len(valid), plan.per_world.shape[1], np.int16),
        "prior": np.where(valid, plan.prior, 0.0).astype(np.float32),
    }


def write_shard(path: Path, steps: list[tuple[Rows, dict[str, np.ndarray]]], args, planner: Planner | None = None) -> None:
    rows = concat([r for r, _ in steps])
    labels = {key: np.concatenate([lab[key] for _, lab in steps]) for key in steps[0][1]}
    assert not torch.isnan(rows.value_target).any(), "a shard row has no outcome"
    shard = {
        "obs": rows.obs,
        "action_features": rows.action_features,
        "action_ids": rows.action_ids.int(),
        "counts": rows.counts.int(),
        "hands": rows.hands,
        "outcome": rows.value_target,
        "aux_target": rows.aux_target,
        **{key: torch.from_numpy(value) for key, value in labels.items()},
        "worlds": torch.tensor(args.worlds),
        "worlds_max": torch.tensor(max(args.worlds, args.search_worlds_max)),
        "rollout_depth": torch.tensor(args.rollout_depth),
        "seed": torch.tensor(args.seed),
    }
    if planner is not None:
        shard["pikl_lambda"] = torch.tensor(planner.kl)
    # Write then rename, like checkpoints: hub_sync may upload at any moment.
    temporary = path.with_suffix(".tmp")
    torch.save(shard, temporary)
    temporary.replace(path)


# ---- fit --------------------------------------------------------------------


def fit(args) -> None:
    model = action_net.load(args.init)
    if args.memory:
        action_net.add_hand_inputs(model, memory=True, oracle=False)
    model = model.to(args.device)
    rows, labels = load_shards(args.data)
    assert rows.hands.shape[1] >= action_net.hand_slots(model), "the shards lack the hands the network reads: label them again"
    targets(args, model, rows, labels)
    imitating = "prior" in labels  # planner shards: learn the planner, not a search's correction
    # Game ids restart in every label run: hold out by (run seed, game).
    heldout = torch.from_numpy((labels["game"] * 7919 + labels["seed"] * 104_729) % args.heldout_every == 0)
    train_rows = rows.select(torch.nonzero(~heldout).squeeze(1))
    test_rows = rows.select(torch.nonzero(heldout).squeeze(1))
    test_labels = {key: labels[key][heldout.numpy()] for key in ("best", "candidates", "mean")}
    print(f"fit: {len(train_rows)} train rows, {len(test_rows)} held out, from {len(args.data)} shards; device={args.device}", flush=True)
    # The gain if the network played the target's top move everywhere; the
    # max over noisy means biases it upward, so it is a loose ceiling.
    hit = test_labels["candidates"] == test_labels["best"][:, None]
    ceiling = (np.where(hit, test_labels["mean"], 0.0).sum(1) - test_labels["mean"][:, 0]).mean()
    print(f"fit: held-out gain ceiling {ceiling:.4f}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report(0, evaluate(args, model, test_rows, test_labels), None)
    best = -math.inf
    start = time.time()
    epochs, args.epochs = args.epochs, 1  # train_imitation makes args.epochs passes per call
    for epoch in range(1, epochs + 1):
        losses = train_imitation(args, model, optimizer, train_rows, rng, soft=True)
        stats = {**losses, **evaluate(args, model, test_rows, test_labels)}
        strength = arena_strength(model)
        meta = {"mode": "fit", "epoch": epoch, "quick_strength": strength, "heldout_gain": stats["heldout_gain"], "args": vars(args)}
        action_net.save(model, out / "latest.pt", **meta)
        note = ""
        # The held-out search gain is far less noisy than a quick arena; a
        # planner's imitation is judged by how well it predicts the planner.
        score = -stats["heldout_policy_loss"] if imitating else stats["heldout_gain"]
        if score > best:
            best = score
            action_net.save(model, out / "best.pt", **meta)
            note = "  (new best)"
        report(epoch, stats, f"quick {strength:.1f}{note}")
        if time.time() - start >= args.minutes * 60:
            break
    measure = "held-out policy loss" if imitating else "held-out gain"
    print(f"done; best {measure} {abs(best):.4f}; checkpoints in {out}", flush=True)


def report(epoch: int, stats: dict[str, float], note: str | None) -> None:
    line = "  ".join(f"{key}={value:.4f}" for key, value in stats.items())
    print(f"[{epoch:>3}] {line}" + (f"  {note}" if note else ""), flush=True)


def load_shards(paths: list[str]) -> tuple[Rows, dict[str, np.ndarray]]:
    parts, labels = [], []
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        counts = shard["counts"].long()
        n = len(counts)
        parts.append(
            Rows(
                obs=shard["obs"],
                action_features=shard["action_features"],
                action_ids=shard["action_ids"].long(),
                offsets=torch.cumsum(counts, 0) - counts,
                counts=counts,
                target=torch.zeros(n, dtype=torch.int64),
                value_target=shard["outcome"],
                logp=torch.zeros(n),
                value=torch.zeros(n),
                aux_target=shard["aux_target"],
                policy_target=torch.zeros(len(shard["action_ids"])),
                potential=torch.zeros(n),
                reward=torch.zeros(n),
                hands=shard["hands"],
            )
        )
        entry = {
            "candidates": shard["candidates"].numpy(),
            "mean": shard["mean"].numpy(),
            "z": shard["z"].numpy(),
            "outcome": shard["outcome"].numpy(),
            "game": shard["game"].numpy(),
            "seed": np.full(n, int(shard["seed"]), np.int64),
        }
        if "pikl_lambda" in shard:
            entry["prior"] = shard["prior"].numpy()
            entry["pikl_lambda"] = np.full(n, float(shard["pikl_lambda"]), np.float32)
        labels.append(entry)
    assert len({frozenset(lab) for lab in labels}) == 1, "mixing planner and search shards: their targets differ"
    return concat(parts), {key: np.concatenate([lab[key] for lab in labels]) for key in labels[0]}


def targets(args, model, rows: Rows, labels: dict[str, np.ndarray]) -> None:
    """Fill ``rows.policy_target`` (the prior with the candidates' mass
    reweighted by the search, or for planner shards the planner's own
    distribution), ``rows.value_target`` and ``labels["best"]`` (the
    target's argmax within each row)."""
    offsets = rows.offsets.numpy()
    candidates, z = labels["candidates"], labels["z"]
    valid = candidates >= 0
    flat = offsets[:, None] + np.where(valid, candidates, 0)
    if "prior" in labels:
        weight = planner_policy(labels["prior"], labels["mean"], labels["pikl_lambda"], valid)
        target = np.zeros(len(rows.action_ids), np.float64)
    else:
        prior = prior_policy(model, rows)
        mass = np.where(valid, prior[flat], 0.0)
        weight = mass * np.exp(args.z_scale * np.where(valid, z, 0.0))
        weight *= (mass.sum(1) / np.maximum(weight.sum(1), 1e-12))[:, None]
        target = prior.copy()
    target[flat[valid]] = weight[valid]
    rows.policy_target = torch.from_numpy(target.astype(np.float32))
    labels["best"] = np.take_along_axis(candidates, np.argmax(np.where(valid, weight, -1.0), axis=1)[:, None], 1)[:, 0]
    if args.value_target == "search":
        rows.value_target = torch.from_numpy(labels["mean"][:, 0].astype(np.float32))
    changed = labels["best"] != candidates[:, 0]
    print(f"targets: search changes the top move on {changed.mean():.1%} of rows; mean |z| {np.abs(z[:, 1:]).mean():.2f}", flush=True)


def planner_policy(prior: np.ndarray, mean: np.ndarray, kl: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The planner's move distribution over its candidates [N, K]:
    softmax(prior + mean / lambda), 0 where a candidate is missing. A row
    with one candidate is never labelled (it has no choice)."""
    score = np.where(valid, prior + np.nan_to_num(mean) / kl[:, None], -np.inf)
    score -= score.max(1, keepdims=True)
    weight = np.exp(score)
    return weight / weight.sum(1, keepdims=True)


def prior_policy(model, rows: Rows) -> np.ndarray:
    """The network's move distribution, flattened like the rows' actions."""
    prior = np.zeros(len(rows.action_ids), np.float64)
    for first in range(0, len(rows), PRIOR_CHUNK_ROWS):
        index = torch.arange(first, min(len(rows), first + PRIOR_CHUNK_ROWS))
        _, probs = teacher_policy(model, rows.select(index))
        start = int(rows.offsets[first])
        prior[start : start + len(probs)] = probs.numpy()
    return prior


def evaluate(args, model, rows: Rows, labels: dict[str, np.ndarray]) -> dict[str, float]:
    """Held-out soft cross-entropy, agreement with the target's best move,
    value error against the value target, and the search gain: how much
    better the search scores the network's move than the prior's top move.
    A move outside the searched candidates counts as the worst candidate."""
    device = device_of(model)
    model.eval()
    choice = np.zeros(len(rows), np.int64)
    loss_sum = value_sum = 0.0
    with torch.no_grad():
        for index in width_groups(rows.counts, args.minibatch_slots, None):
            logits, value, _ = model.heads(*rows.batch(index, device))
            target = rows.policy_targets(index, device)
            loss_sum += float(-(target * F.log_softmax(logits, dim=1)).sum())
            choice[index.numpy()] = logits.argmax(1).cpu().numpy()
            value_sum += float(((value.cpu() - rows.value_target[index]) ** 2).sum())
    candidates, mean = labels["candidates"], labels["mean"]
    valid = candidates >= 0
    hit = valid & (candidates == choice[:, None])
    worst = np.where(valid, mean, np.inf).min(1)
    chosen = np.where(hit.any(1), np.where(hit, mean, 0.0).sum(1), worst)
    n = max(1, len(rows))
    return {
        "heldout_policy_loss": loss_sum / n,
        "heldout_value_mse": value_sum / n,
        "heldout_agree": float((choice == labels["best"]).mean()),
        "heldout_off_candidates": float(1.0 - hit.any(1).mean()),
        "heldout_gain": float((chosen - mean[:, 0]).mean()),
    }
