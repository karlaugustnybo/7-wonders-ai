"""Offline expert iteration: pay for a wide search once, then reuse its labels.

Online ExIt (trainer ``exit``) labelled each decision with a 4 x 16 search and
used each label once; at 16 worlds most labels were noise. Here a ``label``
run plays greedy self-play and searches a share of the decisions with many
worlds (y10: 256 worlds resolve calls 16 cannot), and writes the positions
with each candidate's mean rank score and paired z-score to shards. A ``fit``
run then trains on those shards for several epochs, keeping a held-out split
of whole games.

    trainer label --init MODEL --players 3 --worlds 256 --minutes 90 --out DIR
    trainer label --init MODEL --worlds 16 --search-worlds-max 128 --rollout-depth 6 \
        --wonder-sides random --minutes 90 --out DIR

With ``--search-worlds-max`` a row adds ``--worlds`` worlds at a time while
its best alternative and the top move are within |z| < 2, so clear positions
stop at 16 worlds and the budget goes to the close calls the network gets
wrong (at 7p, 16-128 adaptive matched 256 fixed at a third of the time).
Stopping once |z| clears 2 inflates z a little at that bar; each row stores
the worlds it played. ``--rollout-depth 6`` scores rollouts with the value
head after six steps, as strong as full games and 1.6x faster (z6).
    trainer fit --init MODEL --data DIR/labels-000.pt ... --out DIR

The fit target keeps the network's own distribution and moves only the mass
on the searched candidates: candidate ``k`` gets ``prior_k * exp(z_scale *
z_k)``, renormalised to the candidates' prior mass, where ``z_k`` is its
paired z-score against the policy's top move. Undecided calls (z near 0) leave
the policy as it was; with ``z_scale`` 1.7, ``exp(1.7 z)`` is about the odds
that ``k`` beats the top move. The value head learns the top move's mean
over the search's worlds, far less noisy than one game's result.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402
from .trainer import (  # noqa: E402
    ARENA_DEAL_BASE,
    BRANCH_TABLES_MAX,
    Pending,
    Rows,
    add_rollout_args,
    arena_strength,
    candidate_means,
    concat,
    device_of,
    observe_rows,
    observe_threads,
    paired_z,
    policy_act,
    search_worlds,
    settle,
    step,
    teacher_policy,
    train_imitation,
    width_groups,
)

Z_LIMIT = 8.0  # |z| beyond this is certain; a constant difference reports 1e9
PRIOR_CHUNK_ROWS = 4096  # rows per forward pass when computing the prior
LABEL_SEED_BASE = 700_000_000  # label deals: away from the trainer's and the arenas'


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.mode == "label":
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
    ap.add_argument("--players", type=int, default=3)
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
    args = ap.parse_args(argv)
    # train_imitation's knobs this mode does not expose.
    args.aux_coef = 0.0
    args.belief_coef = 0.0
    if args.mode == "label":
        assert args.worlds >= 2, "paired z-scores need two worlds"
        assert args.candidates * args.worlds <= BRANCH_TABLES_MAX, "one row forks too many worlds"
        assert args.mcts == 0, "label searches with rollouts"
        assert not args.search_oracle, "oracle labels are unlearnable (x6d)"
    else:
        assert args.data, "fit needs --data"
    return args


# ---- label ------------------------------------------------------------------


def label(args) -> None:
    model = action_net.load(args.init).to(args.device).eval()
    hand_slots = action_net.hand_slots(model)
    venv = py7wonders.VecEnv(
        num_envs=args.num_envs,
        players=args.players,
        seed=LABEL_SEED_BASE + args.seed * 10_000_000,
        wonder_sides=args.wonder_sides,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=action_net.uses_pass_gain(model),
        threads=observe_threads(),
    )
    assert LABEL_SEED_BASE + (args.seed + 1) * 10_000_000 <= ARENA_DEAL_BASE, "label deals would reach the arena's"
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables, players = venv.num_envs, venv.players
    pending = Pending(tables)
    waiting: list[tuple[Rows, dict[str, np.ndarray]]] = []
    ready: list[tuple[Rows, dict[str, np.ndarray]]] = []
    # Game id per table, so fit can hold out whole games.
    game = np.arange(tables, dtype=np.int64)
    games_next = tables
    shard = 0
    start = last_shard = time.time()
    labelled = 0
    print(
        f"label: players={players} tables={tables} candidates={args.candidates} worlds={args.worlds}"
        f" worlds_max={max(args.worlds, args.search_worlds_max)} depth={args.rollout_depth} sides={args.wonder_sides} device={args.device}",
        flush=True,
    )
    while time.time() - start < args.minutes * 60:
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
        choices = np.full(tables * players, -1, np.int32)
        choices[seat_index] = policy_act(model, rows, sample=False)[0].numpy()
        open_rows = np.nonzero(rows.counts.numpy() > 1)[0]
        open_rows = open_rows[rng.random(len(open_rows)) < args.label_share]
        if len(open_rows):
            labels = search_labels(args, model, venv, rows, seat_index, open_rows, rng)
            labels["game"] = game[seat_index[open_rows] // players]
            picked = rows.select(torch.from_numpy(open_rows))
            picked.action_features = picked.action_features.half()
            pending.add(picked, seat_index[open_rows], players)
            waiting.append((picked, labels))
            labelled += len(open_rows)
        done, rank_score, scores = step(venv, choices)
        settle(pending, done, rank_score, scores)
        finished = np.nonzero(done)[0]
        game[finished] = games_next + np.arange(len(finished))
        games_next += len(finished)
        ready += [w for w in waiting if not torch.isnan(w[0].value_target).any()]
        waiting = [w for w in waiting if torch.isnan(w[0].value_target).any()]
        if time.time() - last_shard >= args.shard_minutes * 60 and ready:
            write_shard(out / f"labels-{shard:03d}.pt", ready, args)
            worlds = np.concatenate([lab["worlds_played"] for _, lab in ready])
            print(
                f"{time.time() - start:6.0f}s  shard {shard}: {len(worlds)} rows, mean worlds {worlds.mean():.1f}"
                f" ({np.mean(worlds > args.worlds):.0%} past {args.worlds}); {labelled} labelled, {games_next - tables} games",
                flush=True,
            )
            shard, ready, last_shard = shard + 1, [], time.time()
    if ready:
        write_shard(out / f"labels-{shard:03d}.pt", ready, args)
        print(f"{time.time() - start:6.0f}s  shard {shard}: {sum(len(r) for r, _ in ready)} rows (last)", flush=True)
    print(f"done; {labelled} labelled, {games_next - tables} games; {len(waiting)} unfinished steps dropped", flush=True)


def search_labels(args, model, venv, rows: Rows, seat_index: np.ndarray, open_rows: np.ndarray, rng) -> dict[str, np.ndarray]:
    """Search rows ``open_rows`` in chunks that fit one branch: per row its
    candidates (row action index, -1 where missing), each candidate's mean
    rank score, its paired z-score against the top move, and the worlds the
    row played (more than ``--worlds`` only with ``--search-worlds-max``).
    Each round forks at most ``--worlds`` worlds per candidate, so a chunk
    sized for one round fits every round."""
    n, k = len(open_rows), args.candidates
    candidates = np.full((n, k), -1, np.int64)
    mean = np.full((n, k), np.nan, np.float32)
    z = np.zeros((n, k), np.float32)
    worlds_played = np.zeros(n, np.int16)
    chunk = BRANCH_TABLES_MAX // (args.candidates * args.worlds)
    for first in range(0, n, chunk):
        part = np.arange(first, min(n, first + chunk))
        picked = rows.select(torch.from_numpy(open_rows[part]))
        cand, valid, per_world = search_worlds(model, venv, picked, seat_index[open_rows[part]], args, rng)
        candidates[part] = np.where(valid, cand, -1)
        mean[part] = np.where(valid, candidate_means(per_world, valid), np.nan)
        worlds_played[part] = np.sum(~np.isnan(per_world[:, :, 0]), axis=1)
        for c in range(1, k):
            has = np.nonzero(valid[:, c])[0]
            if len(has):
                z[part[has], c] = np.clip(paired_z(per_world[has], np.full(len(has), c)), -Z_LIMIT, Z_LIMIT)
    assert (worlds_played >= args.worlds).all(), "a searched row played fewer worlds than one round"
    return {"candidates": candidates, "mean": mean, "z": z, "worlds_played": worlds_played}


def write_shard(path: Path, steps: list[tuple[Rows, dict[str, np.ndarray]]], args) -> None:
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
        "players": torch.tensor(args.players),
        "seed": torch.tensor(args.seed),
    }
    # Write then rename, like checkpoints: hub_sync may upload at any moment.
    temporary = path.with_suffix(".tmp")
    torch.save(shard, temporary)
    temporary.replace(path)


# ---- fit --------------------------------------------------------------------


def fit(args) -> None:
    model = action_net.load(args.init).to(args.device)
    rows, labels = load_shards(args.data)
    targets(args, model, rows, labels)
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
        # The held-out search gain is far less noisy than a quick arena.
        if stats["heldout_gain"] > best:
            best = stats["heldout_gain"]
            action_net.save(model, out / "best.pt", **meta)
            note = "  (new best)"
        report(epoch, stats, f"quick {strength:.1f}{note}")
        if time.time() - start >= args.minutes * 60:
            break
    print(f"done; best held-out gain {best:.4f}; checkpoints in {out}", flush=True)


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
        labels.append(
            {
                "candidates": shard["candidates"].numpy(),
                "mean": shard["mean"].numpy(),
                "z": shard["z"].numpy(),
                "outcome": shard["outcome"].numpy(),
                "game": shard["game"].numpy(),
                "seed": np.full(n, int(shard["seed"]), np.int64),
            }
        )
    return concat(parts), {key: np.concatenate([lab[key] for lab in labels]) for key in labels[0]}


def targets(args, model, rows: Rows, labels: dict[str, np.ndarray]) -> None:
    """Fill ``rows.policy_target`` (the prior with the candidates' mass
    reweighted by the search), ``rows.value_target`` and ``labels["best"]``
    (the target's argmax within each row)."""
    prior = prior_policy(model, rows)
    offsets = rows.offsets.numpy()
    candidates, z = labels["candidates"], labels["z"]
    valid = candidates >= 0
    flat = offsets[:, None] + np.where(valid, candidates, 0)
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
