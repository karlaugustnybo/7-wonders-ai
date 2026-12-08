"""Are the policy's close calls real ties, or decisions it gets wrong?

    cd python && uv run python -m py7wonders_ml.tie_probe \\
        --model ../checkpoints_hub/big-ppo-shaping-2/best.pt --players 3,7 --decisions 1000

The network plays itself greedily in every seat. One seat per table, rotating
with the table, is probed. Two kinds of its decisions are sampled: close calls
(top-two logit gap below ``--gap``) and, as a reference, any decision with at
least two moves. Each sampled decision plays its top two moves to the end in
the same ``--worlds`` determinized worlds (common random numbers; the network
greedy in every seat after the forced move), so each world gives a paired
difference in rank score with the deal's luck cancelled.

If close calls are real ties, about 4.6% of them land beyond two standard
errors by chance and the estimated true gap is near zero. If many more do,
the policy leaves rank points on the table exactly where it hesitates.
``--search-oracle`` keeps the real hidden hands in every world: a decision
that is a tie normally but not with the oracle is decided by information the
player lacks.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402
from .trainer import (  # noqa: E402
    BRANCH_TABLES_MAX,
    INFERENCE_SLOTS,
    acting_hand_slots,
    add_rollout_args,
    device_of,
    observe_rows,
    observe_threads,
    policy_act,
    rollout_values,
    step,
    width_groups,
)

DEAL_BASE = 960_000_000  # held out from training, apart from search_arena's deals
STEPS_PER_GAME = 18  # spreads each step's sample over a game's ages
PROBE_STEPS_MAX = 2_000  # tables re-deal, so play is bounded only by this
Z_DECIDED = 2.0  # |mean| / se beyond this counts as a decided call
KINDS = ("close", "any")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = action_net.load(args.model).to(args.device)
    for players in args.players:
        start = time.perf_counter()
        result = probe_games(args, model, players, rng)
        for kind in KINDS:
            print(summary(players, kind, result), flush=True)
        print(f"{players}p  close share of decisions={100 * result['close_share']:.1f}%  ({time.perf_counter() - start:.0f} s)", flush=True)
        if args.out:
            np.savez(f"{args.out}-{players}p.npz", **{k: v for k, v in result.items() if k != "close_share"})


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.tie_probe")
    ap.add_argument("--model", required=True, help="the network that plays every seat")
    ap.add_argument("--players", default="3,7", help="comma-separated player counts")
    ap.add_argument("--tables", type=int, default=256, help="tables playing at once")
    ap.add_argument("--decisions", type=int, default=1000, help="decisions probed per kind and player count")
    ap.add_argument("--worlds", type=int, default=256, help="paired worlds per decision")
    ap.add_argument("--gap", type=float, default=1.0, help="a close call: top-two logit gap below this")
    add_rollout_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="save per-decision results to OUT-<players>p.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.players = [int(p) for p in args.players.split(",")]
    assert 2 <= args.worlds <= BRANCH_TABLES_MAX // 2, "a decision forks 2 x worlds copies"
    assert 1 <= args.tables <= 1024, "VecEnv holds at most 1024 tables"
    assert args.decisions >= 1
    return args


def probe_games(args, model, players: int, rng) -> dict[str, np.ndarray]:
    """Self-play until ``--decisions`` of each kind are probed. Returns per
    decision its kind, step, logit gap, and the mean and standard error of
    (top move - second move) in rank score."""
    venv = py7wonders.VecEnv(
        num_envs=args.tables,
        players=players,
        seed=DEAL_BASE,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=action_net.uses_pass_gain(model),
        threads=observe_threads(),
    )
    per_step = math.ceil(args.decisions / STEPS_PER_GAME)
    parts: dict[str, list] = {k: [] for k in ("kind", "step", "gap", "mean", "se")}
    taken = dict.fromkeys(KINDS, 0)
    close_count = open_count = 0
    for t in range(PROBE_STEPS_MAX):
        if min(taken.values()) >= args.decisions:
            break
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=acting_hand_slots(model))
        choices = np.full(venv.num_envs * players, -1, np.int32)
        choices[seat_index] = policy_act(model, rows, sample=False)[0].numpy()
        probed = seat_index % players == (seat_index // players) % players
        eligible = np.nonzero(probed & (rows.counts.numpy() > 1))[0]
        if len(eligible) == 0:
            step(venv, choices)
            continue
        candidates, gaps = top_two(model, rows.select(torch.from_numpy(eligible)))
        close = gaps < args.gap
        close_count += int(close.sum())
        open_count += len(eligible)
        for kind, pool in (("close", np.nonzero(close)[0]), ("any", np.arange(len(eligible)))):
            count = min(per_step, args.decisions - taken[kind], len(pool))
            if count == 0:
                continue
            pick = rng.choice(pool, count, replace=False)
            mean, se = paired_values(args, model, venv, rows.counts.numpy()[eligible[pick]], seat_index[eligible[pick]], candidates[pick], rng)
            for key, value in (("kind", np.full(count, kind)), ("step", np.full(count, t)), ("gap", gaps[pick]), ("mean", mean), ("se", se)):
                parts[key].append(value)
            taken[kind] += count
        step(venv, choices)
    result = {key: np.concatenate(value) for key, value in parts.items()}
    result["close_share"] = close_count / max(1, open_count)
    return result


def top_two(model, rows) -> tuple[np.ndarray, np.ndarray]:
    """The policy's two highest-scored moves per row and their logit gap."""
    candidates = np.zeros((len(rows), 2), np.int64)
    gaps = np.zeros(len(rows))
    with torch.no_grad():
        for index in width_groups(rows.counts, INFERENCE_SLOTS, None):
            logits = model(*rows.batch(index, device_of(model)))[0]
            top = logits.topk(2, dim=1)
            candidates[index.numpy()] = top.indices.cpu().numpy()
            gaps[index.numpy()] = (top.values[:, 0] - top.values[:, 1]).cpu().numpy()
    return candidates, gaps


def paired_values(args, model, venv, counts, seat_index, candidates, rng) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over ``--worlds`` of rank(top) - rank(second),
    both moves played in the same worlds."""
    players = venv.players
    worlds = args.worlds
    chunk = BRANCH_TABLES_MAX // (2 * worlds)
    mean = np.zeros(len(counts))
    se = np.zeros(len(counts))
    for start in range(0, len(counts), chunk):
        part = np.arange(start, min(start + chunk, len(counts)))
        # Copy (row, world, move); the two moves of a (row, world) share its seed.
        r = np.repeat(part, 2 * worlds)
        w = np.tile(np.repeat(np.arange(worlds), 2), len(part))
        c = np.tile([0, 1], len(part) * worlds)
        seats = seat_index[r] % players
        world_base = int(rng.integers(2**62))
        branch = venv.branch((seat_index[r] // players).tolist(), seats.tolist(), (world_base + r * worlds + w).tolist(), oracle=args.search_oracle)
        values = rollout_values(model, branch, seats, candidates[r, c], counts[r], args).reshape(len(part), worlds, 2)
        difference = values[:, :, 0] - values[:, :, 1]
        mean[part] = difference.mean(1)
        se[part] = difference.std(1, ddof=1) / np.sqrt(worlds)
    return mean, se


def summary(players: int, kind: str, result: dict[str, np.ndarray]) -> str:
    """One line in rank points (x100). ``true gap`` removes the sampling noise:
    E[mean^2] - E[se^2] estimates E[true difference^2]."""
    mine = result["kind"] == kind
    mean, se = 100 * result["mean"][mine], 100 * result["se"][mine]
    z = mean / np.maximum(se, 1e-9)
    true_gap = math.sqrt(max(0.0, float((mean**2).mean() - (se**2).mean())))
    return (
        f"{players}p  {kind:<5}  n={mine.sum()}  |diff|={np.abs(mean).mean():.2f}  se={se.mean():.2f}"
        f"  true gap rms={true_gap:.2f}  decided={100 * (np.abs(z) > Z_DECIDED).mean():.1f}% (chance 4.6%)"
        f"  top better={100 * (z > Z_DECIDED).mean():.1f}%  second better={100 * (z < -Z_DECIDED).mean():.1f}%"
    )


if __name__ == "__main__":
    main()
