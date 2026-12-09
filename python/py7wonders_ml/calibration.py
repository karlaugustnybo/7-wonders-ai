"""How well does a network predict its opponents' moves? A search plays
the other seats with a network, so its results are only as good as that
prediction; a network that is 99% sure and right a third of the time
misleads it.

    cd python && uv run python -m py7wonders_ml.calibration \\
        --model ../checkpoints_hub/y5-heavy-forks/best.pt \\
        --opponent ../bench/champion.pt@1 --players 3 --tables 200

Tables are seated as in ``search_arena`` (same ``--opponent`` forms, same
deals): the predictor plays one seat greedily, the field the rest. At every
opponent decision with a choice, the predictor scores the moves from that
seat's own observation, as a rollout does, and is judged on the move the
opponent played: top-1 agreement against its top-1 probability (a
calibrated network has them equal), log-loss and Brier score. It also
fits the softmax temperature that minimises the log-loss: the
``--rollout-opponent-temperature`` that predicts this field best.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402
from .search_arena import DEAL_BASE, ROUND_TABLES_MAX, Field, load_field, opponent_act  # noqa: E402
from .trainer import acting_hand_slots, observe_rows, observe_threads, policy_act, root_heads, step  # noqa: E402

TEMPERATURES = np.geomspace(0.25, 32, 29)  # steps of 2^(1/4)
STEPS_MAX = 64  # a game is at most 18 turns plus extra turns


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model = action_net.load(args.model).to(args.device)
    field = load_field(args.opponent, args.device)
    for players in args.players:
        rounds = [
            predictions(args, model, field, players, start, min(ROUND_TABLES_MAX, args.tables - start))
            for start in range(0, args.tables, ROUND_TABLES_MAX)
        ]
        report(players, [move for moves in rounds for move in moves])


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.calibration")
    ap.add_argument("--model", required=True, help="the predicting network")
    ap.add_argument("--opponent", required=True, help="the field, as search_arena's --opponent")
    ap.add_argument("--wonder-sides", choices=("day", "night", "random"), default="day")
    ap.add_argument("--players", default="3,7", help="comma-separated player counts")
    ap.add_argument("--tables", type=int, default=200, help="games per player count")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.players = [int(p) for p in args.players.split(",")]
    return args


def predictions(args, model, field: Field, players: int, start: int, count: int) -> list[np.ndarray]:
    """Per opponent decision with a choice: the predictor's logits over its
    moves, with the played move moved to index 0."""
    networks = [model, *field.networks()]
    venv = py7wonders.VecEnv(
        num_envs=count,
        players=players,
        seed=DEAL_BASE + start,
        wonder_sides=args.wonder_sides,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=any(action_net.uses_pass_gain(network) for network in networks),
        threads=observe_threads(),
    )
    tables = venv.num_envs
    hand_slots = max(acting_hand_slots(network) for network in networks)
    after = (np.arange(players)[None, :] - ((start + np.arange(tables)) % players)[:, None]) % players
    roles = np.where(after == 0, -1, field.seats[(after - 1) % len(field.seats)]).ravel()
    bot_rng = np.random.default_rng(DEAL_BASE + start)
    finished = np.zeros(tables, bool)
    moves: list[np.ndarray] = []
    for _ in range(STEPS_MAX):
        if finished.all():
            break
        rows, seat_index = observe_rows(venv, None, half=False, hand_slots=hand_slots)
        choices = np.full(tables * players, -1, np.int32)
        mine = np.nonzero(roles[seat_index] < 0)[0]
        if len(mine) > 0:
            choices[seat_index[mine]] = policy_act(model, rows.select(torch.from_numpy(mine)), sample=False)[0].numpy()
        for style_index, style in enumerate(field.styles):
            theirs = np.nonzero(roles[seat_index] == style_index)[0]
            if len(theirs) > 0:
                choices[seat_index[theirs]] = opponent_act(style, venv, rows, seat_index, theirs, bot_rng)
        # Rows of unfinished tables only: tables re-dealt after finishing are ignored.
        judged = np.nonzero((roles[seat_index] >= 0) & ~finished[seat_index // players] & (rows.counts.numpy() > 1))[0]
        if len(judged) > 0:
            picked = rows.select(torch.from_numpy(judged))
            logits = root_heads(model, picked)[0]
            counts, offsets = picked.counts.numpy(), picked.offsets.numpy()
            for row, played in enumerate(choices[seat_index[judged]]):
                assert 0 <= played < counts[row], "an opponent played outside its moves"
                scores = logits[offsets[row] : offsets[row] + counts[row]]
                moves.append(np.concatenate([scores[played : played + 1], np.delete(scores, played)]))
        done, _, _ = step(venv, choices)
        finished |= done
    assert finished.all(), "a table did not finish"
    return moves


def report(players: int, moves: list[np.ndarray]) -> None:
    """Print agreement, confidence, log-loss and Brier score at temperature
    1, then at the temperature that minimises the log-loss."""
    width = max(len(m) for m in moves)
    logits = np.full((len(moves), width), -np.inf)
    for i, m in enumerate(moves):
        logits[i, : len(m)] = m
    hit = logits.argmax(1) == 0
    loss = np.array([metrics(logits, t)[1] for t in TEMPERATURES])
    best = TEMPERATURES[loss.argmin()]
    print(f"{players}p  decisions={len(moves)}  top-1 agreement={100 * hit.mean():.1f}%  (uniform {100 * np.mean([1 / len(m) for m in moves]):.1f}%)")
    for label, t in (("T=1", 1.0), (f"T={best:.2f} (best)", best)):
        confidence, nll, brier = metrics(logits, t)
        print(f"    {label:<16} top-1 probability {100 * confidence:.1f}%  log-loss {nll:.3f}  Brier {brier:.3f}")


def metrics(logits: np.ndarray, temperature: float) -> tuple[float, float, float]:
    """Mean top-1 probability, log-loss and Brier score of the played move
    (column 0) under softmax(logits / temperature)."""
    scaled = logits / temperature
    scaled = scaled - scaled.max(1, keepdims=True)
    p = np.exp(scaled)
    p /= p.sum(1, keepdims=True)
    played = np.zeros_like(p)
    played[:, 0] = 1
    return float(p.max(1).mean()), float(-np.log(np.maximum(p[:, 0], 1e-12)).mean()), float(((p - played) ** 2).sum(1).mean())


if __name__ == "__main__":
    main()
