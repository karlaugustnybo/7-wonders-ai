"""How well a persona predicts the moves people made in tracked games.

    cd python && uv run python -m py7wonders_ml.human_moves \\
        --model ../checkpoints_hub/y5-heavy-forks/best.pt \\
        [--persona A.json ...] [--fit OUT.json]

Every saved tracker game (``data/tracker-games``) is replayed step by step.
At each step, every seat but the viewer's played a move from a hand; the
viewer knew that hand if it held it earlier in the same age (the engine's
own rule, ``hand_known_v3``). Only those decisions count: the tracker
guesses an unknown hand without knowing the coming play, so the guess
need not even hold the card played. A known hand can still be off when a
card went face down unseen earlier in the age (the guess of which card it
was cannot see later plays); a decision whose played card is not legal in
the rebuilt position is skipped and counted.

The report gives, per predictor, top-1 agreement and the mean log-loss of
the move people played: uniform over the legal moves, ``--model`` at T=1,
``--model`` with a fitted temperature, and with fitted move biases too
(``personas.DESCRIPTORS``: the mistake model). Fitted numbers are
leave-one-out, so a predictor that only memorises the few decisions there
are scores no better. ``--persona`` files are scored as they are and with
their temperature refitted (a greedy persona has an infinite log-loss).
``--fit`` saves the biases-and-temperature persona fitted on every
decision, to seat with ``search_arena --opponent persona:OUT.json``.

Depends on the table tracker (``tracker_api``), and reads friends' games:
print seats, never names.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net, personas, tracker_api  # noqa: E402
from .trainer import Rows, acting_hand_slots, concat, observe_rows, observe_threads, root_heads  # noqa: E402

GAMES = Path(__file__).resolve().parents[2] / "data" / "tracker-games"
BIAS_PRIORS = (0.25, 0.5, 1.0, 2.0, 4.0)  # prior sd of each bias, in logits; the best by leave-one-out is kept
FIT_ITERATIONS_MAX = 200


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model = action_net.load(args.model)
    decisions, skipped = collect(args, model)
    if skipped:
        print(f"skipped {skipped} decisions whose played card the rebuilt hand lacks")
    if not decisions:
        raise SystemExit("no human decisions to score")
    rows = concat([d["rows"] for d in decisions])
    played = [d["played"] for d in decisions]
    print(f"{len(decisions)} decisions from known hands in {len({d['game'] for d in decisions})} games")
    segments = Segments(rows, played)
    chance = np.mean([len(moves) / count for moves, count in zip(played, segments.counts)])
    uniform = -np.mean([np.log(len(moves) / count) for moves, count in zip(played, segments.counts)])
    print(f"  {'uniform':<44} top-1 {chance:6.1%}  log-loss {uniform:.3f}")
    logits = root_heads(model, rows)[0]
    report(segments, f"{Path(args.model).name} T=1", logits, 1.0)
    temperature = fit(segments, logits, None, 0.0)[0]
    report(segments, f"{Path(args.model).name} T={temperature:.2f} (fitted)", logits, temperature, leave_one_out(segments, logits, None, 0.0))
    features = personas.descriptors(rows.action_features.float().numpy())
    scores = {sd: leave_one_out(segments, logits, features, 1 / sd**2) for sd in BIAS_PRIORS}
    sd = min(scores, key=lambda s: scores[s][0])
    temperature, bias = fit(segments, logits, features, 1 / sd**2)
    report(segments, f"  + biases (prior sd {sd}), T={temperature:.2f}", logits / temperature + features @ bias, 1.0, scores[sd])
    print("    biases (logits after the temperature): " + "  ".join(f"{name} {b:+.2f}" for name, b in zip(personas.DESCRIPTORS, bias) if abs(b) >= 0.05))
    for path in args.persona:
        persona = personas.load(path, "cpu")
        persona_logits = persona.logits(rows)
        if persona.temperature > 0:
            report(segments, f"{Path(path).name} as saved", persona_logits, persona.temperature)
        refit = fit(segments, persona_logits, None, 0.0)[0]
        report(segments, f"{Path(path).name} T={refit:.2f} (refitted)", persona_logits, refit, leave_one_out(segments, persona_logits, None, 0.0))
    if args.fit:
        spec = personas.to_spec(personas.Persona(model, temperature, bias * temperature), str(Path(args.model).resolve()), f"fitted to {len(decisions)} human moves")
        Path(args.fit).write_text(json.dumps(spec, indent=2) + "\n")
        print(f"saved {args.fit}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the network whose logits the fitted predictors build on")
    ap.add_argument("--games", nargs="*", default=None, help="tracker game files (default: every file in data/tracker-games)")
    ap.add_argument("--persona", action="append", default=[], help="a persona JSON to score; repeat")
    ap.add_argument("--fit", help="save the fitted temperature-and-biases persona here")
    return ap.parse_args(argv)


def collect(args, model) -> tuple[list[dict], int]:
    """Each human decision: its one-row ``Rows`` and the indices of the moves
    that fit what was seen played."""
    paths = [Path(p) for p in args.games] if args.games else sorted(GAMES.glob("*.json"))
    decisions = []
    skipped = 0
    for path in paths:
        game = json.loads(path.read_text())["game"]
        assert not game.get("leaders"), f"{path.name}: the network's inputs cover the base game only"
        for k, step in enumerate(game["steps"]):
            if step.get("type") != "turn":
                continue
            prefix = dict(game, steps=game["steps"][:k], hand=step.get("hand"))
            for play in step["plays"]:
                if play["seat"] == game["viewer"]:
                    continue
                decision = observe_decision(model, prefix, play)
                if decision is None:
                    continue
                if not decision["played"]:
                    skipped += 1
                    continue
                decisions.append(dict(decision, game=path.name, step=k))
    return decisions, skipped


def observe_decision(model, game: dict, play: dict) -> dict | None:
    """The seat's position before ``play``, or None when the viewer did not
    know its hand or it had one move."""
    state = tracker_api.track(game)
    players, viewer, seat = len(game["players"]), game["viewer"], play["seat"]
    canonical = action_net.plays_canonical(model)
    venv = py7wonders.VecEnv(1, players=players, seed=0, canonical_payments=canonical, pass_gain=action_net.uses_pass_gain(model), threads=observe_threads())
    venv.load(0, state)
    # The viewer's remembered hands say which seats' hands it knows.
    encode = np.zeros(players, bool)
    encode[[viewer, seat]] = True
    slots = acting_hand_slots(model)
    observed, index = observe_rows(venv, encode, half=False, hand_slots=max(slots, action_net.HAND_SEATS))
    assert seat in index, "the seat played but does not act"
    if viewer not in index or not observed.hands[list(index).index(viewer), seat_slot(players, viewer, seat)].any():
        return None
    rows = observed.select(torch.tensor([list(index).index(seat)]))
    rows.hands = rows.hands[:, :slots]
    if int(rows.counts[0]) == 1:
        return None
    actions = tracker_api.describe_actions(state, players, seat, canonical)
    assert [a["card"] for a in actions] == (rows.action_ids.numpy() - 1).tolist(), "the network's moves are in another order"
    return {"rows": rows, "played": played_moves(actions, play, canonical)}


def seat_slot(players: int, viewer: int, seat: int) -> int:
    """``seat``'s row in ``VecEnv.hands``: schema v3's seat order without the
    viewer (left, right, left twice, ...; left is the next seat up)."""
    order: list[int] = []
    for distance in range(1, players):
        for neighbour in ((viewer + distance) % players, (viewer - distance) % players):
            if neighbour not in order and neighbour != viewer:
                order.append(neighbour)
    return order.index(seat)


def played_moves(actions: list[dict], play: dict, canonical: bool) -> list[int]:
    """The indices among ``actions`` that fit ``play``: one move, or every
    move of its kind when the card went face down unseen (a discard, or a
    card buried under a wonder stage); empty when none fits. Canonical
    moves carry one payment each, so only the kind and card must match."""
    matches = [i for i, a in enumerate(actions) if a["kind"] == play["kind"] and play["card"] in (None, a["card"])]
    if play["card"] is not None and not canonical:
        matches = [i for i in matches if (actions[i]["left"], actions[i]["right"]) == (play["left"], play["right"])]
    assert len(matches) <= 1 or play["card"] is None, f"{len(matches)} legal moves fit a {play['kind']} of card {play['card']}"
    return matches


class Segments:
    """Ragged rows' moves as a padded [N, W] layout for fitting."""

    def __init__(self, rows: Rows, played: list[list[int]]):
        counts, offsets = rows.counts.numpy(), rows.offsets.numpy()
        self.size = int(counts.sum())
        slots = np.arange(int(counts.max()))
        self.legal = torch.from_numpy(slots[None, :] < counts[:, None])
        self.positions = torch.from_numpy(np.minimum(offsets[:, None] + slots[None, :], self.size - 1))
        self.played = torch.zeros(self.legal.shape, dtype=torch.bool)
        for i, moves in enumerate(played):
            self.played[i, moves] = True
        assert not (self.played & ~self.legal).any(), "a played move is not legal"
        self.counts = counts

    def __len__(self) -> int:
        return len(self.counts)

    def log_likelihood(self, logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        """Per decision [N]: log-probability of what was seen played."""
        padded = (logits[self.positions] / temperature).masked_fill(~self.legal, -torch.inf)
        return torch.logsumexp(padded.masked_fill(~self.played, -torch.inf), 1) - torch.logsumexp(padded, 1)

    def top1(self, logits: np.ndarray) -> np.ndarray:
        """Per decision [N]: whether the top move fits what was seen played."""
        padded = np.where(self.legal.numpy(), logits[self.positions.numpy()], -np.inf)
        return self.played.numpy()[np.arange(len(padded)), padded.argmax(1)]


def fit(segments: Segments, logits: np.ndarray, features: np.ndarray | None, precision: float, keep: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Temperature (and with ``features``, biases under a Gaussian prior of
    ``precision``) maximising the likelihood of decisions ``keep``. The
    biases add to the logits after the temperature, so the prior means the
    same whatever temperature fits; a persona's go before it (times T)."""
    base = torch.from_numpy(logits)
    x = torch.from_numpy(features) if features is not None else None
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(0 if x is None else x.shape[1], dtype=torch.float64, requires_grad=True)
    weights = torch.ones(len(segments), dtype=torch.float64) if keep is None else torch.from_numpy(keep.astype(np.float64))
    optimizer = torch.optim.LBFGS([log_temperature, bias], max_iter=FIT_ITERATIONS_MAX, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        scored = base / log_temperature.exp()
        if x is not None:
            scored = scored + x @ bias
        value = -(segments.log_likelihood(scored, torch.ones((), dtype=torch.float64)) * weights).sum() + precision / 2 * (bias**2).sum()
        value.backward()
        return value

    optimizer.step(loss)
    return float(log_temperature.detach().exp()), bias.detach().numpy().copy()


def leave_one_out(segments: Segments, logits: np.ndarray, features: np.ndarray | None, precision: float) -> tuple[float, float]:
    """Mean held-out log-loss and top-1 agreement, each decision predicted
    by a fit to all the others."""
    losses, hits = [], []
    for i in range(len(segments)):
        keep = np.ones(len(segments), bool)
        keep[i] = False
        temperature, bias = fit(segments, logits, features, precision, keep)
        scored = logits / temperature if features is None else logits / temperature + features @ bias
        with torch.no_grad():
            losses.append(-float(segments.log_likelihood(torch.from_numpy(scored), torch.tensor(1.0, dtype=torch.float64))[i]))
        hits.append(bool(segments.top1(scored)[i]))
    return float(np.mean(losses)), float(np.mean(hits))


def report(segments: Segments, name: str, logits: np.ndarray, temperature: float, held_out: tuple[float, float] | None = None) -> None:
    with torch.no_grad():
        loss = -float(segments.log_likelihood(torch.from_numpy(np.asarray(logits, np.float64)), torch.tensor(temperature)).mean())
    top1 = float(segments.top1(np.asarray(logits, np.float64)).mean())
    line = f"  {name:<44} top-1 {top1:6.1%}  log-loss {loss:.3f}"
    if held_out is not None:
        line += f"  | held out: top-1 {held_out[1]:6.1%}  log-loss {held_out[0]:.3f}"
    print(line)


if __name__ == "__main__":
    main()
