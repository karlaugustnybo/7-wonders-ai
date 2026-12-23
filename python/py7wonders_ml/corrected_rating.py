"""The app's rating from real tables, corrected against fields with a known answer.

``val_rating`` credits the app with the transfer of a seat's regret to its
real points. That reads 265 Elo low on a field of people networks and 94 low
on the planning field, where direct play gives the answer (EXPERIMENTS.md,
2026-12-22): a seat's regret is mostly what its position allowed, which its
points cannot show. This estimator replaces it, frozen before it was run on
the third, held-out field:

- **Credit.** At each decision a seat's *act* is the value of its move minus
  the average over the moves a people network expects there. The act is what
  the seat did, so its slope on the seat's real points (relative to the
  table, sampling noise taken out) says how far the search's points are real
  ones. The app's gain is that slope times the mean regret per seat-game.
- **Luck.** The app in a seat scores what the seat scored without its own
  acts, plus the gain: the seat keeps its deals and its table.
- **Loss.** Against both known fields the app also cost its table about 5
  points in all, spread evenly over the other seats.

``--hold-elo`` fits the credit with the seat's rating (relative to its
table) held fixed: strong people also win in ways the act does not see, and
the plain slope takes part of that as credit.

The seat then meets its table's points and ratings, as in ``val_rating``,
and the bootstrap over tables refits all of it but the loss.

    cd python && uv run python -m py7wonders_ml.corrected_rating odds OUT.pkl NETWORK GAMES.json.gz REGRET.json...
    cd python && uv run python -m py7wonders_ml.corrected_rating rate ODDS.pkl GAMES.json.gz REGRET.json...

``odds`` replays each judged position with the lowest-id rebuild, so the
regrets must come from it (no ``--fill-seed``). ``rate`` also reads the seats
at one of BGA's additional wonders alone, where a set has any. Prints
aggregates only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from .own_rating import performance_weighted
from .resources import apply_limits
from .val_rating import picked_advice, stream_decisions

ADVISOR, SEARCH_Z = "top8@256", 1.0  # the shipped search
TABLE_LOSS = 5.0  # points the app costs its table, over all other seats (4.5 and 4.7 on the two known fields)
DRAWS = 300
MASS_MIN = 1e-3  # below it none of the policy's moves was scored, so an act has no baseline


def main() -> None:
    apply_limits()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = ap.add_subparsers(dest="command", required=True)
    odds_ap = commands.add_parser("odds", help="a people network's odds at every judged decision")
    odds_ap.add_argument("out", type=Path)
    odds_ap.add_argument("network", type=Path)
    rate_ap = commands.add_parser("rate", help="the corrected rating")
    rate_ap.add_argument("odds", type=Path)
    rate_ap.add_argument("--hold-elo", action="store_true", help="fit the credit at a fixed relative rating")
    for command in (odds_ap, rate_ap):
        command.add_argument("games", type=Path)
        command.add_argument("regrets", type=Path, nargs="+")
    args = ap.parse_args()
    with gzip.open(args.games, "rt") as f:
        games = json.load(f)["games"]
    if args.command == "odds":
        with open(args.out, "wb") as f:
            pickle.dump(people_odds(args.network, games, args.regrets), f)
        return
    with open(args.odds, "rb") as f:
        report(read_seats(games, pickle.load(f), args.regrets), args.hold_elo)


def people_odds(network: Path, games: list[dict], regrets: list[Path]) -> dict[tuple[int, int, int], list[float]]:
    """(game number, step, seat) -> the network's probability of each move the judge scored."""
    from . import action_net, split
    from .tracker_api import network_moves

    people = action_net.load(str(network)).eval()
    wanted: dict[tuple[int, int], list[tuple[int, list[int], list[dict]]]] = {}
    for path in regrets:
        for d in stream_decisions(path):
            wanted.setdefault((d["game"], d["turn"]), []).append((d["seat"], d["searched"], d["moves"]))
    odds = {}
    for (number, turn), rows in sorted(wanted.items()):
        game = games[number - 1]
        _, moves = network_moves(people, split.replayer(game).replay(game, before=turn), len(game["wonders"]), [seat for seat, _, _ in rows])
        for seat, searched, scored in rows:
            actions = moves[seat][0]
            for index, move in zip(searched, scored, strict=True):
                same = all(actions[index].get(field) == move.get(field) for field in ("kind", "card", "leader", "picked", "left", "right"))
                assert same, "the rebuild lists other moves than the judge saw"
            odds[(number, turn, seat)] = [actions[index]["probability"] for index in searched]
    print(f"{len(odds)} decisions; mean policy mass on scored moves {np.mean([sum(p) for p in odds.values()]):.3f}")
    return odds


def read_seats(games: list[dict], odds: dict, regrets: list[Path]) -> dict[str, np.ndarray]:
    """Every seat of every judged table: its points and rating, and, summed
    over its decisions, its act, the act's sampling variance and its regret
    (held-out ruler). ``judged`` is False for a seat without decisions."""
    sums: dict[tuple[int, int], np.ndarray] = {}
    for path in regrets:
        for d in stream_decisions(path):
            human, held = d["human"], np.array(d["held_points"], float)
            assert d["final_points"] == games[d["game"] - 1]["scores"][d["seat"]], "the judge's game is not the export's"
            policy = np.array(odds[(d["game"], d["turn"], d["seat"])], float)
            baseline = policy @ held / policy.sum() if policy.sum() >= MASS_MIN else held[human]
            act = held[human] - baseline
            _, advice = picked_advice(d, ADVISOR, SEARCH_Z, proven=False)
            regret = 0.0 if advice in d["played_set"] else (held[advice] - held[human]).mean()
            row = sums.setdefault((d["game"], d["seat"]), np.zeros(3))
            row += act.mean(), act.var(ddof=1) / len(act), regret
    from .tracker_api import ADDITIONAL_BOARDS

    rows = []
    for number in sorted({number for number, _ in sums}):
        game = games[number - 1]
        for seat, points in enumerate(game["scores"]):
            row = sums.get((number, seat))
            rows.append((number, len(game["scores"]), points, game["elo"][seat], row is not None, *(np.zeros(3) if row is None else row), game["wonders"][seat] in ADDITIONAL_BOARDS))
    table = np.array(rows, float)
    names = ("game", "players", "points", "elo", "judged", "act", "act_noise", "regret", "additional")
    seats = {name: table[:, i] for i, name in enumerate(names)}
    seats["judged"] = seats["judged"] > 0
    seats["table"] = np.unique(seats["game"], return_inverse=True)[1]
    return seats


def report(seats: dict[str, np.ndarray], hold_elo: bool) -> None:
    subject, opponent = seat_pairs(seats)
    tables = int(seats["table"].max()) + 1
    rng = np.random.default_rng(0)
    draws = [np.ones(tables)] + [np.bincount(rng.choice(tables, tables), minlength=tables).astype(float) for _ in range(DRAWS)]
    counts = sorted(set(seats["players"].astype(int)))
    groups = [("all", np.ones(len(subject), bool))] + [(f"{n}p", seats["players"][subject] == n) for n in counts]
    if seats["additional"].any():
        groups.append(("additional wonder", seats["additional"][subject] > 0))
    slopes, played, corrected = [], [], []
    for draw in draws:
        weights = draw[seats["table"]]
        slope, points = app_points(seats, weights, hold_elo)
        slopes.append(slope)
        played.append([rating(seats, seats["points"], 0.0, subject[g], opponent[g], weights) for _, g in groups])
        corrected.append([rating(seats, points, TABLE_LOSS, subject[g], opponent[g], weights) for _, g in groups])
    low, high = np.percentile(slopes[1:], [2.5, 97.5])
    judged = seats["judged"]
    print(f"{tables} tables, {judged.sum()} judged seats; regret {seats['regret'][judged].mean():.1f} points per seat-game")
    print(f"real points per point of act: {slopes[0]:.2f} [{low:.2f}, {high:.2f}]; the app's gain {slopes[0] * seats['regret'][judged].mean():.1f}")
    for name, values in (("people as played", played), ("the app", corrected)):
        lows, highs = np.nanpercentile(np.array(values[1:]), [2.5, 97.5], axis=0)
        print(f"{name:18s}" + "".join(f"  {group} {values[0][i]:.0f} [{lows[i]:.0f}, {highs[i]:.0f}]" for i, (group, _) in enumerate(groups)))


def app_points(seats: dict[str, np.ndarray], weights: np.ndarray, hold_elo: bool = False) -> tuple[float, np.ndarray]:
    """The act's slope on real points, and the app's points in every seat, at one set of weights."""
    table, size = seats["table"], seats["players"]
    act = seats["act"] - table_mean(seats["act"], table)
    points = seats["points"] - table_mean(seats["points"], table)
    if hold_elo:
        # Frisch-Waugh: what is left of both once the relative rating is taken out gives the same slope as fitting it alongside.
        elo = seats["elo"] - table_mean(seats["elo"], table)
        assert weights @ elo**2 > 0, "every seat has its table's rating: nothing to hold"
        act = act - (weights @ (act * elo)) / (weights @ elo**2) * elo
        points = points - (weights @ (points * elo)) / (weights @ elo**2) * elo
    noise = (1 - 2 / size) * seats["act_noise"] + np.bincount(table, seats["act_noise"])[table] / size**2
    spread = weights @ act**2
    assert spread > weights @ noise, "the act's sampling noise exceeds its spread"
    slope = float(weights @ (act * points) / (spread - weights @ noise))
    # What the noisy act predicts of the seat's own points: the plain slope, not the corrected one.
    predicted = float(weights @ (act * points) / spread)
    judged = seats["judged"] * weights
    judged = judged / judged.sum()
    own = predicted * (seats["act"] - judged @ seats["act"])
    return slope, seats["points"] - own + slope * (judged @ seats["regret"])


def table_mean(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    return (np.bincount(table, values) / np.bincount(table))[table]


def seat_pairs(seats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Every (judged seat, rated opponent at its table), as seat indices."""
    pairs = []
    start = 0
    while start < len(seats["table"]):
        members = range(start, start + int(seats["players"][start]))
        pairs.extend((s, o) for s in members for o in members if s != o and seats["judged"][s] and seats["elo"][o] > 0)
        start = members.stop
    table = np.array(pairs)
    return table[:, 0], table[:, 1]


def rating(seats, points: np.ndarray, table_loss: float, subject: np.ndarray, opponent: np.ndarray, weights: np.ndarray) -> float:
    if weights[subject].sum() == 0:
        return np.nan  # a bootstrap draw without this player count
    theirs = seats["points"][opponent] - table_loss / (seats["players"][opponent] - 1)
    score = (points[subject] > theirs) + 0.5 * (points[subject] == theirs)
    return performance_weighted(score, seats["elo"][opponent], weights[subject])


if __name__ == "__main__":
    main()
