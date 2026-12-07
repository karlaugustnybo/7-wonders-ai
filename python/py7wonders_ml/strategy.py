"""What a candidate builds compared with the opponents at its tables.

    uv run python -m py7wonders_ml.strategy --agent ckpt:PATH [--opponent tuned] [--players 7] [--deals 40]

Plays the arena's held-out deals in duplicate format (the candidate in every
seat, the opponent spec in the others, as ``benchmark`` does) and prints,
per Age, the cards built by colour, wonder stages, discards, chain builds and
coins paid to neighbours, then the final score by category. The candidate
column is one seat per game; the opponent column averages the other seats
of the same games, so the difference shows how the candidate plays the same
deals differently.
"""

import argparse
from collections import defaultdict

import numpy as np
import py7wonders

from . import benchmark
from .resources import apply_limits

AGES = ("I", "II", "III")
COLOURS = ("brown", "grey", "blue", "yellow", "red", "green", "purple")
# The engine scores yellow and purple end-game points together as
# "commercial"; its "guild" field stays 0.
CATEGORIES = ("civilian", "military", "treasury", "science", "commercial", "wonder")


def main() -> None:
    apply_limits()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, help="benchmark agent spec, e.g. ckpt:PATH")
    ap.add_argument("--opponent", default="tuned", help="agent spec for the other seats")
    ap.add_argument("--players", type=int, default=7)
    ap.add_argument("--deals", type=int, default=40)
    args = ap.parse_args()
    assert 3 <= args.players <= 7, "the base game seats 3 to 7 players"
    assert 0 < args.deals <= 1000, "deals must be in 1..1000"

    candidate = benchmark.load_agent(args.agent)
    colours = py7wonders.SevenWondersEnv(players=3, seed=0).card_colors()
    totals = {"candidate": defaultdict(float), "opponents": defaultdict(float)}
    games = 0
    for deal in range(args.deals):
        for seat in range(args.players):
            seats = play_tracked(candidate, seat, args, deal, colours)
            add(totals["candidate"], seats[seat], 1.0)
            others = [s for p, s in enumerate(seats) if p != seat]
            for stats in others:
                add(totals["opponents"], stats, 1.0 / len(others))
            games += 1
    report(totals, games, args)


def play_tracked(candidate, seat: int, args, deal: int, colours: dict[int, str]) -> list[dict[str, float]]:
    """One arena deal with the candidate in ``seat``; per-seat counters."""
    n = args.players
    env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal)
    env.reset()
    opponent = benchmark.opponent_agent(args.opponent, salt=deal * 8 + seat)
    seats = [defaultdict(float) for _ in range(n)]
    # Bounded like the arena: a base game ends after about 20 table steps.
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            break
        age = env.age
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                joint.append(None)
                continue
            action = legal[(candidate if p == seat else opponent).act(env, p)]
            count_action(seats[p], action, age, colours)
            joint.append(action)
        env.step(joint)
    assert env.is_done(), f"deal {deal} still running after {benchmark.STEPS_MAX} steps"
    result = env.result()
    for p, stats in enumerate(seats):
        for category in CATEGORIES:
            stats[f"points {category}"] = result["breakdowns"][p][category]
        stats["points total"] = result["scores"][p]
        stats["win"] = float(result["ranks"][p] == 1)
    return seats


def count_action(stats: dict[str, float], action: tuple, age: str, colours: dict[int, str]) -> None:
    kind = action[0]
    if kind == "build":
        stats[f"{age} {colours[action[1]]}"] += 1
        pay_counts(stats, age, action[2])
    elif kind == "wonder":
        stats[f"{age} wonder stage"] += 1
        pay_counts(stats, age, action[3])
    elif kind == "discard":
        stats[f"{age} discard"] += 1


def pay_counts(stats: dict[str, float], age: str, payment: tuple) -> None:
    _, _, _, coins_left, coins_right, free, *_ = payment
    stats[f"{age} chain build"] += free == "chain"
    stats[f"{age} coins to neighbours"] += coins_left + coins_right


def add(total: dict[str, float], stats: dict[str, float], weight: float) -> None:
    for key, value in stats.items():
        total[key] += weight * value


def report(totals: dict[str, dict[str, float]], games: int, args) -> None:
    rows = [f"{age} {what}" for age in AGES for what in (*COLOURS, "wonder stage", "discard", "chain build", "coins to neighbours")]
    rows += [f"points {c}" for c in CATEGORIES] + ["points total", "win"]
    print(f"{args.agent} vs {args.opponent}: {args.players}p, {args.deals} deals, {games} games")
    print(f"{'per game':<28} {'candidate':>10} {'opponents':>10} {'diff':>7}")
    for row in rows:
        a, b = totals["candidate"][row] / games, totals["opponents"][row] / games
        if np.isclose(a, 0) and np.isclose(b, 0):
            continue
        print(f"{row:<28} {a:>10.2f} {b:>10.2f} {a - b:>+7.2f}")


if __name__ == "__main__":
    main()
