"""Do the agents play the tactics strategy guides and top human players use?

    cd python && uv run python -m py7wonders_ml.tactics --agent ckpt:PATH [--players 3] [--deals 100]

Plays self-play tables (the agent in every seat, so every seat is a sample, as
in a game among equals) on the strength arena's held-out deals and measures
the tactics catalogued in ``docs/strategy.md``: resource counts, Age I dual
resources and trading posts, coins, discards, chains, military margins, science
commitment, denial of science cards, wonder timing, and score profiles. Each
line names the guide claim or the top-BGA-player figure it is compared with.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict

import numpy as np

import py7wonders

from . import benchmark
from .resources import apply_limits

AGES = ("I", "II", "III")
DUAL_RESOURCES = {"Tree Farm", "Excavation", "Clay Pit", "Timber Yard", "Forest Cave", "Mine"}
TRADE_CARDS = {"East Trading Post", "West Trading Post", "Marketplace"}
CATEGORIES = ("civilian", "military", "treasury", "science", "commercial", "guild", "wonder")


def main() -> None:
    apply_limits()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, help="benchmark agent spec, e.g. ckpt:PATH or tuned")
    ap.add_argument("--players", type=int, default=3)
    ap.add_argument("--deals", type=int, default=100)
    args = ap.parse_args()
    assert 3 <= args.players <= 7, "the base game seats 3 to 7 players"
    assert 0 < args.deals <= 1000, "deals must be in 1..1000"

    env = py7wonders.SevenWondersEnv(players=3, seed=0)
    colours = env.card_colors()
    # card_names maps each name to one id; duplicate copies need card_name.
    names = {i: env.card_name(i) for i in colours}
    seats: list[dict] = []
    for deal in range(args.deals):
        seats += play_tracked(args, deal, names, colours)
    report(seats, args)


def play_tracked(args, deal: int, names: dict[int, str], colours: dict[int, str]) -> list[dict]:
    """One self-play game; returns one record per seat."""
    n = args.players
    env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal)
    env.reset()
    agents = [benchmark.opponent_agent(args.agent, salt=deal * 8 + p) for p in range(n)]
    seats = [defaultdict(float, decisions=[]) for _ in range(n)]
    strength = {}  # (age, seat) -> shields when the age's conflicts resolve
    # Bounded like the arena: a base game ends after about 20 table steps.
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            break
        age = env.age
        observations = [env.observation(p) for p in range(n)]
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                joint.append(None)
                continue
            action = legal[agents[p].act(env, p)]
            seats[p]["decisions"].append(decision(action, legal, observations, p, n, age, names, colours))
            joint.append(action)
        env.step(joint)
        if env.is_done() or env.age != age:
            for p in range(n):
                view = env.observation(p)["self"]
                strength[age, p] = view["military_strength"]
                seats[p][f"coins end {age}"] = view["coins"]
    assert env.is_done(), f"deal {deal} still running after {benchmark.STEPS_MAX} steps"
    result = env.result()
    for p, seat in enumerate(seats):
        view = env.observation(p)["self"]
        seat["built"] = [names[c] for c in view["built_cards"]]
        seat["colours"] = Counter(colours[c] for c in view["built_cards"])
        seat["science_symbols"] = sorted(view["science_counts"], reverse=True)
        seat["wonder"] = view["wonder"]
        seat["stages"] = view["stages_built"]
        seat["points"] = {c: result["breakdowns"][p][c] for c in CATEGORIES}
        seat["total"] = result["scores"][p]
        seat["rank"] = result["ranks"][p]
        seat["conflicts"] = conflicts(strength, p, n)
        seat["final_strength"] = strength["III", p]
    return seats


def decision(action, legal, observations, p: int, n: int, age: str, names, colours) -> dict:
    """What one pick looked like: the move, the hand, and who receives the hand."""
    obs = observations[p]
    receiver = (p + (1 if age in ("I", "III") else -1)) % n
    hand = [names[c] for c in obs["hand"]]
    card = names[action[1]] if len(action) > 1 else None
    payment = action[2] if action[0] == "build" else action[3] if action[0] == "wonder" else None
    could_build = {names[a[1]] for a in legal if a[0] == "build"}
    return {
        "age": age,
        "turn": obs["turn"],
        "kind": action[0],
        "card": card,
        "colour": colours[action[1]] if card else None,
        "hand": hand,
        "could_build": could_build,
        "paid_neighbours": (payment[3] + payment[4]) if payment else 0,
        "chain": bool(payment) and payment[5] == "chain",
        "receiver_science": sum(observations[receiver]["self"]["science_counts"]),
        "own_science": sum(obs["self"]["science_counts"]),
    }


def conflicts(strength: dict, p: int, n: int) -> list[tuple[str, int]]:
    """(age, margin) for each of the seat's six conflicts (two per age)."""
    out = []
    for age in AGES:
        for q in ((p - 1) % n, (p + 1) % n):
            out.append((age, strength[age, p] - strength[age, q]))
    return out


WONDERS = ("Alexandria", "Babylon", "Ephesos", "Gizah", "Halikarnassos", "Olympia", "Rhodos")


def report(seats: list[dict], args) -> None:
    """Print each tactic beside its guide claim or top-BGA figure (3p, March 2020)."""
    games = len(seats) // args.players
    wins = np.array([s["rank"] == 1 for s in seats], float)
    print(f"{args.agent}: {args.players}p self-play, {games} games, {len(seats)} seats")
    print(f"avg points {mean(s['total'] for s in seats):.1f}, winner avg {mean(s['total'] for s in seats if s['rank'] == 1):.1f}, base win rate {wins.mean():.0%}")

    section("Score profile (BGA top 3p: civil 15.6, mil +8.1/-2.6, coins 3.6, wonder 6.9, sci 11.9, yellow+guild 10.3, total 53.8)")
    for c in CATEGORIES:
        row(f"points {c}", [s["points"][c] for s in seats])
    row("military victory points", [victory_points(s) for s in seats])
    row("military defeat points", [-sum(m < 0 for _, m in s["conflicts"]) for s in seats])
    # The paper's "military over 60%" is its tree's root split, military victory points >= 16.
    row("military victory points >= 16 (BGA 17%)", [victory_points(s) >= 16 for s in seats], pct=True)
    row("science points >= 30", [s["points"]["science"] >= 30 for s in seats], pct=True)

    section("Structures per game (BGA: blue 3.2, green 2.6, red 2.3, yellow 2.4, brown 2.6, grey 1.0, guild 1.2)")
    for colour in ("blue", "green", "red", "yellow", "brown", "grey", "purple"):
        row(f"{colour} cards", [s["colours"][colour] for s in seats])
    row("wonder stages (BGA 2.57)", [s["stages"] for s in seats])
    row("chain builds (BGA 2.69)", [sum(d["chain"] for d in s["decisions"]) for s in seats])
    row("discards (BGA 0.71)", [count(s, kind="discard") for s in seats])
    row("coins paid to neighbours (BGA 9.9)", [sum(d["paid_neighbours"] for d in s["decisions"]) for s in seats])

    section("Resources (guides: 3-4 resource cards in Age I, 6-7 by end of Age II; dual cards gone by pick 2)")
    resource = lambda d: d["kind"] == "build" and d["colour"] in ("brown", "grey")
    row("resource cards, Age I", [sum(resource(d) for d in s["decisions"] if d["age"] == "I") for s in seats])
    row("resource cards, Ages I-II", [sum(resource(d) for d in s["decisions"] if d["age"] != "III") for s in seats])
    dual = [d for s in seats for d in s["decisions"] if d["age"] == "I" and d["turn"] <= 2 and DUAL_RESOURCES & d["could_build"]]
    row("picks 1-2 with a buildable dual card: took one", [d["card"] in DUAL_RESOURCES and d["kind"] == "build" for d in dual], pct=True)
    row("built a trading post/marketplace in Age I", [bool(TRADE_CARDS & set(built_in(s, "I"))) for s in seats], pct=True)
    row("Forum/Caravansery built via chain", [d["chain"] for s in seats for d in s["decisions"] if d["card"] in ("Forum", "Caravansery") and d["kind"] == "build"], pct=True)
    row("win rate, raw materials above Q3 (BGA: 69% lose)", wins[above_quantile(seats, lambda s: s["colours"]["brown"], 0.75)], pct=True)

    section("Coins (guides: keep coins through Age I, then spend; BGA: hoarders lose)")
    row("coins paid to neighbours in Age I", [sum(d["paid_neighbours"] for d in s["decisions"] if d["age"] == "I") for s in seats])
    row("coins at end of Age I", [s["coins end I"] for s in seats])
    row("coins at end of game", [s["coins end III"] for s in seats])
    row("win rate, coins above mean (BGA: 64% lose)", wins[above_mean(seats, lambda s: s["coins end III"])], pct=True)
    row("Age I last pick discarded for coins", [d["kind"] == "discard" for s in seats for d in s["decisions"] if d["age"] == "I" and d["turn"] == 6], pct=True)

    report_military_science(seats, wins)
    report_wonders(seats, wins)
    report_habits(seats, wins, args.players)


def report_military_science(seats: list[dict], wins: np.ndarray) -> None:
    section("Military (guides: stay competitive, win by small margins, avoid arms races, drop out of lost races)")
    row("shields at game end (BGA 4.66)", [s["final_strength"] for s in seats])
    row("seats with no red card", [s["colours"]["red"] == 0 for s in seats], pct=True)
    row("red cards in Age I", [count(s, age="I", colour="red") for s in seats])
    for age in AGES:
        margins = [m for s in seats for a, m in s["conflicts"] if a == age]
        row(f"Age {age}: conflicts won / tied / lost", [np.sign(m) for m in margins], fmt=lambda a: f"{np.mean(a > 0):.0%} / {np.mean(a == 0):.0%} / {np.mean(a < 0):.0%}")
        # Shields beyond the one needed to beat the stronger neighbour, for seats that won both.
        excess = [min(m for a, m in s["conflicts"] if a == age) - 1 for s in seats if all(m > 0 for a, m in s["conflicts"] if a == age)]
        row(f"Age {age}: won both, excess shields 0 / 1-2 / 3+", excess, fmt=lambda a: f"{np.mean(a == 0):.0%} / {np.mean((a >= 1) & (a <= 2)):.0%} / {np.mean(a >= 3):.0%}")
    lost_race = [s for s in seats if all(m < 0 for a, m in s["conflicts"] if a == "II")]
    row("lost both Age II conflicts: red cards in Age III", [count(s, age="III", colour="red") for s in lost_race])
    row("win rate, red cards above mean (BGA: 65% of winners)", wins[above_mean(seats, lambda s: s["colours"]["red"])], pct=True)
    row("win rate, no red card (BGA: 76% lose)", wins[[s["colours"]["red"] == 0 for s in seats]], pct=True)

    section("Science (guides: all or nothing; 2+ greens in Age I; 2-3 full sets)")
    greens = np.array([s["colours"]["green"] for s in seats])
    row("green cards: 0 / 1 / 2-3 / 4+", greens, fmt=lambda a: f"{np.mean(a == 0):.0%} / {np.mean(a == 1):.0%} / {np.mean((a >= 2) & (a <= 3)):.0%} / {np.mean(a >= 4):.0%}")
    row("science points (BGA median 1, Q3 21)", [s["points"]["science"] for s in seats], fmt=lambda a: f"mean {a.mean():.1f}, median {np.median(a):.0f}, Q3 {np.quantile(a, 0.75):.0f}")
    scientists = [s for s in seats if s["colours"]["green"] >= 4]
    row("4+ greens: greens built in Age I", [count(s, age="I", colour="green") for s in scientists])
    row("4+ greens: complete sets", [s["science_symbols"][2] for s in scientists])
    row("4+ greens: science points", [s["points"]["science"] for s in scientists])
    row("win rate with 4+ greens", wins[greens >= 4], pct=True)
    row("win rate with 1-3 greens (dabbling)", wins[(greens >= 1) & (greens <= 3)], pct=True)

    section("Denial (guides: hate-draft only a strong science player; strongest at 3p and in Age III)")
    # The next holder already has 3+ science symbols, the passer has at most 1, and the hand holds a green.
    spots = [d for s in seats for d in s["decisions"] if d["receiver_science"] >= 3 and d["own_science"] <= 1 and any(card_colour(c) == "green" for c in d["hand"]) and d["turn"] < 6]
    row("science player downstream, green in hand: removed a green", [d["colour"] == "green" for d in spots], pct=True)
    row("  ... of which by burying/discarding it", [d["colour"] == "green" and d["kind"] != "build" for d in spots], pct=True)
    for age in AGES:
        row(f"  ... in Age {age}: removed / buried", [(d["colour"] == "green", d["colour"] == "green" and d["kind"] != "build") for d in spots if d["age"] == age], fmt=lambda a: f"{a[:, 0].mean():.0%} / {a[:, 1].mean():.0%}")
    calm = [d for s in seats for d in s["decisions"] if d["receiver_science"] <= 1 and d["own_science"] <= 1 and any(card_colour(c) == "green" for c in d["hand"]) and d["turn"] < 6]
    row("no science player downstream: removed a green (baseline)", [d["colour"] == "green" for d in calm], pct=True)
    row("  ... of which by burying/discarding it", [d["colour"] == "green" and d["kind"] != "build" for d in calm], pct=True)
    buried = [d for s in seats for d in s["decisions"] if d["kind"] in ("wonder", "discard")]
    row("cards spent on wonders/discards that were buildable", [d["card"] in d["could_build"] for d in buried], pct=True)
    row("colour of cards spent on wonders/discards", [d["colour"] for d in buried], fmt=lambda a: ", ".join(f"{c} {n / len(a):.0%}" for c, n in Counter(a).most_common()))


def report_wonders(seats: list[dict], wins: np.ndarray) -> None:
    section("Wonder (guides: about one stage per age; keep a stage for a dead last card)")
    for age in AGES:
        row(f"stages built in Age {age}", [count(s, age=age, kind="wonder") for s in seats])
    last = [d for s in seats for d in s["decisions"] if d["turn"] == 6]
    row("last pick of an age spent on a stage", [d["kind"] == "wonder" for d in last], pct=True)

    section("Per Wonder, Day side (BGA A side: Rhodes mil 11.8, Babylon sci 21.5, Halikarnassos sci 18.2, Gizah wonder 12.3)")
    print(f"{'wonder':<16}{'seats':>6}{'win':>7}{'mil':>7}{'sci':>7}{'wonder':>8}{'total':>7}")
    for w, name in enumerate(WONDERS):
        group = [s for s in seats if s["wonder"] // 2 == w]
        if group:
            military, science, wonder = (mean(s["points"][c] for s in group) for c in ("military", "science", "wonder"))
            win = mean(s["rank"] == 1 for s in group)
            print(f"{name:<16}{len(group):>6}{win:>7.0%}{military:>7.1f}{science:>7.1f}{wonder:>8.1f}{mean(s['total'] for s in group):>7.1f}")


# Cards the guides rate weak or strong, to check against the network's take rate.
GUIDE_WEAK = ("Tavern", "Vineyard", "Bazar", "Haven", "Lighthouse", "Chamber of Commerce", "Arena")
GUIDE_STRONG = ("Forum", "Caravansery", "Marketplace", "Scientists Guild", "Builders Guild")


def report_habits(seats: list[dict], wins: np.ndarray, n: int) -> None:
    """Habits no guide describes: card preferences, niches beside neighbours, science shape."""
    section("Card take rate: built when buildable (picks with the card in the hand and affordable)")
    offered, taken = Counter(), Counter()
    for s in seats:
        for d in s["decisions"]:
            for card in d["could_build"]:
                offered[card] += 1
                taken[card] += d["kind"] == "build" and d["card"] == card
    rates = sorted(((taken[c] / offered[c], c) for c in offered if offered[c] >= 100), reverse=True)
    print("  most taken:  " + ", ".join(f"{c} {r:.0%}" for r, c in rates[:10]))
    print("  least taken: " + ", ".join(f"{c} {r:.0%}" for r, c in rates[-10:]))
    print("  guide weak:  " + ", ".join(f"{c} {taken[c] / offered[c]:.0%}" for c in GUIDE_WEAK if offered[c]))
    print("  guide strong: " + ", ".join(f"{c} {taken[c] / offered[c]:.0%}" for c in GUIDE_STRONG if offered[c]))
    for age in AGES:
        first = [d["colour"] if d["kind"] == "build" else d["kind"] for s in seats for d in s["decisions"] if d["age"] == age and d["turn"] == 1]
        row(f"Age {age} first pick", first, fmt=lambda a: ", ".join(f"{c} {k / len(a):.0%}" for c, k in Counter(a).most_common(4)))

    section("Niches per table (count of seats in a niche, against independent seats at the same rate)")
    scientist = lambda s: s["colours"]["green"] >= 4
    soldier = lambda s: s["colours"]["red"] >= 3
    tables = len(seats) // n
    for name, test in (("scientists (4+ greens)", scientist), ("soldiers (3+ reds)", soldier)):
        per_table = np.array([sum(test(s) for s in seats[t * n : (t + 1) * n]) for t in range(tables)])
        rate = per_table.mean() / n
        expected = [math.comb(n, k) * rate**k * (1 - rate) ** (n - k) for k in range(4)]
        row(f"{name}: tables with 0 / 1 / 2 / 3+", per_table, fmt=lambda a: " / ".join(f"{np.mean(a == k):.0%}" for k in range(3)) + f" / {np.mean(a >= 3):.0%}")
        print(f"  {'  ... if seats were independent':<58} " + " / ".join(f"{e:.0%}" for e in expected[:3]) + f" / {1 - sum(expected[:3]):.0%}")
    row("scientist sharing the table with another: win rate", wins[[scientist(s) and sum(scientist(q) for q in seats[i // n * n : i // n * n + n]) >= 2 for i, s in enumerate(seats)]], pct=True)
    row("scientist alone at the table: win rate", wins[[scientist(s) and sum(scientist(q) for q in seats[i // n * n : i // n * n + n]) == 1 for i, s in enumerate(seats)]], pct=True)

    section("Science shape for 4+ greens (sets of three versus stacking one symbol)")
    scientists = [s for s in seats if scientist(s)]
    row("symbol counts, most / middle / least", [tuple(s["science_symbols"]) for s in scientists], fmt=lambda a: " / ".join(f"{v:.1f}" for v in a.mean(axis=0)))
    row("share of science points from sets", [7 * s["science_symbols"][2] / max(1, s["points"]["science"]) for s in scientists], pct=True)

    section("Discards (when and with how much)")
    discards = [d for s in seats for d in s["decisions"] if d["kind"] == "discard"]
    row("discards by age", [d["age"] for d in discards], fmt=lambda a: ", ".join(f"{g} {k / len(a):.0%}" for g, k in sorted(Counter(a).items())))
    row("discards on the last pick of an age", [d["turn"] == 6 for d in discards], pct=True)


_COLOUR: dict[str, str] = {}


def card_colour(name: str) -> str:
    if not _COLOUR:
        env = py7wonders.SevenWondersEnv(players=3, seed=0)
        _COLOUR.update({env.card_name(i): colour for i, colour in env.card_colors().items()})
    return _COLOUR[name]


def victory_points(seat: dict) -> int:
    return sum({"I": 1, "II": 3, "III": 5}[a] for a, m in seat["conflicts"] if m > 0)


def built_in(seat: dict, age: str) -> list[str]:
    return [d["card"] for d in seat["decisions"] if d["age"] == age and d["kind"] == "build"]


def count(seat: dict, **match) -> int:
    return sum(all(d[k] == v for k, v in match.items()) for d in seat["decisions"])


def above_mean(seats, key) -> np.ndarray:
    values = np.array([key(s) for s in seats], float)
    return values > values.mean()


def above_quantile(seats, key, q: float) -> np.ndarray:
    values = np.array([key(s) for s in seats], float)
    return values > np.quantile(values, q)


def mean(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def section(title: str) -> None:
    print(f"\n## {title}")


def row(label: str, values, pct: bool = False, fmt=None) -> None:
    a = np.asarray(list(values))
    if a.size == 0:
        print(f"  {label:<58} (no cases)")
        return
    if fmt is None:
        fmt = (lambda a: f"{np.mean(a):.0%}") if pct else (lambda a: f"{np.mean(a):.2f}")
    print(f"  {label:<58} {fmt(a):<24} n={len(a)}")


if __name__ == "__main__":
    main()
