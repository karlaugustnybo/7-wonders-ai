"""Where PlaybookBot still picks differently from y5. usage: rep_disagree.py [N ...]

Reads the fit-N decision records (collect_fit.py; the held-out sets stay for fit_scorer.py). Each option
is labelled by what it is: a card colour, "stage" or "discard". Prints, per age, how often y5 and the bot
take each kind of option, and the commonest (y5's pick, bot's pick) pairs among the disagreements, by
kind and by card. Saves disagree.{age}.agree and disagree.{age}.{kind}.y5/.bot (shares of decisions).

Age III, counted in points now (playbook_bot.point_values, three coins to the point): saves
disagree.III.top.y5/.bot, the share of decisions where each takes a move worth the most points, and
disagree.III.green.{margin}.y5/.bot/.decisions for science-lane decisions with a green on offer, split by
how many points the best green adds beyond the best other card ("behind": 2+ fewer, "level": within 1,
"ahead": 2+ more).
"""
from collections import Counter, defaultdict
import sys

import numpy as np

from facts import Facts
from paths import DATA, read_records
from pick_features import option_matrix
from playbook_bot import COLOUR, NAME, POINT_FEATURES, POINT_WEIGHTS
from py7wonders_ml.resources import apply_limits

AGES = ("I", "II", "III")
TOP = 12


def label(r, i):
    kind = r["kinds"][i]
    return COLOUR[int(r["cards"][i])] if kind == "build" else kind


def card(r, i):
    kind = r["kinds"][i]
    return NAME[int(r["cards"][i])] if kind == "build" else kind


def main():
    apply_limits()
    counts = [int(x) for x in sys.argv[1:]] or [3, 4, 5, 6, 7]
    facts = Facts("disagree")
    greens = defaultdict(list)  # margin -> [(y5 took a green, bot took a green)]
    for n in counts:
        records = read_records(DATA / f"fit-{n}.pkl.gz")
        print(f"=== {n}p: {len(records)} decisions")
        for age in AGES:
            report(n, age, [r for r in records if r["age"] == age], facts)
        top = [count_points(r, greens) for r in records if r["age"] == "III"]
        top = np.array(top, float)
        facts.add("III.top.y5", float(top[:, 0].mean()), n)
        facts.add("III.top.bot", float(top[:, 1].mean()), n)
        print(f" Age III, a move worth the most points now: y5 {top[:, 0].mean():.0%}, bot {top[:, 1].mean():.0%}")
    print("\nAge III, science lane, a green on offer: green taken, by the best green's margin over the best other card")
    for margin in ("behind", "level", "ahead"):
        g = np.array(greens[margin], float)
        facts.add(f"III.green.{margin}.y5", float(g[:, 0].mean()))
        facts.add(f"III.green.{margin}.bot", float(g[:, 1].mean()))
        facts.add(f"III.green.{margin}.decisions", len(g))
        print(f" {margin:<7} {len(g):7d}  y5 {g[:, 0].mean():4.0%}  bot {g[:, 1].mean():4.0%}")
    facts.save()


def count_points(r, greens):
    """(y5 took a top-points move, bot did) for one Age III decision; files science-lane green offers into greens."""
    ctx = {"age": r["age"], "hand_size": r["hand_size"], "me": r["me"], "left": r["left"], "right": r["right"]}
    rows = r["features"].astype(np.float32)
    points = option_matrix(rows, np.zeros(len(rows), np.float32), ctx, POINT_FEATURES) @ POINT_WEIGHTS
    best = points.max()
    labels = [label(r, i) for i in range(len(rows))]
    green = [i for i, x in enumerate(labels) if x == "green"]
    other = [i for i, x in enumerate(labels) if x not in ("green", "discard", "wonder")]
    if r["lane"] == "science" and green and other:
        margin = points[green].max() - points[other].max()
        key = "behind" if margin <= -2 else "ahead" if margin >= 2 else "level"
        greens[key].append((labels[r["y5"]] == "green", labels[r["bot"]] == "green"))
    return points[r["y5"]] >= best - 1e-6, points[r["bot"]] >= best - 1e-6


def report(n, age, records, facts):
    total = len(records)
    assert total > 0
    y5 = Counter(label(r, r["y5"]) for r in records)
    bot = Counter(label(r, r["bot"]) for r in records)
    differ = [r for r in records if r["y5"] != r["bot"]]
    agree = 1 - len(differ) / total
    facts.add(f"{age}.agree", agree, n)
    print(f"\n Age {age}: {total} decisions, agree {agree:.0%}")
    print("  kind       y5    bot")
    for kind in sorted(set(y5) | set(bot), key=lambda k: -y5[k]):
        facts.add(f"{age}.{kind}.y5", y5[kind] / total, n)
        facts.add(f"{age}.{kind}.bot", bot[kind] / total, n)
        print(f"  {kind:<9} {y5[kind] / total:4.0%} {bot[kind] / total:6.0%}")
    pairs = Counter((label(r, r["y5"]), label(r, r["bot"])) for r in differ)
    print("  y5 takes / bot takes, share of all decisions")
    for (a, b), k in pairs.most_common(TOP):
        print(f"   {a:>8} / {b:<8} {k / total:5.1%}")
    cards = Counter((card(r, r["y5"]), card(r, r["bot"])) for r in differ)
    print("  by card")
    for (a, b), k in cards.most_common(TOP):
        print(f"   {a:>20} / {b:<20} {k / total:5.1%}")


if __name__ == "__main__":
    main()
