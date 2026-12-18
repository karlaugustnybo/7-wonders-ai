"""Age I, a red or a brown: when y5 takes the brown, and how often the rule bot does. usage: rep_brown.py

Reads the fit-N and fit-hold-N decision records (collect_fit.py). Keeps Age I decisions where the hand
holds a red and a brown y5 could build, and y5 built one of them. Saves brown.* facts: the share of
those decisions where y5 (and the rule bot `PlaybookBot`) took the brown, overall per count and split
by how many browns y5 already had, whether a double brown was on offer, and whether the cheapest red
needed coins paid to a neighbour. Also saves brown.offer.{double|first single}.y5/.bot/.decisions: every Age I
decision with a double brown on offer, or (none owned, no double) a single brown, whatever else is in hand.
"""
from collections import defaultdict

import numpy as np
from facts import Facts
from paths import DATA, read_records
from playbook_bot import COLOUR, DOUBLE_NAMES, NAME
from py7wonders_ml.resources import apply_limits

COUNTS = (3, 4, 5, 6, 7)
PAY_LEFT, PAY_RIGHT = 40, 41  # v3 action columns: coins paid to each neighbour / 5


def main():
    apply_limits()
    facts = Facts("brown")
    groups = defaultdict(list)  # split -> [(y5 took brown, bot took brown)]
    for n in COUNTS:
        records = [r for name in (f"fit-{n}", f"fit-hold-{n}") for r in read_records(DATA / f"{name}.pkl.gz") if r["age"] == "I"]
        for r in records:
            offer = brown_offer(r)
            if offer:
                groups[f"offer.{offer[0]}"].append(offer[1:])
        rows = list(decisions(records))
        y5, bot = np.mean([r["y5"] for r in rows]), np.mean([r["bot"] for r in rows])
        facts.add("y5", float(y5), n)
        facts.add("bot", float(bot), n)
        facts.add("decisions", len(rows), n)
        print(f"{n}p: {len(rows)} decisions, y5 takes the brown {y5:.0%}, the rule bot {bot:.0%}")
        for r in rows:
            for split in splits(r):
                groups[split].append((r["y5"], r["bot"]))
    print("\nsplit                                    decisions  y5 brown  bot brown")
    for split in sorted(groups):
        g = np.array(groups[split], float)
        print(f" {split:<40} {len(g):8d} {g[:, 0].mean():8.0%} {g[:, 1].mean():9.0%}")
        facts.add(f"{split}.y5", float(g[:, 0].mean()))
        facts.add(f"{split}.bot", float(g[:, 1].mean()))
        facts.add(f"{split}.decisions", len(g))
    facts.save()


def decisions(records):
    """One row per Age I red-or-brown decision: what y5 and the bot took and the context that splits it."""
    for r in records:
        if r["age"] != "I":
            continue
        colours = [COLOUR[int(c)] if k == "build" else k for c, k in zip(r["cards"], r["kinds"])]
        reds = [i for i, c in enumerate(colours) if c == "red"]
        browns = [i for i, c in enumerate(colours) if c == "brown"]
        if not reds or not browns or colours[r["y5"]] not in ("red", "brown"):
            continue
        features = r["features"].astype(np.float32)
        yield {
            "y5": colours[r["y5"]] == "brown", "bot": colours[r["bot"]] == "brown",
            "owned": min(r["me"]["colours"]["brown"], 2),
            "double": any(NAME[int(r["cards"][i])] in DOUBLE_NAMES for i in browns),
            "red_bought": min(features[i, PAY_LEFT] + features[i, PAY_RIGHT] for i in reds) > 0,
        }


def brown_offer(r):
    """(offer, y5 took a brown, bot took a brown) for an Age I decision with a double or a first single brown, else None."""
    browns = [i for i, (c, k) in enumerate(zip(r["cards"], r["kinds"])) if k == "build" and COLOUR[int(c)] == "brown"]
    if not browns:
        return None
    if any(NAME[int(r["cards"][i])] in DOUBLE_NAMES for i in browns):
        offer = "double"
    elif r["me"]["colours"]["brown"] == 0:
        offer = "first single"
    else:
        return None
    return offer, r["y5"] in browns, r["bot"] in browns


def splits(r):
    owned = ("no brown yet", "one brown", "two+ browns")[r["owned"]]
    offer = "double on offer" if r["double"] else "single only"
    yield f"owned.{owned}.{offer}"
    yield f"owned.{owned}"
    yield "red.bought" if r["red_bought"] else "red.free"
    if not r["red_bought"] and not r["double"] and r["owned"] >= 1:
        yield "rest"  # no rule fires: a single brown, a free red, a brown already built


if __name__ == "__main__":
    main()
