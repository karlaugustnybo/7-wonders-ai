"""Fully mixed tables (collect_mixed2.py): the field, and y5 against it. usage: rep_mixed2.py FILE...

Saves per count (wins = share of firsts): mixed2.agent.{agent}.wins / points, mixed2.y5.wins / points,
mixed2.y5.{style}.share / wins / points / military, mixed2.nb.{agent}.wins / points / science / military (y5 with
that agent on at least one side), mixed2.nbstyle.{A + B}.wins / points / science / share and
mixed2.side.{right|left}.{style}.wins / points.
"""
from paths import read_records
import sys
from collections import Counter, defaultdict

import numpy as np
from facts import Facts

STYLES = ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")


def style(c):
    if c["green"] >= 4:
        return "Scientist"
    if c["purple"] >= 2:
        return "Guild builder"
    if c["blue"] >= c["yellow"]:
        return "Civic soldier"
    return "Merchant soldier"


def summary(seats, n):
    """seats: list of (rank, score, colours, breakdown)."""
    if not seats:
        return "-"
    return f"n={len(seats)} wins {wins(seats):.0%} pts {points(seats):.1f}"


def wins(seats):
    return float(np.mean([s[0] == 1 for s in seats]))


def points(seats):
    return float(np.mean([s[1] for s in seats]))


def add(facts, key, seats, n):
    facts.add(f"{key}.wins", wins(seats), n)
    facts.add(f"{key}.points", points(seats), n)


def main():
    facts = Facts("mixed2")
    for path in sys.argv[1:]:
        report(path, read_records(path), facts)
    facts.save()


def report(path, rows, facts):
    n = rows[0]["n"]
    print(f"######## {path}: {n}p, {len(rows)} tables")
    by_agent = defaultdict(list)
    y5 = []
    y5_by_nb = defaultdict(list)
    y5_by_nb_style = defaultdict(list)
    y5_by_side = defaultdict(list)
    for r in rows:
        for p, a in enumerate(r["agents"]):
            seat = (r["ranks"][p], r["scores"][p], r["colours"][p], r["breakdowns"][p])
            if a == "y5*":
                y5.append(seat)
                left, right = r["agents"][(p + 1) % n], r["agents"][(p - 1) % n]  # right passes to me in Ages I/III
                for nb in {left, right}:
                    y5_by_nb[nb].append(seat)
                kinds = sorted(style(r["colours"][q]) for q in {(p + 1) % n, (p - 1) % n})
                y5_by_nb_style[" + ".join(kinds)].append(seat)
                y5_by_side[("right", style(r["colours"][(p - 1) % n]))].append(seat)
                y5_by_side[("left", style(r["colours"][(p + 1) % n]))].append(seat)
            else:
                by_agent[a].append(seat)
    print("== the field: each agent's result and what it builds (green/red/blue/yellow/purple per seat; style shares S/G/C/M)")
    for a, seats in sorted(by_agent.items(), key=lambda kv: -points(kv[1])):
        add(facts, f"agent.{a}", seats, n)
        cols = " ".join(f"{np.mean([s[2][c] for s in seats]):.1f}" for c in ("green", "red", "blue", "yellow", "purple"))
        st = Counter(style(s[2]) for s in seats)
        print(f"  {a:14} {summary(seats, n)}  cards {cols}  styles " + "/".join(f"{st[x] / len(seats):.0%}" for x in STYLES))
    add(facts, "y5", y5, n)
    st = Counter(style(s[2]) for s in y5)
    print(f"== y5: {summary(y5, n)}  styles " + ", ".join(f"{x} {st[x] / len(y5):.0%}" for x in STYLES))
    for x in STYLES:
        g = [s for s in y5 if style(s[2]) == x]
        military = float(np.mean([s[3]["military"] for s in g]))
        add(facts, f"y5.{x}", g, n)
        facts.add(f"y5.{x}.share", len(g) / len(y5), n)
        facts.add(f"y5.{x}.military", military, n)
        print(f"    y5 as {x:16} {summary(g, n)}  military {military:.1f}")
    print("== y5 by one neighbour's agent (wins, points, science share, military points)")
    for a, seats in sorted(y5_by_nb.items(), key=lambda kv: wins(kv[1])):
        sci = float(np.mean([s[2]["green"] >= 4 for s in seats]))
        military = float(np.mean([s[3]["military"] for s in seats]))
        add(facts, f"nb.{a}", seats, n)
        facts.add(f"nb.{a}.science", sci, n)
        facts.add(f"nb.{a}.military", military, n)
        print(f"  {a:14} {summary(seats, n)} science {sci:.0%} military {military:+.1f}")
    print("== y5 by its two neighbours' final styles")
    for k, seats in sorted(y5_by_nb_style.items(), key=lambda kv: -len(kv[1])):
        sci = float(np.mean([s[2]["green"] >= 4 for s in seats]))
        add(facts, f"nbstyle.{k}", seats, n)
        facts.add(f"nbstyle.{k}.science", sci, n)
        facts.add(f"nbstyle.{k}.share", len(seats) / len(y5), n)
        print(f"  {k:36} {summary(seats, n)} y5 science {sci:.0%}")
    print("== y5 by the style of the neighbour on each side")
    for x in STYLES:
        for side in ("right", "left"):
            add(facts, f"side.{side}.{x}", y5_by_side[(side, x)], n)
        print(f"  {x:16} right: {summary(y5_by_side[('right', x)], n)}   left: {summary(y5_by_side[('left', x)], n)}")


if __name__ == "__main__":
    main()
