"""y5 at mixed tables: its style and points by who its two neighbours are. usage: rep_mixed.py TAG... (reads mixed-TAG.pkl.gz, e.g. 5 or r5)

Saves mixed.{tag}.{group}.wins / points / military / science (science = share of y5's seats that are scientists),
where group is "all", "pair.A + B" (60+ tables) or "style.STYLE", and mixed.{tag}.field.{agent}.points / science.
"""
from paths import DATA, read_records
import sys
from collections import Counter, defaultdict

import numpy as np
from facts import Facts

STYLES = ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")
STRONG = {"y5", "champion"}


def style(c):
    if c["green"] >= 4:
        return "Scientist"
    if c["purple"] >= 2:
        return "Guild builder"
    if c["blue"] >= c["yellow"]:
        return "Civic soldier"
    return "Merchant soldier"


def kind(agent):
    return "strong" if agent in STRONG else agent


def line(rows, n, facts, key):
    win = np.mean([r["ranks"][r["seat"]] == 1 for r in rows])
    pts = np.mean([r["scores"][r["seat"]] for r in rows])
    st = Counter(style(r["colours"][r["seat"]]) for r in rows)
    mil = np.mean([r["breakdowns"][r["seat"]]["military"] for r in rows])
    sci = np.mean([r["breakdowns"][r["seat"]]["science"] for r in rows])
    facts.add(f"{key}.wins", win)
    facts.add(f"{key}.points", pts)
    facts.add(f"{key}.military", mil)
    facts.add(f"{key}.science", st["Scientist"] / len(rows))
    return f"n={len(rows):4d} wins {win:.0%} {pts:5.1f} pts (mil {mil:+4.1f}, sci {sci:4.1f}) | " + ", ".join(f"{s} {st[s] / len(rows):.0%}" for s in STYLES)


def main():
    facts = Facts("mixed")
    for tag in sys.argv[1:]:
        report(tag, read_records(f"{DATA}/mixed-{tag}.pkl.gz"), facts)
    facts.save()


def report(tag, R, facts):
    n = R[0]["n"]
    print(f"== {n}p mixed tables [{tag}] (field: tuned, heuristic, greedy, champion, y5), y5 seat")
    print("  all              " + line(R, n, facts, f"{tag}.all"))
    groups = defaultdict(list)
    for r in R:
        s = r["seat"]
        pair = tuple(sorted((kind(r["agents"][(s - 1) % n]), kind(r["agents"][(s + 1) % n]))))
        groups[pair].append(r)
    for pair, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(rows) >= 60:
            print(f"  {' + '.join(pair):26s} " + line(rows, n, facts, f"{tag}.pair.{' + '.join(pair)}"))
    by_style = defaultdict(list)
    for r in R:
        by_style[style(r["colours"][r["seat"]])].append(r)
    for s in STYLES:
        print(f"  y5 as {s:16s} " + line(by_style[s], n, facts, f"{tag}.style.{s}"))
    agents = defaultdict(list)
    for r in R:
        for p, a in enumerate(r["agents"]):
            if a != "y5*":
                agents[a].append((r["scores"][p], style(r["colours"][p]), r["colours"][p]["green"] >= 4))
    for a, v in agents.items():
        facts.add(f"{tag}.field.{a}.points", np.mean([x[0] for x in v]))
        facts.add(f"{tag}.field.{a}.science", np.mean([x[2] for x in v]))
    print("  the field: " + "; ".join(f"{a} {np.mean([x[0] for x in v]):.1f} pts, sci {np.mean([x[2] for x in v]):.0%}" for a, v in agents.items()))


if __name__ == "__main__":
    main()
