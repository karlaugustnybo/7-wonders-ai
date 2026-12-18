"""Where y5's points come from in self-play and against weaker fields (collect.py data). usage: rep_fields.py

Saves per count (3, 5, 7) and field: fields.{opp}.{category} (y5's points per seat by source; commercial
includes the guilds that count cards), fields.{opp}.total, fields.{opp}.field (the field's own mean total),
fields.{opp}.field_military and fields.{opp}.margin (y5 minus the best other seat at its table).
"""
import os

import numpy as np

import analyze as A
from facts import Facts

KEYS = ("military", "treasury", "wonder", "civilian", "science", "commercial")
OPPONENTS = ("self", "champion", "tuned", "heuristic", "greedy")


def main():
    facts = Facts("fields")
    for n in (3, 5, 7):
        print(f"== {n}p   (points per seat: " + ", ".join(KEYS) + ", total; then the field's own mean total and its military)")
        for opp in OPPONENTS:
            if os.path.exists(f"{A.T}/c-{n}-day-{opp}.pkl.gz"):
                report(facts, opp, A.load(n, "day", opp), n)
    facts.save()


def report(facts, opp, S, n):
    mine = S if opp == "self" else [s for s in S if s.get("y5")]
    field = S if opp == "self" else [s for s in S if not s.get("y5")]
    parts = {k: float(np.mean([s["points"][k] for s in mine])) for k in KEYS}
    margin = float(np.mean([s["total"] - max(x["total"] for x in t if x is not s)
                            for t in A.tables(S).values() for s in t if (s.get("y5") or opp == "self")]))
    military = float(np.mean([s["points"]["military"] for s in field]))
    for k, v in parts.items():
        facts.add(f"{opp}.{k}", v, n)
    facts.add(f"{opp}.total", A.pts(mine), n)
    facts.add(f"{opp}.field", A.pts(field), n)
    facts.add(f"{opp}.field_military", military, n)
    facts.add(f"{opp}.margin", margin, n)
    cells = " ".join(f"{v:5.1f}" for v in parts.values())
    print(f"  {opp:9s} y5: {cells} = {A.pts(mine):5.1f} | field {A.pts(field):5.1f}, military {military:+5.1f} | y5 margin over best other {margin:+5.1f}")


if __name__ == "__main__":
    main()
