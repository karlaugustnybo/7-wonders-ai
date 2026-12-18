"""Military, science, wonders, economy and neighbours. usage: rep_parts.py N [N...]

Prints the report and saves the numbers the guide quotes as facts "parts.*" (facts.py).
"""
import sys
from collections import Counter, defaultdict

import numpy as np

import facts
import pb

F = facts.Facts("parts")
GAPS = ((-99, -3, "≤-3"), (-2, -1, "-2..-1"), (0, 0, "0"), (1, 2, "+1..2"), (3, 99, "≥+3"))


def military(S, n):
    print("\n## Military")
    for ln in ("military", "science", "neither"):
        g = [s for s in S if pb.lane(s) == ln]
        sh = [np.mean([pb.state_after(s, a)[0]["shields"] for s in g]) for a in pb.AGES]
        print(f"  {ln}: shields after Age I/II/III {sh[0]:.1f} / {sh[1]:.1f} / {sh[2]:.1f}; military points {np.mean([s['points']['military'] for s in g]):+.1f}")
        for age, x in zip(pb.AGES, sh):
            F.add(f"{ln}.shields.{age}", x, n)
        F.add(f"{ln}.military_points", np.mean([s["points"]["military"] for s in g]), n)
    T = pb.tables(S)
    # War results per age for the military lane: win/tie/loss per conflict and margin.
    res = defaultdict(Counter)
    margins = defaultdict(list)
    for s in S:
        if pb.lane(s) != "military":
            continue
        t = T[s["deal"]]
        for age in pb.AGES:
            me = pb.state_after(s, age)[0]["shields"]
            for q in pb.neighbours(t, s):
                other = pb.state_after(q, age)[0]["shields"]
                res[age]["win" if me > other else "tie" if me == other else "loss"] += 1
                if me > other:
                    margins[age].append(me - other)
    for age in pb.AGES:
        tot = sum(res[age].values())
        m = np.array(margins[age])
        print(f"  soldiers' conflicts in Age {age}: win {res[age]['win'] / tot:.0%}, tie {res[age]['tie'] / tot:.0%}, loss {res[age]['loss'] / tot:.0%}; wins by 1: {np.mean(m == 1):.0%}, by 3+: {np.mean(m >= 3):.0%}")
        for k in ("win", "tie", "loss"):
            F.add(f"war.{age}.{k}", res[age][k] / tot, n)
        F.add(f"war.{age}.by3", np.mean(m >= 3), n)
    # Reaction: probability of building a red when one is buildable, by shield gap to the stronger neighbour.
    print("  P(build red | a red is buildable), by shields minus stronger neighbour, soldiers / scientists:")
    for age in pb.AGES:
        cells = []
        for lo, hi, label in GAPS:
            row = []
            for ln in ("military", "science"):
                hits = tries = 0
                for s in S:
                    if pb.lane(s) != ln:
                        continue
                    for d in s["decisions"]:
                        if d["age"] != age:
                            continue
                        if not any(pb.COLOUR[c] == "red" for c in d["builds"]):
                            continue
                        gap = d["me"]["shields"] - max(d["left"]["shields"], d["right"]["shields"])
                        if lo <= gap <= hi:
                            tries += 1
                            hits += d["kind"] == "build" and pb.COLOUR[d["card"]] == "red"
                row.append(f"{hits / tries:.0%}" if tries >= 30 else "-")
                F.add(f"red.{age}.{label}.{ln}", hits / tries if tries >= 30 else None, n)
            cells.append(f"{label}: {row[0]}/{row[1]}")
        print(f"    Age {age}: " + ", ".join(cells))


def science(S, n):
    print("\n## Science (seats with 4+ greens)")
    g = [s for s in S if pb.lane(s) == "science"]
    greens = [np.mean([pb.colour_count(pb.state_after(s, a)[0], "green") for s in g]) for a in pb.AGES]
    print(f"  greens after Age I/II/III: {greens[0]:.1f} / {greens[1]:.1f} / {greens[2]:.1f}")
    for age, x in zip(pb.AGES, greens):
        F.add(f"science.greens.{age}", x, n)
    first = Counter()
    for s in g:
        for d in s["decisions"]:
            if d["kind"] == "build" and pb.COLOUR[d["card"]] == "green":
                first[(d["age"], d["turn"])] += 1
                break
    F.add("science.first_green_by_pick3", sum(first[("I", t)] for t in (1, 2, 3)) / len(g), n)
    print("  first green at: " + ", ".join(f"Age {a} pick {t} {v / len(g):.0%}" for (a, t), v in sorted(first.items(), key=lambda x: (pb.AGES.index(x[0][0]), x[0][1])) if v / len(g) >= 0.03))
    shapes = Counter()
    sets = []
    for s in g:
        sc = sorted(s["final"]["science"], reverse=True)
        shapes[tuple(sc)] += 1
        sets.append(min(sc))
    print("  symbol shapes: " + ", ".join(f"{k} {v / len(g):.0%}" for k, v in shapes.most_common(8)))
    F.add("science.shapes_top2", [list(k) for k, _ in shapes.most_common(2)], n)
    F.add("science.sets", np.mean(sets), n)
    F.add("science.points", np.mean([s["points"]["science"] for s in g]), n)
    F.add("science.points_winners", np.mean([s["points"]["science"] for s in g if s["rank"] == 1]), n)
    for label, lo, hi in (("4-6", 4, 6), ("8+", 8, 99)):
        gk = [s for s in g if lo <= pb.colour_count(s["final"], "green") <= hi]
        F.add(f"science.greens{label}.wins", pb.wins(gk), n)
        F.add(f"science.greens{label}.points", pb.pts(gk), n)
        F.add(f"science.greens{label}.share", len(gk) / len(g), n)
    print(f"  complete sets {np.mean(sets):.2f}; science points {np.mean([s['points']['science'] for s in g]):.1f}; science points of winners {np.mean([s['points']['science'] for s in g if s['rank'] == 1]):.1f}")
    for k in (4, 5, 6, 7, 8):
        gk = [s for s in g if pb.colour_count(s["final"], "green") == k] if k < 8 else [s for s in g if pb.colour_count(s["final"], "green") >= 8]
        if gk:
            print(f"    {k}{'+' if k == 8 else ''} greens: {len(gk) / len(g):.0%}, rel {pb.rel(gk):.2f}, {pb.pts(gk):.1f} pts, science {np.mean([s['points']['science'] for s in gk]):.1f}")
    grey = np.mean([pb.colour_count(pb.state_after(s, "I")[0], "grey") for s in g])
    F.add("science.greys_after_I", grey, n)
    F.add("others.greys_after_I", np.mean([pb.colour_count(pb.state_after(s, "I")[0], "grey") for s in S if pb.lane(s) != "science"]), n)
    print(f"  greys after Age I: scientists {grey:.1f}, others {np.mean([pb.colour_count(pb.state_after(s, 'I')[0], 'grey') for s in S if pb.lane(s) != 'science']):.1f}")
    # Commitment: greens after Age I vs final lane.
    for k in (0, 1, 2, 3):
        gk = [s for s in S if (pb.colour_count(pb.state_after(s, "I")[0], "green") >= 3 if k == 3 else pb.colour_count(pb.state_after(s, "I")[0], "green") == k)]
        if gk:
            print(f"    {k}{'+' if k == 3 else ''} greens after Age I: {len(gk) / len(S):.0%} of seats, end as scientist {np.mean([pb.lane(s) == 'science' for s in gk]):.0%}, rel {pb.rel(gk):.2f}")
            F.add(f"greens_after_I.{k}.share", len(gk) / len(S), n)
            F.add(f"greens_after_I.{k}.ends_scientist", np.mean([pb.lane(s) == "science" for s in gk]), n)
            F.add(f"greens_after_I.{k}.wins", pb.wins(gk), n)
            F.add(f"greens_after_I.{k}.wins_scientist", pb.wins([s for s in gk if pb.lane(s) == "science"]), n)
            F.add(f"greens_after_I.{k}.wins_other", pb.wins([s for s in gk if pb.lane(s) != "science"]), n)


def wonders(S, n):
    print("\n## Wonder stages by board: per age, stage on the last pick of an age, final stages, wonder points")
    for b in pb.BOARDS:
        g = [s for s in S if pb.board(s) == b]
        per = []
        for a in pb.AGES:
            per.append(np.mean([sum(d["kind"] == "wonder" for d in s["decisions"] if d["age"] == a) for s in g]))
        last = np.mean([[d for d in s["decisions"] if d["age"] == a][-1]["kind"] == "wonder" for s in g for a in pb.AGES])
        full = np.mean([s["final"]["stages"] == 3 for s in g])
        for a, x in zip(pb.AGES, per):
            F.add(f"stages.{b}.{a}", x, n)
        F.add(f"stages.{b}.all3", full, n)
        F.add(f"stages.{b}.wonder_points", np.mean([s["points"]["wonder"] for s in g]), n)
        print(f"  {b:<14} Age I/II/III {per[0]:.2f} / {per[1]:.2f} / {per[2]:.2f}; final {np.mean([s['final']['stages'] for s in g]):.2f} (all 3: {full:.0%}); last-pick stage {last:.0%}; wonder points {np.mean([s['points']['wonder'] for s in g]):.1f}")


def economy(S, n):
    print("\n## Economy")
    for st in pb.STYLE_NAMES:
        g = [s for s in S if s["style"] == st]
        coins = [np.mean([pb.state_after(s, a)[0]["coins"] for s in g]) for a in pb.AGES]
        for a, x in zip(pb.AGES, coins):
            F.add(f"coins.{st}.{a}", x, n)
        print(f"  {st}: coins after Age I/II/III {coins[0]:.1f} / {coins[1]:.1f} / {coins[2]:.1f}")
    paid = Counter()
    for s in S:
        for d in s["decisions"]:
            paid[d["age"], "left"] += d["paid_left"]
            paid[d["age"], "right"] += d["paid_right"]
    for a in pb.AGES:
        F.add(f"paid.{a}.per_neighbour", (paid[a, "left"] + paid[a, "right"]) / 2 / len(S), n)
        F.add(f"paid.{a}.left", paid[a, "left"] / len(S), n)
        F.add(f"paid.{a}.right", paid[a, "right"] / len(S), n)
    print("  paid to neighbours per seat, left/right: " + ", ".join(f"Age {a} {paid[a, 'left'] / len(S):.1f}/{paid[a, 'right'] / len(S):.1f}" for a in pb.AGES))
    tp = Counter()
    for s in S:
        names = {pb.NAME[c] for c in pb.state_after(s, "I")[0]["built"]}
        tp["either"] += bool(names & {"East Trading Post", "West Trading Post"})
        tp["marketplace"] += "Marketplace" in names
    F.add("trading_post_age_I", tp["either"] / len(S), n)
    print(f"  trading post by end of Age I {tp['either'] / len(S):.0%}, marketplace {tp['marketplace'] / len(S):.0%}")
    # Coins kept: when coins >= 8 in Age III, what happens.
    for lo in (0, 6, 10):
        g = [s for s in S if pb.state_after(s, "II")[0]["coins"] >= lo]
        print(f"  coins after Age II ≥{lo}: {len(g) / len(S):.0%} of seats, rel {pb.rel(g):.2f}")
        F.add(f"coins_after_II_atleast{lo}.wins", pb.wins(g), n)
        F.add(f"coins_after_II_atleast{lo}.share", len(g) / len(S), n)
    disc = Counter()
    for s in S:
        for d in s["decisions"]:
            if d["kind"] == "discard":
                disc[d["age"], "last" if len(d["hand"]) == 2 else "early"] += 1
    print("  discards per seat: " + ", ".join(f"Age {a} {disc[a, 'early'] / len(S):.2f} early + {disc[a, 'last'] / len(S):.2f} on the last pick" for a in pb.AGES))


def neighbours(S, n):
    print("\n## Neighbours: my style given my neighbours' styles (share, rel)")
    T = pb.tables(S)
    key = defaultdict(list)
    for s in S:
        l, r = pb.neighbours(T[s["deal"]], s)
        sci = sum(x["style"] == "Scientist" for x in (l, r))
        key[sci].append(s)
    for k in (0, 1, 2):
        g = key[k]
        if not g:
            continue
        c = Counter(s["style"] for s in g)
        for st in pb.STYLE_NAMES:
            gs = [s for s in g if s["style"] == st]
            F.add(f"sci_neighbours{k}.{st}.wins", pb.wins(gs) if len(gs) >= 25 else None, n)
            F.add(f"sci_neighbours{k}.{st}.share", len(gs) / len(g), n)
        print(f"  {k} scientist neighbours ({len(g) / len(S):.0%} of seats): " + ", ".join(f"{st} {c[st] / len(g):.0%} ({pb.rel([s for s in g if s['style'] == st]):.2f})" for st in pb.STYLE_NAMES))
    # Scientists per table and their win rate.
    per = Counter()
    rel_by = defaultdict(list)
    for t in T.values():
        k = sum(pb.lane(s) == "science" for s in t)
        per[k] += 1
        for s in t:
            if pb.lane(s) == "science":
                rel_by[k].append(s)
    for k, v in per.items():
        F.add(f"sci_per_table.{k}.share", v / len(T), n)
        F.add(f"sci_per_table.{k}.wins", pb.wins(rel_by[k]) if rel_by[k] else None, n)
    print("  scientists per table: " + ", ".join(f"{k}: {v / len(T):.0%} of tables (scientist rel {pb.rel(rel_by[k]):.2f})" for k, v in sorted(per.items()) if v / len(T) >= 0.01))


def main():
    for n in map(int, sys.argv[1:]):
        S = pb.load(n)
        for s, st in zip(S, pb.assign_styles(S)):
            s["style"] = st
        print(f"\n######## {n}p")
        military(S, n)
        science(S, n)
        wonders(S, n)
        economy(S, n)
        neighbours(S, n)
    F.save()


if __name__ == "__main__":
    main()
