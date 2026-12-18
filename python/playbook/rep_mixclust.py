"""Playstyle clusters at the fully mixed tables (mix2-N.pkl.gz): what each agent plays, and whether style or agent wins.

usage: rep_mixclust.py [K]
Clusters every seat's final tableau (colour counts + stages) with k-means, then reports
each cluster's results, each agent's spread over clusters, and y5's result by cluster.
"""
from paths import DATA, read_records
import sys
from collections import Counter, defaultdict

import numpy as np
from analyze import kmeans
from facts import Facts

COLOURS = ("brown", "grey", "blue", "green", "red", "yellow", "purple")
COUNTS = (3, 5, 7)
MIN_SEATS = 100


def seats():
    out = []
    for n in COUNTS:
        for row in read_records(DATA / f"mix2-{n}.pkl.gz"):
            for p, agent in enumerate(row["agents"]):
                out.append({
                    "n": n, "agent": "y5" if agent == "y5*" else agent, "probe": p == row["seat"],
                    "x": [row["colours"][p].get(c, 0) for c in COLOURS] + [row["stages"][p]],
                    "win": float(row["ranks"][p] == 1), "score": row["scores"][p],
                })
    return out


def signature(centre):
    """Name a cluster by the colours (and stages) it holds most above average, in standard deviations."""
    names = list(COLOURS) + ["stages"]
    top = np.argsort(-centre)[:2]
    return "+".join(names[i] for i in top if centre[i] > 0.3) or "balanced"


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    S = seats()
    X = np.array([s["x"] for s in S], float)
    Z = (X - X.mean(0)) / X.std(0)
    labels, centres, _ = min((kmeans(Z, k, seed) for seed in range(8)), key=lambda r: r[2])
    names = [signature(c) for c in centres]
    assert len(set(names)) == k, f"cluster names collide: {names}"
    facts = Facts("mixclust")
    even = lambda g: np.mean([1 / s["n"] for s in g])

    print(f"## {k} clusters over {len(S)} seats (3/5/7p mixed tables)")
    print(" cluster            share  wins  even  points | mean colours " + " ".join(c[:4] for c in COLOURS) + " stg")
    for j in np.argsort([-np.sum(labels == j) for j in range(k)]):
        g = [s for s, l in zip(S, labels) if l == j]
        mean = X[labels == j].mean(0)
        print(f" {names[j]:<18} {len(g) / len(S):5.0%} {np.mean([s['win'] for s in g]):5.0%} {even(g):5.0%} {np.mean([s['score'] for s in g]):6.1f} |"
              + "".join(f" {v:4.1f}" for v in mean))
        facts.add(f"cluster.{names[j]}.share", len(g) / len(S), len(g))
        facts.add(f"cluster.{names[j]}.wins", float(np.mean([s["win"] for s in g])), len(g))
        facts.add(f"cluster.{names[j]}.even", float(even(g)), len(g))
        facts.add(f"cluster.{names[j]}.points", float(np.mean([s["score"] for s in g])), len(g))

    by_agent = defaultdict(list)
    for s, l in zip(S, labels):
        by_agent[s["agent"]].append((s, l))
    print("\n## Each agent's clusters (top share = how fixed its style is)")
    print(" agent              seats  wins  even  points  top cluster          top  2nd cluster")
    rows = []
    for agent, g in by_agent.items():
        c = Counter(l for _, l in g).most_common()
        top = c[0][1] / len(g)
        second = f"{names[c[1][0]]} {c[1][1] / len(g):.0%}" if len(c) > 1 else "-"
        rows.append((top, agent, g, c, second))
        facts.add(f"agent.{agent}.top_share", top, len(g))
        facts.add(f"agent.{agent}.top", names[c[0][0]], len(g))
    for top, agent, g, c, second in sorted(rows, key=lambda r: -r[0]):
        ss = [s for s, _ in g]
        print(f" {agent:<18} {len(g):5d} {np.mean([s['win'] for s in ss]):5.0%} {even(ss):5.0%} {np.mean([s['score'] for s in ss]):6.1f}"
              f"  {names[c[0][0]]:<20} {top:4.0%}  {second}")

    print("\n## Same agent, different cluster: does the style or the agent win? (cells with 100+ seats)")
    for agent in ("y5", "champion", "ppo-v1", "r1-a", "s1b-td", "rollout", "tuned"):
        g = by_agent.get(agent, [])
        line = []
        for j in range(k):
            ss = [s for s, l in g if l == j]
            if len(ss) >= MIN_SEATS:
                w = np.mean([s["win"] for s in ss])
                line.append(f"{names[j]} {w:.0%}/{even(ss):.0%} {np.mean([s['score'] for s in ss]):.1f}")
                facts.add(f"within.{agent}.{names[j]}.wins", float(w), len(ss))
                facts.add(f"within.{agent}.{names[j]}.points", float(np.mean([s["score"] for s in ss])), len(ss))
        print(f" {agent:<10} " + "; ".join(line))

    print("\n## y5's result by how many neighbours share its cluster (per count, so the even share is fixed)")
    at = 0
    crowd = defaultdict(list)
    probes = []
    for n in COUNTS:
        for row in read_records(DATA / f"mix2-{n}.pkl.gz"):
            ls = labels[at:at + n]
            me = row["seat"]
            same = sum(ls[(me + d) % n] == ls[me] for d in (-1, 1))
            crowd[n, int(same)].append(S[at + me])
            probes.append({"n": n, "board": row["wonder"][me] // 2, "night": row["wonder"][me] % 2, "own": ls[me],
                           "neighbours": frozenset(ls[(me + d) % n] for d in (-1, 1))})
            at += n
    assert at == len(S), "seats were appended table by table in COUNTS order"
    for (n, c), g in sorted(crowd.items()):
        w, pts = float(np.mean([s["win"] for s in g])), float(np.mean([s["score"] for s in g]))
        print(f" {n}p, {c} neighbours in y5's cluster: {len(g):5d} seats, wins {w:.0%} (even {1 / n:.0%}), {pts:.1f} points")
        facts.add(f"crowd.{c}.wins", w, n)
        facts.add(f"crowd.{c}.points", pts, n)
        facts.add(f"crowd.{c}.seats", len(g), n)
    switches(probes, names, facts)
    facts.save()


BOARDS = ("Alexandria", "Babylon", "Ephesos", "Gizah", "Halikarnassos", "Olympia", "Rhodos")  # wonder id // 2


def switches(probes, names, facts):
    """When y5 lands in which cluster: its board, and the clusters its neighbours end in."""
    k = len(names)
    own = np.array([p["own"] for p in probes])
    print(f"\n## When y5 changes cluster ({len(probes)} y5 seats)")
    print(" cluster            y5 share | with a neighbour in it | without")
    for j in range(k):
        has = np.array([j in p["neighbours"] for p in probes])
        with_, without = float(np.mean(own[has] == j)), float(np.mean(own[~has] == j))
        print(f" {names[j]:<18} {np.mean(own == j):8.0%} | {with_:22.0%} | {without:7.0%}  (n={has.sum()})")
        facts.add(f"avoid.{names[j]}.with", with_, int(has.sum()))
        facts.add(f"avoid.{names[j]}.without", without, int((~has).sum()))
    print("\n board          " + " ".join(f"{names[j][:13]:>13}" for j in range(k)))
    for b, board in enumerate(BOARDS):
        g = own[[p["board"] == b for p in probes]]
        print(f" {board:<14} " + " ".join(f"{np.mean(g == j):13.0%}" for j in range(k)))
        for j in range(k):
            facts.add(f"board.{board}.{names[j]}", float(np.mean(g == j)), len(g))
    # How much of y5's cluster each thing predicts: the most common cluster per group, fitted on even
    # tables and scored on odd ones, so a group seen once can't predict itself.
    keys = {"nothing": lambda p: 0, "count": lambda p: p["n"], "board": lambda p: (p["board"], p["night"]),
            "board and count": lambda p: (p["board"], p["night"], p["n"]),
            "board, count and neighbours": lambda p: (p["board"], p["night"], p["n"], p["neighbours"])}
    print()
    for label, key in keys.items():
        counts = defaultdict(Counter)
        for p in probes[0::2]:
            counts[key(p)][p["own"]] += 1
        fallback = Counter(p["own"] for p in probes[0::2]).most_common(1)[0][0]
        hits = [((counts[key(p)].most_common(1)[0][0] if counts[key(p)] else fallback) == p["own"]) for p in probes[1::2]]
        print(f" predicted from {label:<28} {np.mean(hits):.0%}")
        facts.add(f"predict.{label}", float(np.mean(hits)), len(hits))


if __name__ == "__main__":
    main()
