"""Reports on the collect.py pickles: double pairs, sides, opponents, playstyle clusters."""
from paths import DATA, read_records
import sys
from collections import Counter

import numpy as np

T = DATA
BOARDS = ("Alexandria", "Babylon", "Ephesos", "Gizah", "Halikarnassos", "Olympia", "Rhodos")
DOUBLES = {"Timber Yard", "Clay Pit", "Excavation", "Forest Cave", "Tree Farm", "Mine"}
COLOURS = ("blue", "green", "red", "yellow", "brown", "grey", "purple")


def load(n, sides, opp):
    return read_records(f"{T}/c-{n}-{sides}-{opp}.pkl.gz")


def lane(s):
    g, r = s["colours"]["green"], s["colours"]["red"]
    if g >= 4:
        return "science"
    if r >= 2:
        return "military"
    return "neither"


def dbl(s):
    return sum(c in DOUBLES for c in s["built"])


def rel(seats):
    return np.mean([s["rank"] == 1 for s in seats]) * seats[0]["n"] if seats else float("nan")


def pts(seats):
    return np.mean([s["total"] for s in seats]) if seats else float("nan")


def tables(S):
    out = {}
    for s in S:
        out.setdefault(s["deal"], [None] * s["n"])[s["seat"]] = s
    return out


def double_pairs():
    print("## Adjacent seats that both hold a double (Day self-play)")
    for n in range(3, 8):
        T_ = tables(load(n, "day", "self"))
        both, one, war_both, war_one = Counter(), Counter(), [], []
        for t in T_.values():
            for p in range(n):
                a, b = t[p], t[(p + 1) % n]
                if n == 3 and p == 2:
                    pass  # at 3p all three pairs are adjacent; keep them all
                da, db = dbl(a) > 0, dbl(b) > 0
                key = tuple(sorted((lane(a), lane(b))))
                if da and db:
                    both[key] += 1
                    war_both.append(a["colours"]["red"] + b["colours"]["red"])
                elif da != db:
                    holder = a if da else b
                    one[(lane(holder), lane(b if da else a))] += 1
                    war_one.append(a["colours"]["red"] + b["colours"]["red"])
        tb, to = sum(both.values()), sum(one.values())
        print(f"{n}p  both hold a double: {tb} pairs, reds in pair {np.mean(war_both):.1f}")
        for k, v in both.most_common():
            print(f"     {k[0]:>8} + {k[1]:<8} {v / tb:4.0%}")
        print(f"    one holds a double: {to} pairs, reds in pair {np.mean(war_one):.1f}; holder lane + other lane:")
        for k, v in one.most_common(5):
            print(f"     holder {k[0]:>8}, other {k[1]:<8} {v / to:4.0%}")


def sides():
    print("\n## Day vs Night, random sides (one draw per board): rel win, points, mil, sci, wonder")
    for n in range(3, 8):
        S = load(n, "random", "self")
        print(f"{n}p")
        for b, name in enumerate(BOARDS):
            cells = []
            for side, label in ((0, "Day"), (1, "Night")):
                g = [s for s in S if s["wonder"] == b * 2 + side]
                m = lambda c: np.mean([s["points"][c] for s in g])
                cells.append(f"{label} n={len(g):4} rel {rel(g):.2f} pts {pts(g):4.1f} mil {m('military'):4.1f} sci {m('science'):4.1f} won {m('wonder'):4.1f}")
            print(f"  {name:<14}" + " | ".join(cells))
        for side, label in ((0, "Day"), (1, "Night")):
            g = [s for s in S if s["wonder"] % 2 == side]
            print(f"  all {label}: rel {rel(g):.2f}, pts {pts(g):.1f}")
    print("\n## Pure Day vs pure Night tables: points, lanes, stages")
    for n in range(3, 8):
        for side in ("day", "night"):
            S = load(n, side, "self")
            L = Counter(lane(s) for s in S)
            print(f"  {n}p {side:<5} pts {pts(S):.1f}, stages {np.mean([s['stages'] for s in S]):.2f}, "
                  + ", ".join(f"{k} {L[k] / len(S):.0%}" for k in ("science", "military", "neither")))


def opponents():
    print("\n## y5 against other opponents (y5 one rotating seat; self = y5 everywhere)")
    for n in (3, 5, 7):
        print(f"{n}p")
        base = {(s["deal"], s["seat"]): s for s in load(n, "day", "self") if s["seat"] == s["deal"] % n}
        for opp in ("self", "champion", "tuned", "heuristic", "greedy"):
            S = [s for s in load(n, "day", opp) if s["y5"]] if opp != "self" else list(base.values())
            L = Counter(lane(s) for s in S)
            d = [s for s in S if dbl(s) > 0]
            nd = [s for s in S if dbl(s) == 0]
            line = (f"  {opp:<10} rel {rel(S):.2f} pts {pts(S):4.1f} | science {L['science'] / len(S):3.0%} military {L['military'] / len(S):3.0%} "
                    f"neither {L['neither'] / len(S):3.0%} | reds {np.mean([s['colours']['red'] for s in S]):.2f} greens {np.mean([s['colours']['green'] for s in S]):.2f} "
                    f"stages {np.mean([s['stages'] for s in S]):.2f} coins {np.mean([s['coins'] for s in S]):4.1f} | "
                    f"double->military {np.mean([lane(s) == 'military' for s in d]):.0%}, none->science {np.mean([lane(s) == 'science' for s in nd]):.0%}")
            if opp != "self":
                pair = [(base[s["deal"], s["seat"]], s) for s in S if (s["deal"], s["seat"]) in base]
                same = np.mean([lane(a) == lane(b) for a, b in pair])
                pa = Counter(lane(a) for a, _ in pair)
                pb = Counter(lane(b) for _, b in pair)
                chance = sum(pa[k] * pb[k] for k in pa) / len(pair) ** 2
                a1 = np.mean([[x[2] for x in a["picks"] if x[0] == "I"] == [x[2] for x in b["picks"] if x[0] == "I"] for a, b in pair])
                line += f" | same lane as self-play {same:.0%} (chance {chance:.0%}), same Age I picks {a1:.0%}"
                # Opponent lanes: how many science seats the opponents field.
                opp_seats = [s for s in load(n, "day", opp) if not s["y5"]]
                OL = Counter(lane(s) for s in opp_seats)
                line += f" | opponents: science {OL['science'] / len(opp_seats):.0%} military {OL['military'] / len(opp_seats):.0%}"
            print(line)


def kmeans(X, k, seed, iterations_max=100):
    rng = np.random.default_rng(seed)
    centres = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iterations_max):
        labels = np.argmin(((X[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        new = np.array([X[labels == j].mean(0) if (labels == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    inertia = ((X - centres[labels]) ** 2).sum()
    return labels, centres, inertia


def clusters(k):
    print(f"\n## Playstyle clusters, k={k} (Day self-play, all counts, standardised card colours + stages)")
    S = [s for n in range(3, 8) for s in load(n, "day", "self")]
    X = np.array([[s["colours"][c] for c in COLOURS] + [s["stages"]] for s in S], dtype=float)
    Z = (X - X.mean(0)) / X.std(0)
    best = min((kmeans(Z, k, seed) for seed in range(8)), key=lambda r: r[2])
    labels = best[0]
    print("  share  rel  pts | " + " ".join(f"{c[:5]:>6}" for c in COLOURS) + " stages | points: civ mil sci com gld won tre | top boards | doubles | Age I first pick")
    for j in np.argsort([-np.sum(labels == j) for j in range(k)]):
        g = [s for s, l in zip(S, labels) if l == j]
        relv = np.mean([(s["rank"] == 1) * s["n"] for s in g])
        cols = " ".join(f"{np.mean([s['colours'][c] for s in g]):6.2f}" for c in COLOURS)
        P = lambda c: np.mean([s["points"][c] for s in g])
        boards = Counter(BOARDS[s["wonder"] // 2] for s in g)
        top = ", ".join(f"{b[:4]} {v / len(g):.0%}" for b, v in boards.most_common(3))
        first = Counter(s["picks"][0][3] or s["picks"][0][1] for s in g).most_common(2)
        print(f"  {len(g) / len(S):4.0%} {relv:.2f} {pts(g):4.1f} | {cols} {np.mean([s['stages'] for s in g]):6.2f} | "
              f"{P('civilian'):4.1f} {P('military'):4.1f} {P('science'):4.1f} {P('commercial'):4.1f} {P('guild'):4.1f} {P('wonder'):4.1f} {P('treasury'):4.1f} | {top} | "
              f"{np.mean([dbl(s) for s in g]):.2f} | " + ", ".join(f"{c} {v / len(g):.0%}" for c, v in first))
    return S, labels


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "pairs":
        double_pairs()
    elif what == "sides":
        sides()
    elif what == "opponents":
        opponents()
    elif what == "clusters":
        for k in map(int, sys.argv[2:]):
            clusters(k)
