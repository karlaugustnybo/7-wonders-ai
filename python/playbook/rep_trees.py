"""Decision trees: lane from the opening, style after Age I, and the pick itself.

usage: rep_trees.py N [N...]   (use 0 for all counts pooled)
"""
import sys

import numpy as np

import pb

LANES = ("science", "military", "neither")
PICKS = pb.COLOURS + ("stage", "discard")
NO_OPTION = 99


def board_features(s):
    b = pb.board(s)
    return [float(b == x) for x in pb.BOARDS]


def opening_rows(S):
    X, y = [], []
    for s in S:
        d = s["decisions"][0]
        hand = [pb.COLOUR[c] for c in d["hand"]]
        cheap = {c for c, (price, _, _) in d["builds"].items() if price == 0}
        row = board_features(s) + [
            sum(h == "brown" for h in hand), sum(h == "grey" for h in hand), sum(h == "green" for h in hand),
            sum(h == "red" for h in hand), float(any(c in pb.DOUBLE_IDS for c in d["hand"])),
            float(any(c in pb.DOUBLE_IDS for c in cheap)),
        ]
        X.append(row)
        y.append(LANES.index(pb.lane(s)))
    names = list(pb.BOARDS) + ["browns in first hand", "greys in first hand", "greens in first hand", "reds in first hand", "double in first hand", "double affordable now"]
    binary = [True] * 7 + [False] * 4 + [True, True]
    return np.array(X), np.array(y), names, binary


def age_rows(S, T, age):
    X, y = [], []
    for s in S:
        me, left, right = pb.state_after(s, age)
        nb = [x for x in (left, right) if x is not None]
        row = board_features(s) + [
            pb.doubles(me), *(pb.colour_count(me, c) for c in ("brown", "grey", "blue", "green", "red", "yellow")),
            me["coins"], me["shields"], me["stages"],
            sum(pb.doubles(x) > 0 for x in nb), sum(pb.colour_count(x, "green") for x in nb), sum(pb.colour_count(x, "red") for x in nb),
            me["shields"] - max(x["shields"] for x in nb),
        ]
        X.append(row)
        y.append(pb.STYLE_NAMES.index(s["style"]))
    names = list(pb.BOARDS) + ["doubles", "browns", "greys", "blues", "greens", "reds", "yellows", "coins", "shields", "stages",
                               "neighbours holding a double", "neighbours' greens", "neighbours' reds", "shields minus stronger neighbour"]
    binary = [True] * 7 + [False] * 14
    return np.array(X, float), np.array(y), names, binary


def pick_rows(S, ages):
    X, y = [], []
    for s in S:
        for d in s["decisions"]:
            if d["age"] not in ages:
                continue
            me, left, right = d["me"], d["left"], d["right"]
            cheapest = {c: NO_OPTION for c in pb.COLOURS}
            chain = 0.0
            for c, (price, _, reason) in d["builds"].items():
                col = pb.COLOUR[c]
                cheapest[col] = min(cheapest[col], price)
                chain += reason == "chain"
            row = [pb.AGES.index(d["age"]) + 1, d["turn"], pb.colour_count(me, "green"), pb.colour_count(me, "red"),
                   me["shields"] - max(left["shields"], right["shields"]), me["coins"], pb.doubles(me),
                   *(cheapest[c] for c in pb.COLOURS), chain, NO_OPTION if d["stage"] is None else d["stage"], s["n"]]
            X.append(row)
            if d["kind"] == "build":
                y.append(pb.COLOURS.index(pb.COLOUR[d["card"]]))
            else:
                y.append(PICKS.index("stage" if d["kind"] == "wonder" else "discard"))
    names = ["age", "turn", "own greens", "own reds", "shields minus stronger neighbour", "coins", "doubles",
             *(f"cheapest {c} price" for c in pb.COLOURS), "free chain builds in hand", "stage price", "players"]
    return np.array(X, float), np.array(y), names, [False] * len(names)


def outcome_for(S):
    def f(idx):
        g = [S[i] for i in idx]
        return f"wins {pb.wins(g):.0%}, {pb.pts(g):.1f} pts"
    return f


def show(title, X, y, names, binary, classes, depth, min_leaf, outcome=None):
    tree = pb.grow(X, y, len(classes), depth, min_leaf)
    base = np.bincount(y, minlength=len(classes)).max() / len(y)
    print(f"\n### {title}: accuracy {pb.accuracy(tree, X, y):.0%} (majority class {base:.0%}), n={len(y)}")
    print("\n".join(pb.render(tree, names, classes, outcome, X, None, "", binary)))


def main():
    for n in map(int, sys.argv[1:]):
        S = [s for k in range(3, 8) for s in pb.load(k)] if n == 0 else pb.load(n)
        if n == 0:
            styles = []
            for k in range(3, 8):
                styles += pb.assign_styles([s for s in S if s["n"] == k])
        else:
            styles = pb.assign_styles(S)
        for s, st in zip(S, styles):
            s["style"] = st
        T = pb.tables(S) if n else None
        print(f"\n######## {'all counts' if n == 0 else f'{n}p'}")
        X, y, names, binary = opening_rows(S)
        show("Lane from the board and first hand", X, y, names, binary, LANES, 3, max(40, len(y) // 50), outcome_for(S))
        X, y, names, binary = age_rows(S, T, "I")
        show("Style from the state after Age I", X, y, names, binary, pb.STYLE_NAMES, 4, max(40, len(y) // 60), outcome_for(S))
        X, y, names, binary = age_rows(S, T, "II")
        show("Style from the state after Age II", X, y, names, binary, pb.STYLE_NAMES, 3, max(40, len(y) // 60), outcome_for(S))
        for ages in (("I",), ("II",), ("III",)):
            X, y, names, binary = pick_rows(S, ages)
            show(f"The pick in Age {ages[0]}", X, y, names, binary, PICKS, 5, max(60, len(y) // 80))


if __name__ == "__main__":
    main()
