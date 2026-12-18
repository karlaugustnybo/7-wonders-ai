"""Markdown tables for one player count of docs/play-like-y5.md. usage: gen_md.py N > sec-N.md"""
from paths import DATA
import json
import sys
from collections import Counter, defaultdict

import numpy as np

import pb

MOVES = pb.COLOURS + ("stage", "discard")
SHORT = {"Scientist": "Scientist", "Guild builder": "Guild builder", "Civic soldier": "Civic soldier", "Merchant soldier": "Merchant soldier"}


def move(d):
    if d["kind"] == "build":
        return pb.COLOUR[d["card"]]
    return "stage" if d["kind"] == "wonder" else "discard"


def f1(x):
    return f"{x:.1f}"


def snap_after(s, age):
    return pb.state_after(s, age)[0]


def per_age_table(by):
    print("| Style | Age | " + " | ".join(MOVES) + " | coins after | shields after |")
    print("|---|---|" + "---|" * (len(MOVES) + 2))
    for st in pb.STYLE_NAMES:
        g = by[st]
        for age in pb.AGES:
            c = Counter(move(d) for s in g for d in s["decisions"] if d["age"] == age)
            coins = np.mean([snap_after(s, age)["coins"] for s in g])
            shields = np.mean([snap_after(s, age)["shields"] for s in g])
            cells = [f"{c[m] / len(g):.1f}" if c[m] / len(g) >= 0.05 else "·" for m in MOVES]
            print(f"| {st if age == 'I' else ''} | {age} | " + " | ".join(cells) + f" | {coins:.1f} | {shields:.1f} |")


def final_table(by, S):
    print("| Style | Seats | Wins | Points | Winners' points | civil | military | science | yellow+guild | wonder | coins | Main boards |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for st in pb.STYLE_NAMES:
        g = by[st]
        w = [s for s in g if s["rank"] == 1]
        P = lambda k: np.mean([s["points"].get(k, 0) for s in g])
        boards = Counter(pb.board(s) for s in g)
        top = ", ".join(f"{b} {v / len(g):.0%}" for b, v in boards.most_common(3))
        print(f"| {st} | {len(g) / len(S):.0%} | {pb.wins(g):.0%} | {pb.pts(g):.1f} | {pb.pts(w):.1f} | {P('civilian'):.1f} | {P('military'):.1f} | {P('science'):.1f} | {P('commercial') + P('guild'):.1f} | {P('wonder'):.1f} | {P('treasury'):.1f} | {top} |")


def script_table(by):
    for age in pb.AGES:
        print(f"\n| Age {age} pick | " + " | ".join(str(t) for t in range(1, 7)) + " |")
        print("|---|" + "---|" * 6)
        for st in pb.STYLE_NAMES:
            cells = []
            for turn in range(1, 7):
                ds = [d for s in by[st] for d in s["decisions"] if d["age"] == age and d["turn"] == turn]
                (mv, k), = Counter(move(d) for d in ds).most_common(1)
                share = k / max(len(ds), 1)
                if mv in ("stage", "discard"):
                    cells.append(f"{mv} {share:.0%}")
                    continue
                (card, _), = Counter(pb.NAME[d["card"]] for d in ds if move(d) == mv).most_common(1)
                cells.append(f"{mv} {share:.0%} ({card})")
            print(f"| {st} | " + " | ".join(cells) + " |")


def board_table(by, S):
    print("| Board | Wins | Points | " + " | ".join(pb.STYLE_NAMES) + " |")
    print("|---|---|---|" + "---|" * 4)
    for b in pb.BOARDS:
        g = [s for s in S if pb.board(s) == b]
        cells = []
        for st in pb.STYLE_NAMES:
            h = [s for s, x in zip(S, STYLES) if pb.board(s) == b and x == st]
            share = len(h) / len(g)
            cells.append(f"{share:.0%} ({pb.wins(h):.0%})" if len(h) >= 30 else f"{share:.0%} (-)")
        print(f"| {b} | {pb.wins(g):.0%} | {pb.pts(g):.1f} | " + " | ".join(cells) + " |")


def doubles_table(S):
    print("| Doubles after Age I | Seats | Wins | " + " | ".join(pb.STYLE_NAMES) + " |")
    print("|---|---|---|" + "---|" * 4)
    for lo, hi, label in ((0, 0, "0"), (1, 1, "1"), (2, 99, "2+")):
        idx = [i for i, s in enumerate(S) if lo <= pb.doubles(snap_after(s, "I")) <= hi]
        g = [S[i] for i in idx]
        cells = []
        for st in pb.STYLE_NAMES:
            h = [S[i] for i in idx if STYLES[i] == st]
            cells.append(f"{len(h) / len(g):.0%} ({pb.wins(h):.0%})" if len(h) >= 30 else f"{len(h) / len(g):.0%} (-)")
        print(f"| {label} | {len(g) / len(S):.0%} | {pb.wins(g):.0%} | " + " | ".join(cells) + " |")


def priority_table(n):
    bt = json.load(open(DATA / "bt.json"))
    print("| Age | Science seats take first | Military seats take first |")
    print("|---|---|---|")
    for age in pb.AGES:
        row = []
        for lane in ("science", "military"):
            t = bt[f"{n}|{age}|{lane}"]
            row.append(" > ".join(sorted(t, key=lambda c: -t[c])[:8]))
        print(f"| {age} | " + " | ".join(row) + " |")


def green_table(S):
    sci = [s for s in S if pb.lane(s) == "science"]
    print("| Greens at the end | Share of scientists | Wins | Points |")
    print("|---|---|---|---|")
    for lo, hi, label in ((4, 4, "4"), (5, 5, "5"), (6, 6, "6"), (7, 7, "7"), (8, 99, "8+")):
        g = [s for s in sci if lo <= pb.colour_count(s["final"], "green") <= hi]
        if g:
            print(f"| {label} | {len(g) / len(sci):.0%} | {pb.wins(g):.0%} | {pb.pts(g):.1f} |")
    print("\n| Greens after Age I | Seats | Ends a scientist | Wins |")
    print("|---|---|---|---|")
    for lo, hi, label in ((0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 99, "3+")):
        g = [s for s in S if lo <= pb.colour_count(snap_after(s, "I"), "green") <= hi]
        if g:
            print(f"| {label} | {len(g) / len(S):.0%} | {np.mean([pb.lane(s) == 'science' for s in g]):.0%} | {pb.wins(g):.0%} |")


def wonder_table(S):
    print("| Board | Stages Age I / II / III | All 3 built | Wonder points | Last pick is a stage |")
    print("|---|---|---|---|---|")
    for b in pb.BOARDS:
        g = [s for s in S if pb.board(s) == b]
        per = [np.mean([sum(d["kind"] == "wonder" for d in s["decisions"] if d["age"] == a) for s in g]) for a in pb.AGES]
        last = np.mean([[d for d in s["decisions"] if d["age"] == a][-1]["kind"] == "wonder" for s in g for a in pb.AGES])
        full = np.mean([s["final"]["stages"] >= 3 for s in g])
        wp = np.mean([s["points"].get("wonder", 0) for s in g])
        print(f"| {b} | {per[0]:.2f} / {per[1]:.2f} / {per[2]:.2f} | {full:.0%} | {wp:.1f} | {last:.0%} |")


def tree_sections(n, titles):
    text = open(f"{DATA}/out-trees-{n}.txt").read()
    for t in titles:
        i = text.index(t)
        j = text.find("\n### ", i + 1)
        block = text[i:j if j > 0 else None].strip().splitlines()
        print(f"\n**{block[0].lstrip('# ')}**\n")
        print("\n".join(block[1:]))


def main():
    global STYLES
    n = int(sys.argv[1])
    S = pb.load(n)
    STYLES = pb.assign_styles(S)
    by = defaultdict(list)
    for s, st in zip(S, STYLES):
        by[st].append(s)
    lanes = defaultdict(list)
    for s in S:
        lanes[pb.lane(s)].append(s)
    print(f"<!-- generated by python/playbook/gen_md.py {n} -->")
    print(f"\n{len(S) // n} self-play deals, {len(S)} seats. Base win rate {1 / n:.0%}; mean score {pb.pts(S):.1f}.\n")
    print("**Lanes** (science = 4+ greens, military = 2+ reds otherwise): " + ", ".join(
        f"{k} {len(v) / len(S):.0%} (wins {pb.wins(v):.0%}, {pb.pts(v):.1f} pts)" for k, v in sorted(lanes.items(), key=lambda kv: -len(kv[1]))))
    print("\n#### Styles and where their points come from\n")
    final_table(by, S)
    print("\n#### Cards per age, per style (builds of each colour, stages and discards per seat; · = under 0.05)\n")
    per_age_table(by)
    print("\n#### Turn-by-turn script: the most common move on each pick (and the most common card)\n")
    script_table(by)
    print("\n#### Card priorities (Bradley-Terry over the cards y5 could afford; best first)\n")
    priority_table(n)
    print("\n#### Board × style: share of the board's seats in each style (wins)\n")
    board_table(by, S)
    print("\n#### Doubles in the tableau after Age I × style\n")
    doubles_table(S)
    print("\n#### Science: how many greens pay\n")
    green_table(S)
    print("\n#### Wonder timing per board\n")
    wonder_table(S)
    print("\n#### Decision trees (CART fitted to y5's choices; leaves give y5's own share and result)\n")
    tree_sections(n, ["### Lane from the board", "### Style from the state after Age I"])


if __name__ == "__main__":
    main()
