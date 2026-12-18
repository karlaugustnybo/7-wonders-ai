"""Numbers behind the playbook's thirteen rules that no other report computes.

usage (from python/): PYTHONPATH=.:playbook uv run python playbook/rep_rules.py

Saves facts "rules" per player count (wins = share of firsts; None under MIN_SEATS seats):
  greens_I.{0,1,2,3+}.share/wins/points   seats by greens built after Age I
  greens_I.2.scientist                    share of 2-green seats that finish a scientist
  sci_final.{4-6,7,8+}.share/wins/points  scientists by final greens (share of scientists)
  sci_table.{1,2,3+}.wins/points          a scientist's result by the table's scientist count
  doubles_I.{0,1,2+}.{style}.share/wins/points  style by doubles built after Age I
For the per-count intros (doc/notes.md):
  sci_tables.{0,1,2,3+}.share             tables by their scientist count
  sci_neighbours.{0,1,2}.seats            share of seats with that many scientist neighbours
  sci_neighbours.{0,1,2}.{style}.share/wins/points  style by scientist neighbours (share of that group)
  band.{50-54,...,75+}.share/wins         seats by final score
  board.{board}.wins/points/science       seats by board; science = share that end a scientist
  sci_open.{I.1,I.2,II.1}.{grey,green}    scientists' pick by colour; .top and .top.share the commonest card
  coins_II.{0-9,10+}.share/wins           seats by coins held after Age II
  military.{style}                        mean military points
  trading_post_I                          share of seats that build a trading post in Age I
"""
from collections import Counter

import numpy as np

import facts
import pb

MIN_SEATS = 100
GREEN_BUCKETS = {"0": (0, 0), "1": (1, 1), "2": (2, 2), "3+": (3, 99)}
FINAL_BUCKETS = {"4-6": (4, 6), "7": (7, 7), "8+": (8, 99)}
TABLE_BUCKETS = {"1": (1, 1), "2": (2, 2), "3+": (3, 99)}
DOUBLE_BUCKETS = {"0": (0, 0), "1": (1, 1), "2+": (2, 99)}


def main():
    F = facts.Facts("rules")
    for n in (3, 4, 5, 6, 7):
        S = pb.load(n)
        styles = pb.assign_styles(S)
        add_greens_after_age_i(F, n, S, styles)
        add_final_greens(F, n, S, styles)
        add_scientists_per_table(F, n, S, styles)
        add_doubles_after_age_i(F, n, S, styles)
        add_count_notes(F, n, S, styles)
        print(f"{n}p: {len(S)} seats")
    F.save()


def add_result(F, key, n, seats, total):
    """share of `total`, wins and points for `seats`; wins and points None when too few."""
    F.add(f"{key}.share", len(seats) / total if total else None, n)
    F.add(f"{key}.wins", pb.wins(seats) if len(seats) >= MIN_SEATS else None, n)
    F.add(f"{key}.points", pb.pts(seats) if len(seats) >= MIN_SEATS else None, n)


def add_greens_after_age_i(F, n, S, styles):
    greens = [pb.colour_count(pb.state_after(s, "I")[0], "green") for s in S]
    for name, (low, high) in GREEN_BUCKETS.items():
        seats = [s for s, g in zip(S, greens) if low <= g <= high]
        add_result(F, f"greens_I.{name}", n, seats, len(S))
    finished = [st == "Scientist" for st, g in zip(styles, greens) if g == 2]
    F.add("greens_I.2.scientist", sum(finished) / len(finished), n)


def add_final_greens(F, n, S, styles):
    scientists = [s for s, st in zip(S, styles) if st == "Scientist"]
    for name, (low, high) in FINAL_BUCKETS.items():
        seats = [s for s in scientists if low <= pb.colour_count(s["final"], "green") <= high]
        add_result(F, f"sci_final.{name}", n, seats, len(scientists))


def add_scientists_per_table(F, n, S, styles):
    per_table = Counter(s["deal"] for s, st in zip(S, styles) if st == "Scientist")
    scientists = [s for s, st in zip(S, styles) if st == "Scientist"]
    for name, (low, high) in TABLE_BUCKETS.items():
        seats = [s for s in scientists if low <= per_table[s["deal"]] <= high]
        add_result(F, f"sci_table.{name}", n, seats, len(scientists))


def add_doubles_after_age_i(F, n, S, styles):
    doubles = [pb.doubles(pb.state_after(s, "I")[0]) for s in S]
    for name, (low, high) in DOUBLE_BUCKETS.items():
        group = [(s, st) for s, st, d in zip(S, styles, doubles) if low <= d <= high]
        for style in pb.STYLE_NAMES:
            seats = [s for s, st in group if st == style]
            add_result(F, f"doubles_I.{name}.{style}", n, seats, len(group))


SCORE_BANDS = {"50-54": (50, 54), "55-59": (55, 59), "60-64": (60, 64), "65-69": (65, 69), "70-74": (70, 74), "75+": (75, 999)}
OPENING_PICKS = {"I.1": ("I", 1), "I.2": ("I", 2), "II.1": ("II", 1)}
TRADING_POSTS = {"East Trading Post", "West Trading Post"}


def add_count_notes(F, n, S, styles):
    style_of = {(s["deal"], s["seat"]): st for s, st in zip(S, styles)}
    per_table = Counter(s["deal"] for s, st in zip(S, styles) if st == "Scientist")
    deals = {s["deal"] for s in S}
    for name, (low, high) in TABLE_BUCKETS.items() | {"0": (0, 0)}.items():
        F.add(f"sci_tables.{name}.share", sum(low <= per_table[d] <= high for d in deals) / len(deals), n)
    neighbours = [sum(style_of[(s["deal"], (s["seat"] + k) % n)] == "Scientist" for k in (-1, 1)) for s in S]
    for count in (0, 1, 2):
        group = [(s, st) for s, st, c in zip(S, styles, neighbours) if c == count]
        F.add(f"sci_neighbours.{count}.seats", len(group) / len(S), n)
        for style in pb.STYLE_NAMES:
            add_result(F, f"sci_neighbours.{count}.{style}", n, [s for s, st in group if st == style], len(group))
    for name, (low, high) in SCORE_BANDS.items():
        add_result(F, f"band.{name}", n, [s for s in S if low <= s["total"] <= high], len(S))
    for b in pb.BOARDS:
        seats = [(s, st) for s, st in zip(S, styles) if pb.board(s) == b]
        F.add(f"board.{b}.wins", pb.wins([s for s, _ in seats]), n)
        F.add(f"board.{b}.points", pb.pts([s for s, _ in seats]), n)
        F.add(f"board.{b}.science", sum(st == "Scientist" for _, st in seats) / len(seats), n)
    add_scientist_openings(F, n, [s for s, st in zip(S, styles) if st == "Scientist"])
    coins = [pb.state_after(s, "II")[0]["coins"] for s in S]
    add_result(F, "coins_II.0-9", n, [s for s, c in zip(S, coins) if c < 10], len(S))
    add_result(F, "coins_II.10+", n, [s for s, c in zip(S, coins) if c >= 10], len(S))
    for style in pb.STYLE_NAMES:
        F.add(f"military.{style}", float(np.mean([s["points"]["military"] for s, st in zip(S, styles) if st == style])), n)
    built_post = [any(pb.NAME[c] in TRADING_POSTS for c in pb.state_after(s, "I")[0]["built"]) for s in S]
    F.add("trading_post_I", sum(built_post) / len(S), n)


def add_scientist_openings(F, n, scientists):
    """Which colour and card scientists take at a few early picks (builds only; stages and discards count as neither)."""
    for name, (age, turn) in OPENING_PICKS.items():
        picks = [d for s in scientists for d in s["decisions"] if d["age"] == age and d["turn"] == turn]
        built = [d["card"] for d in picks if d["kind"] == "build"]
        for colour in ("grey", "green"):
            F.add(f"sci_open.{name}.{colour}", sum(pb.COLOUR[c] == colour for c in built) / len(picks), n)
        top, count = Counter(built).most_common(1)[0]
        F.add(f"sci_open.{name}.top", pb.NAME[top], n)
        F.add(f"sci_open.{name}.top.share", count / len(picks), n)


if __name__ == "__main__":
    main()
