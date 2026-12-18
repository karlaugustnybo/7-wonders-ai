"""Does it matter which side the other scientist (or soldier) sits on? Feeder = the seat whose hands
reach me in Ages I and III (it receives mine in Age II)."""
from collections import defaultdict

import numpy as np

import facts
import pb
from rep_denial import receiver_offsets

F = facts.Facts("direction")

others = defaultdict(lambda: defaultdict(list))
for n in (3, 4, 5, 6, 7):
    S = pb.load(n)
    T = pb.tables(S)
    off = receiver_offsets(T, n)
    assert off["I"] == off["III"] and off["II"] == n - off["I"], off
    styles = {(s["deal"], s["seat"]): st for s, st in zip(S, pb.assign_styles(S))}
    print(f"== {n}p (pass offset {off})")
    for me in ("Scientist", "Merchant soldier", "Civic soldier", "Guild builder"):
        g = defaultdict(list)
        for s in S:
            if styles[(s["deal"], s["seat"])] != me:
                continue
            feeder = styles[(s["deal"], (s["seat"] - off["I"]) % n)] == "Scientist"
            fed = styles[(s["deal"], (s["seat"] + off["I"]) % n)] == "Scientist"
            if n == 3:
                key = {(True, True): "both", (False, False): "neither"}.get((feeder, fed), "feeder" if feeder else "fed")
            else:
                key = {(True, True): "both", (False, False): "neither"}.get((feeder, fed), "feeder" if feeder else "fed")
            g[key].append(s)
        for k in ("neither", "feeder", "fed", "both"):
            F.add(f"{me}.{k}.wins", pb.wins(g[k]) if len(g[k]) >= 100 else None, n)
            F.add(f"{me}.{k}.points", pb.pts(g[k]) if len(g[k]) >= 100 else None, n)
            F.add(f"{me}.{k}.science", np.mean([s["points"]["science"] for s in g[k]]) if len(g[k]) >= 100 else None, n)
            others[k][n].extend(g[k] if me != "Scientist" else [])
        print(f"  {me:16} scientist neighbour: " + "; ".join(
            f"{k} n={len(g[k])} rel {pb.rel(g[k]):.2f} {pb.pts(g[k]):.1f}" for k in ("neither", "feeder", "fed", "both") if g[k]))

for k, per_count in others.items():
    for n, g in per_count.items():
        F.add(f"other.{k}.wins", pb.wins(g), n)
        F.add(f"other.{k}.points", pb.pts(g), n)

# Every seat, by the style of the neighbour on each side (5-7p pooled), and split by my own style.
import numpy as np

side = defaultdict(list)
side_wins = defaultdict(list)
for n in (5, 6, 7):
    S = pb.load(n)
    st = {(s["deal"], s["seat"]): x for s, x in zip(S, pb.assign_styles(S))}
    for s in S:
        mine = st[(s["deal"], s["seat"])]
        right = st[(s["deal"], (s["seat"] - 1) % n)]  # passes to me in Ages I and III
        left = st[(s["deal"], (s["seat"] + 1) % n)]
        for me in ("any", mine):
            side[(me, "right", right)].append(pb.win(s) * n)
            side[(me, "left", left)].append(pb.win(s) * n)
        side_wins[(n, "right", right)].append(pb.win(s))
        side_wins[(n, "left", left)].append(pb.win(s))
for (n, where, nb), v in side_wins.items():
    F.add(f"side.{where}.{nb}.wins", np.mean(v), n)
print("== 5-7p pooled: my rel by neighbour style and side")
for me in ("any",) + pb.STYLE_NAMES:
    for nb in pb.STYLE_NAMES:
        a, b = np.array(side[(me, "right", nb)]), np.array(side[(me, "left", nb)])
        print(f"  me {me:16} nb {nb:16} right {a.mean():.2f}±{a.std() / np.sqrt(len(a)):.2f} n={len(a)}"
              f"  left {b.mean():.2f}±{b.std() / np.sqrt(len(b)):.2f} n={len(b)}")

# Seats with exactly one merchant-soldier neighbour: what differs by its side?
m = defaultdict(list)
for n in (5, 6, 7):
    S = pb.load(n)
    st = {(s["deal"], s["seat"]): x for s, x in zip(S, pb.assign_styles(S))}
    for s in S:
        right = st[(s["deal"], (s["seat"] - 1) % n)] == "Merchant soldier"
        left = st[(s["deal"], (s["seat"] + 1) % n)] == "Merchant soldier"
        if right == left:
            continue
        a1, _, _ = pb.state_after(s, "I")
        a2, _, _ = pb.state_after(s, "II")
        paid = sum(d["paid_left"] + d["paid_right"] for d in s["decisions"])
        m["right" if right else "left"].append((pb.colour_count(a1, "brown"), pb.colour_count(a1, "grey"), a2["coins"], paid, s["total"]))
for k, v in m.items():
    v = np.array(v)
    for i, field in enumerate(("browns", "greys", "coins_after_II", "paid", "points")):
        F.add(f"merchant.{k}.{field}", v[:, i].mean())
    print(f"merchant on my {k}: n={len(v)} Age I browns {v[:, 0].mean():.2f} greys {v[:, 1].mean():.2f} coins after II {v[:, 2].mean():.1f} paid {v[:, 3].mean():.1f} points {v[:, 4].mean():.1f}")
F.save()
