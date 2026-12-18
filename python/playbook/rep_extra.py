"""Extra playbook facts: winning scores, chains, prices paid, discards. usage: rep_extra.py N [N...]"""
import sys
from collections import Counter, defaultdict

import numpy as np

import facts
import pb

SCORE_BANDS = (45, 50, 55, 60, 65, 70)


def winning_scores(F, S, T, n):
    win = [s["total"] for s in S if s["rank"] == 1]
    margins = []
    for t in T.values():
        tot = sorted((s["total"] for s in t), reverse=True)
        margins.append(tot[0] - tot[1])
    q = np.percentile(win, [10, 25, 50, 75, 90])
    F.add("win_score.mean", np.mean(win), n)
    for k, x in zip((10, 25, 50, 75, 90), q):
        F.add(f"win_score.p{k}", x, n)
    F.add("margin.mean", np.mean(margins), n)
    F.add("margin.median", np.median(margins), n)
    F.add("margin.le2", np.mean([m <= 2 for m in margins]), n)
    F.add("points.median", np.median([s["total"] for s in S]), n)
    print(f"## Winning score: mean {np.mean(win):.1f}, p10/25/50/75/90 {' / '.join(f'{x:.0f}' for x in q)}; "
          f"margin to 2nd mean {np.mean(margins):.1f}, median {np.median(margins):.0f}, "
          f"ties for first or margin ≤2: {np.mean([m <= 2 for m in margins]):.0%}")
    print("   P(win | final score):", end="")
    for lo in SCORE_BANDS:
        g = [s for s in S if lo <= s["total"] < lo + 5]
        F.add(f"win_at.{lo}", pb.wins(g) if len(g) >= 50 else None, n)
        if len(g) >= 50:
            print(f" {lo}-{lo+4}: {np.mean([pb.win(x) for x in g]):.0%}", end="")
    g = [s for s in S if s["total"] >= 75]
    F.add("win_at.75", pb.wins(g) if len(g) >= 50 else None, n)
    print(f" 75+: {np.mean([pb.win(x) for x in g]):.0%} (n={len(g)})" if g else "")


def chains(F, S, n):
    """Chain builds: share of builds per age, the commonest chained cards, winners vs rest."""
    per_age = {a: Counter() for a in pb.AGES}
    cards = Counter()
    seat_chains = []
    for s in S:
        k = 0
        for d in s["decisions"]:
            if d["kind"] != "build":
                continue
            per_age[d["age"]]["build"] += 1
            if d["reason"] == "chain":
                per_age[d["age"]]["chain"] += 1
                cards[pb.NAME[d["card"]]] += 1
                k += 1
        seat_chains.append((k, s))
    for a in pb.AGES:
        F.add(f"chain_share.{a}", per_age[a]["chain"] / max(per_age[a]["build"], 1), n)
    F.add("chained_top", [c for c, _ in cards.most_common(9)], n)
    F.add("chains.per_seat", sum(cards.values()) / len(S), n)
    for lo in range(0, 6):
        g = [s for k, s in seat_chains if (k == lo if lo < 5 else k >= 5)]
        F.add(f"chains{lo}.wins", pb.wins(g), n)
        F.add(f"chains{lo}.share", len(g) / len(S), n)
    F.add("chains2-4.wins", pb.wins([s for k, s in seat_chains if 2 <= k <= 4]), n)
    shares = ", ".join(f"Age {a} {per_age[a]['chain'] / max(per_age[a]['build'], 1):.0%}" for a in pb.AGES)
    print(f"## Chains: share of builds that are free chains: {shares}")
    total = sum(cards.values())
    print("   most chained cards: " + ", ".join(f"{c} {v / len(S):.2f}/seat" for c, v in cards.most_common(14)))
    print(f"   chains per seat {sum(cards.values()) / len(S):.2f}; winners {np.mean([k for k, s in seat_chains if s['rank'] == 1]):.2f} vs rest {np.mean([k for k, s in seat_chains if s['rank'] != 1]):.2f}")
    print("   P(win | chains):", ", ".join(
        f"{lo}{'+' if lo == 5 else ''}: {pb.rel([s for k, s in seat_chains if (k == lo if lo < 5 else k >= 5)]):.2f}x ({np.mean([k == lo if lo < 5 else k >= 5 for k, _ in seat_chains]):.0%})"
        for lo in range(0, 6)))
    _ = total


def prices(F, S, n):
    """What y5 pays for a build: the coin price, split into bank and neighbours."""
    for a in pb.AGES:
        price = Counter()
        neigh = []
        for s in S:
            for d in s["decisions"]:
                if d["age"] == a and d["kind"] == "build" and d["reason"] == "paid":
                    paid = d["paid_left"] + d["paid_right"]
                    neigh.append(paid)
                    price[min(paid, 6)] += 1
        tot = sum(price.values())
        for k in range(7):
            F.add(f"price.{a}.{k}", price[k] / tot, n)
        F.add(f"price.{a}.mean", np.mean(neigh), n)
        dist = ", ".join(f"{k}{'+' if k == 6 else ''}: {v / tot:.0%}" for k, v in sorted(price.items()))
        print(f"## Age {a} paid builds: coins to neighbours {dist}; mean {np.mean(neigh):.2f}")
    # Stage purchases.
    for a in pb.AGES:
        neigh = [d["paid_left"] + d["paid_right"] for s in S for d in s["decisions"] if d["age"] == a and d["kind"] == "wonder"]
        if neigh:
            F.add(f"stage_price.{a}.mean", np.mean(neigh), n)
            F.add(f"stage_price.{a}.zero", np.mean([x == 0 for x in neigh]), n)
            F.add(f"stage_price.{a}.4plus", np.mean([x >= 4 for x in neigh]), n)
            print(f"   Age {a} stages: coins to neighbours mean {np.mean(neigh):.2f}, 0 coins {np.mean([x == 0 for x in neigh]):.0%}, 4+ {np.mean([x >= 4 for x in neigh]):.0%}")


def discards(F, S, n):
    """When does y5 discard: coins in hand, pick, whether a build or stage was possible."""
    for a in pb.AGES:
        rows = []
        for s in S:
            for d in s["decisions"]:
                if d["age"] != a:
                    continue
                rows.append((d["kind"] == "discard", d["me"]["coins"], len(d["hand"]), len(d["builds"]) > 0))
        if not rows:
            continue
        r = np.array(rows, dtype=float)
        dis = r[:, 0] == 1
        F.add(f"discard.{a}", dis.mean(), n)
        for lo, hi, key in ((0, 2, "poor"), (6, 99, "rich")):
            m = (r[:, 1] >= lo) & (r[:, 1] <= hi)
            F.add(f"discard.{a}.{key}", dis[m].mean(), n)
        m = r[:, 3] == 0
        F.add(f"discard.{a}.stuck", dis[m].mean() if m.sum() >= 30 else None, n)
        F.add(f"discard.{a}.stuck_share", m.mean(), n)
        out = [f"## Age {a} discard: {dis.mean():.1%} of picks"]
        for lo, hi, lab in ((0, 2, "0-2 coins"), (3, 5, "3-5"), (6, 99, "6+")):
            m = (r[:, 1] >= lo) & (r[:, 1] <= hi)
            out.append(f"{lab}: {dis[m].mean():.1%}")
        m = r[:, 3] == 0
        out.append(f"no card buildable: {dis[m].mean():.0%} (that happens on {m.mean():.1%} of picks)")
        m = r[:, 2] == 2
        out.append(f"last pick: {dis[m].mean():.0%}")
        print(", ".join(out))


def main():
    F = facts.Facts("extra")
    for n in map(int, sys.argv[1:]):
        S = pb.load(n)
        T = pb.tables(S)
        print(f"######## {n}p extra ({len(T)} deals)")
        winning_scores(F, S, T, n)
        chains(F, S, n)
        prices(F, S, n)
        discards(F, S, n)
    F.save()


if __name__ == "__main__":
    main()
