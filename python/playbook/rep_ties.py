"""Ties for the top score and the coin tie-break, plus the winning margin distribution."""
import numpy as np

import facts
import pb

F = facts.Facts("ties")

for n in (3, 4, 5, 6, 7):
    S = pb.load(n)
    T = pb.tables(S)
    ties = 0
    won_on_coins = 0
    margins = []
    for table in T.values():
        top = sorted(table, key=lambda s: -s["total"])
        if top[0]["total"] == top[1]["total"]:
            ties += 1
            winners = [s for s in table if s["rank"] == 1]
            richest = max(s["final"]["coins"] for s in top[:2] if s["total"] == top[0]["total"])
            won_on_coins += len(winners) == 1 and winners[0]["final"]["coins"] == richest
        margins.append(top[0]["total"] - top[1]["total"])
    m = np.array(margins)
    F.add("tied", ties / len(T), n)
    F.add("tied_count", ties, n)
    F.add("won_on_coins", won_on_coins, n)
    print(n, f"tied top score {ties / len(T):.1%}, won on coins {won_on_coins}/{ties}; margin 0:{(m == 0).mean():.0%} "
          f"1:{(m == 1).mean():.0%} 2:{(m == 2).mean():.0%} 3-5:{((m >= 3) & (m <= 5)).mean():.0%} 6+:{(m >= 6).mean():.0%}")
F.save()
