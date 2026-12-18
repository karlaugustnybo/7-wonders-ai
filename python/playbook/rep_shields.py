"""P(win a war | your shields at the end of the age), per age, and the share of wars tied."""
import collections

import facts
import pb

F = facts.Facts("shields")
for n in (3, 5, 7):
    S = pb.load(n)
    T = pb.tables(S)
    print(f"== {n}p: P(win a war | your shields at the end of the age), share of wars tied")
    for age in pb.AGES:
        wins = collections.Counter()
        wars = collections.Counter()
        ties = 0
        total = 0
        for s in S:
            me, _, _ = pb.state_after(s, age)
            for x in pb.neighbours(T[s["deal"]], s):
                other, _, _ = pb.state_after(x, age)
                k = min(me["shields"], 9)
                wars[k] += 1
                wins[k] += me["shields"] > other["shields"]
                ties += me["shields"] == other["shields"]
                total += 1
        for k in sorted(wars):
            F.add(f"{age}.{k}", wins[k] / wars[k] if wars[k] >= 100 else None, n)
        F.add(f"{age}.ties", ties / total, n)
        print(f"  Age {age:3s} " + "  ".join(f"{k}:{wins[k] / wars[k]:.0%}" for k in sorted(wars) if wars[k] >= 100)
              + f"   (ties {ties / total:.0%})")
F.save()
