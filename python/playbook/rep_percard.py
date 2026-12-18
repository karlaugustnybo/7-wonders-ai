"""Points per card: each scoring source divided by the cards that feed it, per style and count."""
from collections import defaultdict

import numpy as np
import facts
import pb

F = facts.Facts("percard")
for n in (3, 5, 7):
    S = pb.load(n)
    styles = pb.assign_styles(S)
    groups = defaultdict(list)
    for s, st in zip(S, styles):
        groups[st].append(s)
    print(f"== {n}p")
    for st in pb.STYLE_NAMES:
        g = groups[st]
        def per(src, colour):
            p = sum(s["points"][src] for s in g)
            c = sum(pb.colour_count(s["final"], colour) for s in g)
            return p / c if c else float("nan")
        stages = sum(s["final"]["stages"] for s in g)
        wonder = sum(s["points"]["wonder"] for s in g) / stages
        F.add(f"{st}.blue", per("civilian", "blue"), n)
        F.add(f"{st}.green", per("science", "green"), n)
        F.add(f"{st}.red", per("military", "red"), n)
        F.add(f"{st}.stage", wonder, n)
        for b in pb.BOARDS:
            gb = [s for s in g if pb.board(s) == b]
            built = sum(s["final"]["stages"] for s in gb)
            F.add(f"{st}.{b}.stage", sum(s["points"]["wonder"] for s in gb) / built if built else None, n)
            F.add(f"{st}.{b}.share", len(gb) / len(g), n)
        print(f"  {st:16} blue {per('civilian', 'blue'):.2f}  green {per('science', 'green'):.2f}  red {per('military', 'red'):.2f}"
              f"  stage {wonder:.2f}  avg pts {np.mean([s['total'] for s in g]):.1f}"
              f"  cards blue {np.mean([pb.colour_count(s['final'], 'blue') for s in g]):.1f} green {np.mean([pb.colour_count(s['final'], 'green') for s in g]):.1f} red {np.mean([pb.colour_count(s['final'], 'red') for s in g]):.1f}")
F.save()
