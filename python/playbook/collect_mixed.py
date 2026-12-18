"""y5 in one seat of a mixed table; record its style, its neighbours' agents and its points. usage: collect_mixed.py N DEALS OUT [random]

With "random", each other seat draws its agent independently, so every neighbour pairing occurs."""
from paths import write_records
import random
import sys
from collections import Counter

import py7wonders
from arena_one import Y5, spec
from py7wonders_ml import benchmark
from py7wonders_ml.resources import apply_limits

FIELD = ("tuned", "heuristic", "greedy", "champion", "y5")


def main():
    apply_limits()
    n, deals, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    random_seats = len(sys.argv) > 4 and sys.argv[4] == "random"
    assert 0 < deals <= 3000
    env0 = py7wonders.SevenWondersEnv(players=3, seed=0)
    colour = env0.card_colors()
    rows = []
    for deal in range(deals):
        seat = deal % n
        if random_seats:
            rng = random.Random(deal)
            names = ["y5*" if p == seat else rng.choice(FIELD) for p in range(n)]
        else:
            names = ["y5*" if p == seat else FIELD[(p + deal // n) % len(FIELD)] for p in range(n)]
        env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + 50_000 + deal)
        env.reset()
        agents = [benchmark.opponent_agent(Y5 if nm == "y5*" else spec(nm), salt=deal * 8 + p) for p, nm in enumerate(names)]
        for _ in range(benchmark.STEPS_MAX):
            if env.is_done():
                break
            joint = []
            for p in range(n):
                legal = env.legal_actions(player=p)
                joint.append(legal[agents[p].act(env, p)] if legal else None)
            env.step(joint)
        assert env.is_done()
        r = env.result()
        obs = [env.observation(p)["self"] for p in range(n)]
        rows.append({
            "n": n, "seat": seat, "agents": names,
            "colours": [Counter(colour[c] for c in o["built_cards"]) for o in obs],
            "wonder": [o["wonder"] for o in obs], "stages": [o["stages_built"] for o in obs],
            "ranks": r["ranks"], "scores": r["scores"], "breakdowns": r["breakdowns"],
        })
    write_records(rows, out)
    print(f"wrote {len(rows)} tables to {out}")


if __name__ == "__main__":
    main()
