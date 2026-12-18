"""One candidate seat (rotating) against a field. usage: arena_one.py CANDIDATE FIELD PLAYERS DEALS

FIELD may be a comma-separated mix; the other seats then take its agents in turn, rotated per deal."""
from paths import Y5_PATH
import sys

import numpy as np
import py7wonders
from py7wonders_ml import benchmark
from py7wonders_ml.resources import apply_limits

Y5 = f"ckpt:{Y5_PATH}"


def spec(x):
    if x.startswith("bot"):
        return "py:playbook_bot:" + (x.split(":")[1] if ":" in x else "PlaybookBot")
    return {"y5": Y5, "champion": benchmark.CHAMPION}.get(x, x)


def main():
    apply_limits()
    cand, n, deals = spec(sys.argv[1]), int(sys.argv[3]), int(sys.argv[4])
    field = [spec(x) for x in sys.argv[2].split(",")]
    assert 0 < deals <= 2000
    wins, points, ranks = [], [], []
    for deal in range(deals):
        seat = deal % n
        env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal)
        env.reset()
        agents = [benchmark.opponent_agent(cand if p == seat else field[(p + deal) % len(field)], salt=deal * 8 + p) for p in range(n)]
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
        wins.append(r["ranks"][seat] == 1)
        points.append(r["scores"][seat])
        ranks.append(r["ranks"][seat])
    w = np.mean(wins)
    print(f"{sys.argv[1]} vs {sys.argv[2]} {n}p {deals} deals: win {w:.1%} (rel {w * n:.2f}, ±{np.sqrt(w * (1 - w) / deals) * n:.2f}), points {np.mean(points):.1f}, mean rank {np.mean(ranks):.2f}")


if __name__ == "__main__":
    main()
