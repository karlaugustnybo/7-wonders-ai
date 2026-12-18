"""Fully mixed tables: y5 in one rotating seat, every other seat drawn independently from a wide pool.
usage: collect_mixed2.py N DEALS OUT"""
from paths import REPO, write_records
import random
import sys
from collections import Counter

import py7wonders
from arena_one import Y5, spec
from py7wonders_ml import benchmark
from py7wonders_ml.resources import apply_limits

HUB = f"ckpt:{REPO}/checkpoints_hub/"
POOL = {
    "y5": Y5,
    "champion": spec("champion"),
    "rollout": "rollout",
    "ppo-v1": HUB + "ppo-v1/best.pt",
    "r1-a": HUB + "r1-a-control/best.pt",
    "s1b-td": HUB + "s1b-td/best.pt",
    "tuned": "tuned",
    "heuristic": "heuristic",
    "greedy": "greedy",
    "random": "random",
}
STYLES = ("Science", "Military", "Civic", "Merchant", "Guild", "Wonder", "Banker", "Buyer", "Chainer", "Denier")
for _style in STYLES:
    POOL[_style.lower()] = f"py:playbook_bot:Style{_style}"
    POOL[_style.lower() + "-poor"] = f"py:playbook_bot:Style{_style}Poor"


def main():
    apply_limits()
    n, deals, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    assert 0 < deals <= 5000
    colour = py7wonders.SevenWondersEnv(players=3, seed=0).card_colors()
    names_pool = sorted(POOL)
    rows = []
    for deal in range(deals):
        seat = deal % n
        rng = random.Random(10_000 + deal)
        names = ["y5*" if p == seat else rng.choice(names_pool) for p in range(n)]
        env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + 70_000 + deal)
        env.reset()
        agents = [benchmark.opponent_agent(Y5 if nm == "y5*" else POOL[nm], salt=deal * 8 + p) for p, nm in enumerate(names)]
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
