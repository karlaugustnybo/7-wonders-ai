"""Per-decision y5 self-play records for the playbook.

usage: collect2.py PLAYERS DEALS SIDES OUT
Each seat record holds its final state and one dict per decision with the hand,
what was buildable at what price, the move, and the table state before it.
"""
from paths import Y5_PATH, write_records
import sys
from collections import Counter

import py7wonders
from py7wonders_ml import benchmark
from py7wonders_ml.resources import apply_limits

Y5 = f"ckpt:{Y5_PATH}"


def main() -> None:
    apply_limits()
    n, deals, sides, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    assert 3 <= n <= 7 and 0 < deals <= 3000
    env0 = py7wonders.SevenWondersEnv(players=3, seed=0)
    colours = env0.card_colors()
    seats = []
    for deal in range(deals):
        seats += play(n, deal, sides, colours)
    write_records(seats, out)
    print(n, sides, len(seats))


def snapshot(view, colours):
    built = Counter(colours[c] for c in view["built_cards"])
    return {
        "coins": view["coins"], "shields": view["military_strength"], "stages": view["stages_built"],
        "colours": dict(built), "science": tuple(view["science_counts"]), "tokens": view["military_tokens"],
        "built": tuple(view["built_cards"]),
    }


def options(legal):
    """Cheapest price per buildable card and whether a stage is legal."""
    builds, stage = {}, None
    for a in legal:
        if a[0] == "build":
            pay = a[2]
            price = pay[2] + pay[3] + pay[4]
            old = builds.get(a[1])
            if old is None or price < old[0]:
                builds[a[1]] = (price, pay[3] + pay[4], pay[5])
        elif a[0] == "wonder":
            pay = a[3]
            price = pay[2] + pay[3] + pay[4]
            stage = price if stage is None else min(stage, price)
    return builds, stage


def play(n, deal, sides, colours):
    env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal, wonder_sides=sides)
    env.reset()
    agent = benchmark.opponent_agent(Y5, salt=0)
    decisions = [[] for _ in range(n)]
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            break
        obs = [env.observation(p) for p in range(n)]
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:
                joint.append(None)
                continue
            action = legal[agent.act(env, p)]
            builds, stage = options(legal)
            o = obs[p]
            pay = action[2] if action[0] == "build" else action[3] if action[0] == "wonder" else None
            decisions[p].append({
                "age": o["age"], "turn": o["turn"], "hand": tuple(o["hand"]),
                "builds": builds, "stage": stage,
                "kind": action[0], "card": action[1],
                "price": (pay[2] + pay[3] + pay[4]) if pay else 0,
                "paid_left": pay[3] if pay else 0, "paid_right": pay[4] if pay else 0,
                "reason": pay[5] if pay else None,
                "me": snapshot(o["self"], colours), "left": snapshot(o["left"], colours), "right": snapshot(o["right"], colours),
            })
            joint.append(action)
        env.step(joint)
    assert env.is_done(), f"deal {deal} did not finish"
    result = env.result()
    out = []
    for p in range(n):
        view = env.observation(p)["self"]
        out.append({
            "deal": deal, "seat": p, "n": n, "final": snapshot(view, colours), "wonder": view["wonder"],
            "points": dict(result["breakdowns"][p]), "total": result["scores"][p], "rank": result["ranks"][p],
            "decisions": decisions[p],
        })
    return out


if __name__ == "__main__":
    main()
