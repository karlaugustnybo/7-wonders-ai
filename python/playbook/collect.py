"""Collect per-seat records: y5 in every seat, or y5 in one rotating seat against an opponent.

usage: collect.py PLAYERS DEALS SIDES OPPONENT OUT
  SIDES: day | night | random;  OPPONENT: self | a benchmark agent spec.
"""
from paths import Y5_PATH, write_records
import sys
from collections import Counter

import py7wonders
from py7wonders_ml import benchmark
from py7wonders_ml.resources import apply_limits

Y5 = f"ckpt:{Y5_PATH}"
CHAMPION = benchmark.CHAMPION


def main() -> None:
    apply_limits()
    n, deals, sides, opponent, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    assert 3 <= n <= 7 and 0 < deals <= 2000
    opponent = CHAMPION if opponent == "champion" else opponent
    env0 = py7wonders.SevenWondersEnv(players=3, seed=0)
    colours = env0.card_colors()
    names = {i: env0.card_name(i) for i in colours}
    seats = []
    for deal in range(deals):
        y5_seat = deal % n  # rotate so every board and turn order is covered
        specs = [Y5 if opponent == "self" or p == y5_seat else opponent for p in range(n)]
        seats += play(n, deal, sides, specs, y5_seat if opponent != "self" else None, names, colours)
    write_records(seats, out)
    print(n, sides, sys.argv[4], len(seats))


def play(n, deal, sides, specs, y5_seat, names, colours):
    env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal, wonder_sides=sides)
    env.reset()
    agents = [benchmark.opponent_agent(s, salt=deal * 8 + p) for p, s in enumerate(specs)]
    picks = [[] for _ in range(n)]
    strength = {}
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            break
        age = env.age
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:
                joint.append(None)
                continue
            action = legal[agents[p].act(env, p)]
            card = names[action[1]] if len(action) > 1 else None
            picks[p].append((age, action[0], card, colours[action[1]] if len(action) > 1 else None))
            joint.append(action)
        env.step(joint)
        if env.is_done() or env.age != age:
            for p in range(n):
                strength[age, p] = env.observation(p)["self"]["military_strength"]
    assert env.is_done(), f"deal {deal} did not finish"
    result = env.result()
    out = []
    for p in range(n):
        view = env.observation(p)["self"]
        out.append({
            "deal": deal, "seat": p, "n": n, "y5": y5_seat is None or p == y5_seat,
            "built": [names[c] for c in view["built_cards"]],
            "colours": Counter(colours[c] for c in view["built_cards"]),
            "wonder": view["wonder"], "stages": view["stages_built"], "coins": view["coins"],
            "points": dict(result["breakdowns"][p]), "total": result["scores"][p], "rank": result["ranks"][p],
            "strength": {a: strength[a, p] for a in ("I", "II", "III")}, "picks": picks[p],
        })
    return out


if __name__ == "__main__":
    main()
