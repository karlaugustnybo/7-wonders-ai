"""Per-decision y5 self-play records with every legal action's v3 features, for fitting a pick scorer.

usage: collect_fit.py PLAYERS DEALS FIRST_DEAL OUT
Each record is one y5 decision: the readable table state, the feature row of every
legal action (in legal_actions order), y5's choice and the rule bot's choice.
FIRST_DEAL lets a held-out set use deals the fit never saw.
"""
from paths import write_records
import sys

import numpy as np
import py7wonders
from arena_one import Y5
from pick_features import seat_view
from playbook_bot import COLOUR, PlaybookBot
from py7wonders_ml import benchmark
from py7wonders_ml.resources import apply_limits


def main() -> None:
    apply_limits()
    n, deals, first, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    assert 3 <= n <= 7 and 0 < deals <= 2000
    y5 = benchmark.opponent_agent(Y5, salt=0)
    bot = PlaybookBot()
    records = []
    for deal in range(first, first + deals):
        records += play(n, deal, y5, bot)
    write_records(records, out)
    print(n, deals, len(records))


def play(n, deal, y5, bot):
    env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal)
    env.reset()
    pending = []
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            break
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:
                joint.append(None)
                continue
            choice = y5.act(env, p)
            if len(legal) > 1:
                flat, ids = env.action_features_v3(p)
                rows = np.asarray(flat, dtype=np.float32).reshape(len(legal), -1)
                assert len(ids) == len(legal), "features follow legal_actions order"
                o = env.observation(p)
                pending.append({
                    "n": n, "deal": deal, "seat": p, "age": o["age"], "hand_size": len(o["hand"]),
                    "me": seat_view(o["self"], COLOUR), "left": seat_view(o["left"], COLOUR), "right": seat_view(o["right"], COLOUR),
                    "lane": bot.lane(o), "features": rows.astype(np.float16), "cards": np.asarray(ids, dtype=np.int16) - 1,
                    "kinds": [a[0] for a in legal], "y5": choice, "bot": bot.act(env, p),
                })
            joint.append(legal[choice])
        env.step(joint)
    assert env.is_done(), f"deal {deal} did not finish"
    result = env.result()
    for r in pending:
        r["rank"], r["total"] = result["ranks"][r["seat"]], result["scores"][r["seat"]]
    return pending


if __name__ == "__main__":
    main()
