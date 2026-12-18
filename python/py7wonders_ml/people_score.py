"""Score networks on a people shard: log-loss and top-1 on the played moves.

usage: cd python && uv run python -m py7wonders_ml.people_score SHARD NAME=MODEL ...
Prints all rows and rows rated 1600+. "best T" refits one temperature on the
test rows themselves, so it is an upper bound, not a fair score.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from py7wonders_ml import action_net, resources
from py7wonders_ml.people import (
    TEMPERATURES,
    evaluate,
    load_shards,
    played_logp,
    uniform_stats,
)
from py7wonders_ml.trainer import width_groups

resources.apply_limits()

rows, labels = load_shards([sys.argv[1]])
subsets = {"all": rows, "1600+": rows.select(torch.from_numpy(np.nonzero(labels["elo"] >= 1600)[0]))}
print("rows: " + ", ".join(f"{k} {len(v)}" for k, v in subsets.items()))
for name, r in subsets.items():
    u = uniform_stats(r)
    print(f"{'uniform':18s} {name:6s} log-loss {u['log_loss']:.4f} top-1 {u['top1']:.1%}")

def best_t(model, r):
    groups = []
    with torch.no_grad():
        for index in width_groups(r.counts, 16_384, None):
            groups.append((model.heads(*r.batch(index, "cpu"))[0], r.policy_targets(index, "cpu")))
    def loss(t):
        return sum(float(-played_logp(F.log_softmax(l / t, dim=1), y).sum()) for l, y in groups) / len(r)
    t = min(TEMPERATURES, key=loss)
    return t, loss(t)

for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    model = action_net.load(path).eval()
    for sub, r in subsets.items():
        r.hands = r.hands[:, : action_net.hand_slots(model)]
        s = evaluate(model, r, 16_384)
        t, l = best_t(model, r)
        print(f"{name:18s} {sub:6s} log-loss {s['log_loss']:.4f} top-1 {s['top1']:.1%}   best T {t:.2f} -> {l:.4f}", flush=True)
