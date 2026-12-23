"""Analyse ``real_regret`` output: does the search's judgement of human moves
show up in how those people really finished?

usage: cd python && uv run python -m py7wonders_ml.real_regret_analysis RESULTS.json [--z 1]

Per decision the "advice" is the app's choice: the network's top move unless
another searched move beats it at paired z > Z on rank score + 1e-4 points.
Regret = the advice's mean points (or rank score) minus the human move's.
A seat's game regret sums its decisions. If the search is right about
people's tables, a seat's real score relative to its table should fall about
one point per point of regret relative to the table's seats (slope -1).
"""
import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

from py7wonders_ml.val_rating import stream_decisions

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--z", type=float, default=1.0)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

decisions = list(stream_decisions(Path(args.results)))
rng = np.random.default_rng(0)


def advice_index(rank, points, top, z_min):
    """The app's choice (tracker gatedLeader, trainer search): the best mean
    rank score, points breaking ties, if it beats the top move at paired
    z > ``z_min``, else the top move. Kept in step with real_regret_analysis."""
    score = rank + 1e-4 * points
    diff = score - score[top]
    mean = diff.mean(1)
    best = int(np.argmax(mean))
    if best == top:
        return top
    sd = diff[best].std(ddof=1)
    z = mean[best] / max(sd / np.sqrt(diff.shape[1]), 1e-12) if sd > 0 else (np.inf if mean[best] > 0 else 0.0)
    return best if z > z_min else top


rows = []
for d in decisions:
    rank, points = np.array(d["rank"]), np.array(d["points"])
    # Cross-fitted: pick the advice on the first half of the worlds and
    # measure it on the second, so a move that got lucky worlds is not both
    # picked and credited with them.
    half = rank.shape[1] // 2
    adv = advice_index(rank[:, :half], points[:, :half], d["top"], args.z)
    h = d["human"]
    agree = adv in d["played_set"]
    top_played = d["top"] in d["played_set"]
    top_gap = points[d["top"]] - points[h]
    rows.append({
        "game": d["game"], "seat": d["seat"], "players": d["players"], "elo": d["elo"], "turn": d["turn"],
        "regret_points": 0.0 if agree else points[adv, half:].mean() - points[h, half:].mean(),
        "regret_rank": 0.0 if agree else rank[adv, half:].mean() - rank[h, half:].mean(),
        "regret_top_points": 0.0 if top_played else top_gap.mean(),
        # The same on each half of the worlds, for the split-half reliability.
        "regret_top_a": 0.0 if top_played else top_gap[:half].mean(),
        "regret_top_b": 0.0 if top_played else top_gap[half:].mean(),
        "agree": agree, "agree_top": d["top"] in d["played_set"],
        "value": d["value"], "search_rank_human": rank[h].mean(), "search_points_human": points[h].mean(),
        "search_win_human": (rank[h] == 1.0).mean(),
        "final_rel": d["final_rel"], "final_rank": d["final_rank"], "final_points": d["final_points"],
    })

games = sorted({r["game"] for r in rows})
print(f"{len(rows)} decisions, {len(games)} games")
print(f"agree with advice {np.mean([r['agree'] for r in rows]):.1%}, with network top {np.mean([r['agree_top'] for r in rows]):.1%}")
print(f"mean regret per decision: {np.mean([r['regret_points'] for r in rows]):.2f} points, {np.mean([r['regret_rank'] for r in rows]):.3f} rank score")

# Seat level.
KEYS = ("regret_points", "regret_rank", "regret_top_points", "regret_top_a", "regret_top_b")
seats = defaultdict(lambda: {**{key: 0.0 for key in KEYS}, "n": 0})
for r in rows:
    s = seats[(r["game"], r["seat"])]
    for key in KEYS:
        s[key] += r[key]
    s["n"] += 1
    s.update(players=r["players"], elo=r["elo"], final_rel=r["final_rel"], final_rank=r["final_rank"], final_points=r["final_points"])
by_game = defaultdict(list)
for (g, seat), s in seats.items():
    by_game[g].append(s)
for g, ss in by_game.items():
    for key in KEYS:
        mean = np.mean([s[key] for s in ss])
        for s in ss:
            s[key + "_rel"] = s[key] - mean
    for s in ss:
        # As the engine scores it: seats beaten, a tie half, over the other seats.
        others = [o["final_points"] for o in ss if o is not s]
        s["real_rank_score"] = (sum(o < s["final_points"] for o in others) + 0.5 * sum(o == s["final_points"] for o in others)) / len(others)
        s["won"] = s["final_rank"] == 1.0


def slope(xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    x = xs - xs.mean()
    return float((x * (ys - ys.mean())).sum() / (x * x).sum())


def boot_by_game(fn):
    values = []
    gs = list(by_game)
    for _ in range(args.boot):
        pick = rng.choice(len(gs), len(gs))
        ss = [s for i in pick for s in by_game[gs[i]]]
        values.append(fn(ss))
    return np.percentile(values, [2.5, 97.5])


def report(name, key, ykey, ss_filter=lambda s: True):
    ss = [s for g in by_game for s in by_game[g] if ss_filter(s)]
    def fn(sub):
        return slope([s[key] for s in sub if ss_filter(s)], [s[ykey] for s in sub if ss_filter(s)])

    lo, hi = boot_by_game(fn)
    r = np.corrcoef([s[key] for s in ss], [s[ykey] for s in ss])[0, 1]
    print(f"  {name:44s} slope {fn(ss):+.3f} [{lo:+.3f}, {hi:+.3f}]  r {r:+.3f}  seats {len(ss)}")


all_seats = [s for g in by_game for s in by_game[g]]
print(f"\nseats {len(all_seats)}; mean regret per seat-game {np.mean([s['regret_points'] for s in all_seats]):.1f} points "
      f"(vs network top {np.mean([s['regret_top_points'] for s in all_seats]):.1f})")
print("real result against regret relative to the table (expect slope -1 on points):")
report("real rel points ~ advice regret (points)", "regret_points_rel", "final_rel")
report("real rel points ~ top-move regret (points)", "regret_top_points_rel", "final_rel")
report("real rank score ~ advice regret (rank score)", "regret_rank_rel", "real_rank_score")
for p in sorted({s["players"] for s in all_seats}):
    report(f"  {p}p: real rel points ~ advice regret", "regret_points_rel", "final_rel", lambda s, p=p: s["players"] == p)

# Noise in a seat's regret flattens the slope toward 0. The two halves of
# the worlds give two independent estimates; Spearman-Brown turns their
# correlation into the full estimate's reliability.
r_ab = np.corrcoef([s["regret_top_a_rel"] for s in all_seats], [s["regret_top_b_rel"] for s in all_seats])[0, 1]
reliability = 2 * r_ab / (1 + r_ab)
top_slope = slope([s["regret_top_points_rel"] for s in all_seats], [s["final_rel"] for s in all_seats])
print(f"  reliability of a seat's top-move regret {reliability:.2f}: noise-corrected top-move slope {top_slope / reliability:+.3f}")


def split_slopes(ss):
    """Real points against the network-top regret and the search's extra regret, fitted together.

    Both are measured on the second half of the worlds. The second coefficient
    is what the z gate controls: how much of the gain the search claims over
    the network's top move turns up at real tables.
    """
    top = np.array([s["regret_top_b_rel"] for s in ss])
    extra = np.array([s["regret_points_rel"] - s["regret_top_b_rel"] for s in ss])
    y = np.array([s["final_rel"] for s in ss])
    x = np.stack([top - top.mean(), extra - extra.mean()], 1)
    return np.linalg.lstsq(x, y - y.mean(), rcond=None)[0]


coef = split_slopes(all_seats)
gs = list(by_game)
draws = np.array([split_slopes([s for i in rng.choice(len(gs), len(gs)) for s in by_game[gs[i]]]) for _ in range(args.boot)])
lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
print(f"  fitted together: network-top regret {coef[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}], "
      f"search's extra regret {coef[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")

print("\nseats by regret relative to the table (quintiles):")
xs = np.array([s["regret_points_rel"] for s in all_seats])
edges = np.quantile(xs, [0, 0.2, 0.4, 0.6, 0.8, 1])
for lo, hi in itertools.pairwise(edges):
    ss = [s for s in all_seats if lo <= s["regret_points_rel"] <= hi]
    print(f"  regret rel {lo:+6.1f} .. {hi:+6.1f}: real rel points {np.mean([s['final_rel'] for s in ss]):+5.1f}  "
          f"win {np.mean([s['won'] for s in ss]):.0%}  seats {len(ss)}")

print("\nby rating (per decision):")
bands = [(0, 1400), (1400, 1500), (1500, 1600), (1600, 1700), (1700, 9999)]
for lo, hi in bands:
    rs = [r for r in rows if lo <= r["elo"] < hi]
    if rs:
        print(f"  {lo}-{hi if hi < 9999 else ''}: agree {np.mean([r['agree'] for r in rs]):.1%}  regret {np.mean([r['regret_points'] for r in rs]):.2f} points/decision  "
              f"seat-game {18 * np.mean([r['regret_points'] for r in rs]):.1f}  decisions {len(rs)}")

print("\nby turn of the age (per decision):")
for t in range(6):
    rs = [r for r in rows if r["turn"] % 6 == t]  # 18 turns, 6 per age; a step index can drift with Babylon/Halikarnassos steps
    print(f"  turn {t + 1}: agree {np.mean([r['agree'] for r in rs]):.1%}  regret {np.mean([r['regret_points'] for r in rs]):.2f}")

print("\ncalibration: real rank score against the network's value and the search's estimate for the move played")
for name, key in (("network value", "value"), ("search rank (human move)", "search_rank_human")):
    xs = np.array([r[key] for r in rows])
    ys = np.array([(r["players"] - r["final_rank"]) / (r["players"] - 1) for r in rows])
    print(f"  {name}: r {np.corrcoef(xs, ys)[0, 1]:+.3f}, mean predicted {xs.mean():.3f} vs real {ys.mean():.3f}")
    edges = np.quantile(xs, np.linspace(0, 1, 6))
    for lo, hi in itertools.pairwise(edges):
        m = (xs >= lo) & (xs <= hi)
        print(f"    predicted {lo:.2f}-{hi:.2f}: mean predicted {xs[m].mean():.3f}  real {ys[m].mean():.3f}")


def platt_fit(p, y, worlds, steps=4000):
    """Fit win = sigmoid(a * logit(p) + b) by gradient descent on log-loss.

    p is a share of worlds, so it is clipped half a world from 0 and 1
    before the logit.
    """
    p = np.clip(p, 0.5 / worlds, 1 - 0.5 / worlds)
    x = np.log(p / (1 - p))
    a, b = 1.0, 0.0
    for _ in range(steps):
        q = 1 / (1 + np.exp(-(a * x + b)))
        a -= 0.5 * np.mean((q - y) * x)
        b -= 0.5 * np.mean(q - y)
    return a, b


def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


# The app shows each move's win chance: the share of worlds it finished first.
# Fit a two-number map on odd games and score it on even games.
print("\nwin chance shown for the move played, against whether that seat won")
worlds = len(decisions[0]["rank"][0])
shown = np.array([r["search_win_human"] for r in rows])
won = np.array([float(r["final_rank"] == 1.0) for r in rows])
odd = np.array([r["game"] % 2 == 1 for r in rows])
a, b = platt_fit(shown[odd], won[odd], worlds)
clipped = np.clip(shown[~odd], 0.5 / worlds, 1 - 0.5 / worlds)
mapped = 1 / (1 + np.exp(-(a * np.log(clipped / (1 - clipped)) + b)))
print(f"  mean shown {shown.mean():.3f}, real win rate {won.mean():.3f}")
print(f"  fitted on odd games: win = sigmoid({a:.3f} logit(shown) {b:+.3f}); "
      f"even games log-loss {log_loss(shown[~odd], won[~odd]):.4f} raw, {log_loss(mapped, won[~odd]):.4f} mapped")
