"""The app's BGA rating estimated from real val tables, not from the user's own games.

Two parts, both on an exported split (base-v2 val, 1000 base-game tables
with each seat's BGA rating; never test):

1. Does BGA's Elo hold on these tables? Every pair of rated seats: the real
   pairwise score against the rating gap, the scale that fits best (BGA
   uses 400), and each rating band's performance rating against its mean.
2. What would a seat that followed the app's advice have scored?
   ``real_regret judge`` played out every decision of these games; a seat's
   regret is what the search says the advice was worth over the person's
   moves. Only part of it shows up at real tables (EXPERIMENTS.md, c1-c3),
   so a seat's real points are raised by the transfer times its regret,
   fitted on the same seats as real points relative to the table against
   regret against the advice relative to the table. One rate: the search's
   extra over the network's top move is Q(advice) - Q(top) whatever the
   person played, so a rate of its own would measure which positions the
   search disagrees in, not what following it is worth (outside review #3;
   two rates read 1689, one 1694). The raised seat meets its table's real
   points and real ratings; its performance rating is the estimate. The
   bootstrap resamples games and refits the transfer in every draw.
   A seat's regret is a sum of search means over a few dozen worlds, so
   part of its spread across seats is sampling noise, which biases the
   fitted transfer towards zero. The corrected row subtracts each regret's
   sampling covariance (from the spread over worlds) from the fit, the
   standard errors-in-variables correction.

Observational: the transfer is a regression across seats, the other seats'
points are held as they were, and the judged moves are the person's, from
the person's positions. Prints aggregates only.

    cd python && uv run python -m py7wonders_ml.val_rating GAMES.json.gz REGRET.json [--advisor top8@256]

``--advisor`` reads a wide judge's file (``real_regret judge
--pick-candidates``): the advice is that pick variant's, and every one of
the ruler's worlds measures the regrets. Without it the advice is picked on
the first half of the worlds and measured on the second. An advisor ``K@W``
or ``K@WzG`` (e.g. ``4@128z1.5``) is picked from the saved pick statistics
in place of a named variant: the best mean of the network's top K after W
worlds, if it beats the top move at paired z > G (default ``--z``).
``--ruler held`` reads the held-out ruler (``real_regret --ruler-rollouts``).
``--proven`` keeps the advisor to moves the log shows were open: a build
only of a card the log proves in the hand (``real_regret``'s ``proven``),
and the network's top move is its first such move. Spectator logs hide
face-down cards, which the replay guesses, so without it the advice may
build a card the person never held.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .own_rating import RATING_SCALE, performance_weighted

BANDS = ((0, 1400), (1400, 1500), (1500, 1600), (1600, 1700), (1700, 1800), (1800, 9999))
SCALES = np.arange(100.0, 2001.0, 10.0)


def main() -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.val_rating")
    ap.add_argument("games", type=Path, help="real_regret export of the split (e.g. base-v2-val-games.json.gz)")
    ap.add_argument("regret", type=Path, help="real_regret judge output on those games: its folder, or one file")
    ap.add_argument("--z", type=float, default=1.0, help="the app's gate (real_regret_analysis --z)")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--advisor", help="a wide judge's pick variant, e.g. top8@256, or K@W[zG] from its pick statistics")
    ap.add_argument("--ruler", choices=("main", "held"), default="main", help="held: the wide judge's held-out ruler")
    ap.add_argument("--proven", action="store_true", help="the advisor builds only cards the log proves in the hand")
    args = ap.parse_args()
    assert args.advisor or (args.ruler == "main" and not args.proven), "--ruler held and --proven read a wide judge's file"

    with gzip.open(args.games, "rt") as f:
        exported = json.load(f)
    assert exported["split"] in ("train", "val", "synthetic"), "the test split is sealed"
    games = exported["games"]
    rng = np.random.default_rng(0)
    pairs = rated_pairs(games)
    print(f"{len(games)} tables, {len(pairs)} rated pairs")
    elo_check(pairs, rng, args.boot)
    regrets, noise = seat_regrets(args.regret, args.z, args.advisor, args.ruler, args.proven)
    seats = seat_table(games, regrets, noise)
    counterfactual(seats, rng, args.boot)


def rated_pairs(games: list[dict]) -> np.ndarray:
    """One row per ordered pair of rated seats: game index, seat rating, opponent rating, score, players."""
    rows = []
    for index, game in enumerate(games):
        if game is None:
            continue  # a padded slot: synthetic_val numbers its parts' games across one list
        elo, scores = game["elo"], game["scores"]
        for i, a in enumerate(scores):
            for j, b in enumerate(scores):
                if i != j and elo[i] > 0 and elo[j] > 0:
                    rows.append((index, elo[i], elo[j], 1.0 if a > b else 0.5 if a == b else 0.0, len(scores)))
    return np.array(rows, float)


def expected(gap: np.ndarray, scale: float = RATING_SCALE) -> np.ndarray:
    return 1 / (1 + 10 ** (-gap / scale))


def elo_check(pairs: np.ndarray, rng, boot: int) -> None:
    game, own, opponent, score = pairs[:, 0].astype(int), pairs[:, 1], pairs[:, 2], pairs[:, 3]
    gap = own - opponent
    seat_elo = np.unique(pairs[:, [0, 1]], axis=0)[:, 1]  # close enough: a game's seats rarely share a rating
    print(f"seat ratings: mean {seat_elo.mean():.0f}, 90th pct {np.percentile(seat_elo, 90):.0f}, "
          f"99th {np.percentile(seat_elo, 99):.0f}, max {seat_elo.max():.0f}, at 1800+ {(seat_elo >= 1800).sum()}")
    clipped = np.clip(score, 1e-9, 1 - 1e-9)
    likelihood = [(clipped * np.log(expected(gap, s)) + (1 - clipped) * np.log(expected(-gap, s))).sum() for s in SCALES]
    print(f"\nElo curve: best-fitting scale {SCALES[int(np.argmax(likelihood))]:.0f} (BGA uses {RATING_SCALE:.0f})")
    for low, high in ((0, 50), (50, 100), (100, 200), (200, 300), (300, 9999)):
        m = (gap >= low) & (gap < high)
        print(f"  gap {low:3d}-{high if high < 9999 else '':4}: expected {expected(gap[m]).mean():.3f}  real {score[m].mean():.3f}  pairs {m.sum() // 1}")
    print("\nperformance rating by rating band (bootstrap by game, 95%):")
    games = int(game.max()) + 1
    for low, high in BANDS:
        m = (own >= low) & (own < high)
        if not m.any():
            continue
        point = performance_weighted(score[m], opponent[m], np.ones(m.sum()))
        draws = []
        for _ in range(boot):
            weights = np.bincount(rng.choice(games, games), minlength=games)[game[m]].astype(float)
            if weights.sum() > 0:
                draws.append(performance_weighted(score[m], opponent[m], weights))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        print(f"  {low}-{high if high < 9999 else '':4}: mean rating {own[m].mean():.0f}  performance {point:.0f} [{lo:.0f}, {hi:.0f}]  "
              f"opponents {opponent[m].mean():.0f}  pairs {m.sum()}")


def stream_decisions(path: Path) -> Iterator[dict]:
    """The judge output's decisions one at a time; the whole list as objects would not fit in 4 GB.

    ``path`` is the judge's folder, one file per game, or a single file, as runs before 2026-12-23 wrote."""
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        assert files, f"no judged games in {path}"
        for file in files:
            yield from stream_decisions(file)
        return
    text = path.read_text()
    marker = '"decisions": ['
    position = text.index(marker) + len(marker)
    decoder = json.JSONDecoder()
    while True:
        while text[position] in " ,\n":
            position += 1
        if text[position] == "]":
            return
        decision, position = decoder.raw_decode(text, position)
        yield decision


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


def seat_regrets(
    path: Path, z_min: float, advisor: str | None = None, ruler: str = "main", proven: bool = False
) -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Per (game number, seat): summed regret against the network's top move
    and against the advice, and the sampling covariance [2, 2] of the
    regret against the top move and the advice's extra over it.

    Cross-fitted like real_regret_analysis: the advice is picked on the
    first half of the worlds, and both regrets are measured on the second.
    With ``advisor`` the wide judge picked the advice on worlds of its own,
    so all of the ruler's worlds measure.
    """
    regrets: dict[tuple[int, int], np.ndarray] = {}
    noise: dict[tuple[int, int], np.ndarray] = {}
    for d in stream_decisions(path):
        rank, points = np.array(d["rank"]), np.array(d["points"])
        network_top = d["top"]
        if advisor is None:
            assert "advice" not in d, "a wide judge's file needs --advisor"
            half = rank.shape[1] // 2
            advice = advice_index(rank[:, :half], points[:, :half], d["top"], z_min)
            later = points[:, half:]
        else:
            if advisor in d["advice"] and not proven:
                advice = d["advice"][advisor]
            else:
                network_top, advice = picked_advice(d, advisor, z_min, proven)
            later = np.array(d["held_points"]) if ruler == "held" else points
        worlds = later.shape[1]
        assert worlds >= 2, "a sampling covariance needs two worlds"
        human = d["human"]
        top = np.zeros(worlds) if network_top in d["played_set"] else later[network_top] - later[human]
        advised = np.zeros(worlds) if advice in d["played_set"] else later[advice] - later[human]
        key = (d["game"], d["seat"])
        regrets[key] = regrets.get(key, np.zeros(2)) + (top.mean(), advised.mean())
        noise[key] = noise.get(key, np.zeros((2, 2))) + np.cov(np.stack([top, advised - top])) / worlds
    return regrets, noise


def picked_advice(d: dict, advisor: str, z_min: float, proven: bool) -> tuple[int, int]:
    """The network's top move and the advice, as indices into the
    decision's ``searched``, for advisor ``K@W[zG]`` from the wide judge's
    pick statistics; with ``proven`` only among moves the log shows open."""
    breadth, _, rest = advisor.removeprefix("top").partition("@")
    worlds, _, gate = rest.partition("z")
    stats = d["pick_stats"][worlds]
    mean, cov = np.array(stats["mean"]), np.array(stats["cov"])
    pick = d["pick"]  # the network's order: pick[0] is its top move
    assert pick[0] == d["top"], "the pick starts at the network's top move"
    open_ = [i for i in range(min(int(breadth), len(pick))) if not proven or opened(d, pick[i])]
    if not open_:
        open_ = [0]  # no move of the top K is proven: the network's own top move stands
    first = open_[0]
    best = max(open_, key=lambda i: mean[i])
    if best == first:
        return pick[first], pick[first]
    variance = cov[best, best] + cov[first, first] - 2 * cov[best, first]
    z = (mean[best] - mean[first]) / max(np.sqrt(max(variance, 0.0) / int(worlds)), 1e-12)
    return pick[first], pick[best] if z > (float(gate) if gate else z_min) else pick[first]


def opened(d: dict, move: int) -> bool:
    """Whether the log shows ``move`` was open: any wonder stage or
    discard (some card went that way), or a build of a proven card."""
    return d["moves"][move]["kind"] != "build" or d["proven"][move]


def seat_table(games: list[dict], regrets: dict[tuple[int, int], np.ndarray], noise: dict[tuple[int, int], np.ndarray]) -> dict[str, np.ndarray]:
    """Every seat of every judged game, with its regrets relative to its
    table and their sampling covariance (top, extra) after that centring."""
    judged = sorted({number for number, _ in regrets})
    rows = []
    for number in judged:
        game = games[number - 1]  # judge numbers games from 1 (no --skip in these runs)
        scores = np.array(game["scores"], float)
        players = len(scores)
        regret = np.array([regrets.get((number, seat), np.zeros(2)) for seat in range(players)])
        relative = regret - regret.mean(0)
        covariance = np.array([noise.get((number, seat), np.zeros((2, 2))) for seat in range(players)])
        for seat, points in enumerate(scores):
            # x_k - mean_j x_j, the x_j independent: (1 - 2/N) C_k + sum_j C_j / N^2
            centred = (1 - 2 / players) * covariance[seat] + covariance.sum(0) / players**2
            rows.append((number - 1, players, game["elo"][seat], points, points - scores.mean(), *regret[seat], *relative[seat],
                         centred[0, 0], centred[1, 1], centred[0, 1]))
    table = np.array(rows, float)
    names = ("game", "players", "elo", "points", "points_rel", "top", "advice", "top_rel", "advice_rel",
             "noise_top", "noise_extra", "noise_both")
    print(f"\njudged tables {len(judged)}, seats {len(table)}; mean seat-game regret {table[:, 5].mean():.1f} points "
          f"against the network's top move, {table[:, 6].mean():.1f} against the advice")
    return {name: table[:, i] for i, name in enumerate(names)}


def transfer(seats: dict[str, np.ndarray], weights: np.ndarray, corrected: bool) -> np.ndarray:
    """Real points per point of regret against the advice, weighted, as
    the rates of (network top, search's extra): one rate, both the same
    (see the module's notes). ``corrected`` takes the regret's sampling
    noise out of its variance first."""
    x = seats["advice_rel"]
    y = seats["points_rel"]
    w = weights / weights.sum()
    xc = x - w @ x
    yc = y - w @ y
    variance = w @ (xc * xc)
    if corrected:
        # advice = top + extra, so its noise is theirs plus twice their covariance.
        variance -= w @ (seats["noise_top"] + seats["noise_extra"] + 2 * seats["noise_both"])
        assert variance > 0, "the regret's noise exceeds its spread"
    rate = -(w @ (xc * yc)) / variance
    return np.array([rate, rate])


def counterfactual(seats: dict[str, np.ndarray], rng, boot: int) -> None:
    pairs = seat_pairs(seats)
    games = int(seats["game"].max()) + 1
    ones = np.ones(len(seats["game"]))
    rates, fixed = transfer(seats, ones, corrected=False), transfer(seats, ones, corrected=True)
    print(f"transfer to real points: {rates[0]:.2f} per point of regret; corrected for the regret's noise: {fixed[0]:.2f}")
    groups = [("all", np.ones(len(pairs["seat"]), bool))] + [
        (f"{p}p", pairs["players"] == p) for p in sorted(set(pairs["players"].astype(int)))
    ]
    variants = ("people as played", "network top", "advice", "advice, noise-corrected", "advice at full credit")
    point = ratings(seats, pairs, groups, rates, fixed, ones)
    draws = []
    for _ in range(boot):
        weights = np.bincount(rng.choice(games, games), minlength=games)[seats["game"].astype(int)].astype(float)
        draws.append(ratings(seats, pairs, groups, transfer(seats, weights, False), transfer(seats, weights, True), weights))
    low, high = np.nanpercentile(np.array(draws), [2.5, 97.5], axis=0)
    print("\nperformance rating of a seat that played as below, against its table's real points and ratings (95%):")
    print(f"  {'':22s}" + "".join(f"{name:>20s}" for name, _ in groups))
    for v, variant in enumerate(variants):
        cells = "".join(f"{point[v, g]:7.0f} [{low[v, g]:4.0f},{high[v, g]:5.0f}]" for g in range(len(groups)))
        print(f"  {variant:22s}{cells}")
    print("  pairs " + "  ".join(f"{name} {m.sum()}" for name, m in groups))


def seat_pairs(seats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One row per (seat, rated opponent at its table)."""
    rows = []
    by_game: dict[int, list[int]] = {}
    for index, game in enumerate(seats["game"].astype(int)):
        by_game.setdefault(game, []).append(index)
    for members in by_game.values():
        for s in members:
            for o in members:
                if s != o and seats["elo"][o] > 0:
                    rows.append((s, seats["points"][o], seats["elo"][o], seats["players"][s]))
    table = np.array(rows, float)
    return {"seat": table[:, 0].astype(int), "opponent_points": table[:, 1], "opponent_elo": table[:, 2], "players": table[:, 3]}


def ratings(seats, pairs, groups, rates, fixed, weights) -> np.ndarray:
    """Performance rating per variant (rows) and group (columns) for one
    set of game weights, at the fitted and the noise-corrected transfer."""
    raises = (
        np.zeros(len(seats["points"])),
        rates[0] * seats["top"],
        rates[0] * seats["top"] + rates[1] * (seats["advice"] - seats["top"]),
        fixed[0] * seats["top"] + fixed[1] * (seats["advice"] - seats["top"]),
        seats["advice"],
    )
    s = pairs["seat"]
    out = np.zeros((len(raises), len(groups)))
    for v, raise_ in enumerate(raises):
        mine = seats["points"][s] + raise_[s]
        score = (mine > pairs["opponent_points"]) + 0.5 * (mine == pairs["opponent_points"])
        for g, (_, mask) in enumerate(groups):
            if weights[s][mask].sum() == 0:
                out[v, g] = np.nan  # a bootstrap draw without this group's tables (a rare player count)
                continue
            out[v, g] = performance_weighted(score[mask], pairs["opponent_elo"][mask], weights[s][mask])
    return out


if __name__ == "__main__":
    main()
