"""Does a people model with search predict real moves better than the people model alone?

At every val decision, ``real_regret judge`` plays out the person's move and
y5's top moves (S) in its worlds. Within S this compares P(real move) under
the people model, the piKL prior (people + 0.05 x strong logits), and
people x exp(Q / lambda), Q a move's mean rank score in the playouts, with
the weights fitted on odd games and scored on even ones. Only decisions where
the person's move was among y5's top 4 count, so S does not depend on what
the person did. Prints aggregates only.

    cd python && uv run python -m py7wonders_ml.real_regret_people \
        --regret c1=REGRET.json c2=REGRET.json --games GAMES.json.gz \
        --people ../checkpoints_hub/pf2-b-e120/best.pt \
        --strong ../checkpoints_hub/big-ppo-shaping-2/best.pt --work ../runs/people-search

The regret files are big (150-180 MB of JSON); each is read once and kept as
a small npz in ``--work``.
"""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from py7wonders_ml import action_net, bga_games, resources
from py7wonders_ml.tracker_api import network_moves
from py7wonders_ml.val_rating import stream_decisions

WIDTH = 5  # y5's top 4 plus the person's move
TOP = 4  # real_regret's --candidates in the runs this reads
HALF_WORLDS = 32  # Q from the first half of the worlds: how much playout noise flattens the fit


def main(argv: list[str] | None = None) -> None:
    resources.apply_limits()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--regret", nargs="+", required=True, help="NAME=PATH of real_regret judge outputs (same games, same --candidates 4)")
    ap.add_argument("--games", required=True, help="the games file they judged")
    ap.add_argument("--people", required=True, help="the people model")
    ap.add_argument("--strong", required=True, help="the strong network (piKL's anchor)")
    ap.add_argument("--work", required=True, help="a directory for the compact arrays")
    args = ap.parse_args(argv)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    sources = dict(item.split("=", 1) for item in args.regret)
    for name, path in sources.items():
        if not (work / f"{name}.npz").exists():
            compact(Path(path), work / f"{name}.npz")
    if not (work / "people.npz").exists():
        people(args, [work / f"{name}.npz" for name in sources], work / "people.npz")
    fit(work, list(sources))


def compact(source: Path, target: Path) -> None:
    """The fields ``fit`` reads from one regret file, padded to ``WIDTH`` moves."""
    decisions = list(stream_decisions(source))
    n = len(decisions)
    key = np.zeros((n, 3), np.int64)
    searched = np.full((n, WIDTH), -1, np.int64)
    q = np.full((n, WIDTH), np.nan)
    q_half = np.full((n, WIDTH), np.nan)  # from the first HALF_WORLDS worlds
    elo = np.zeros(n)
    human = np.zeros(n, np.int64)
    players = np.zeros(n, np.int64)
    for i, d in enumerate(decisions):
        key[i] = (d["game"], d["seat"], d["turn"])
        m = len(d["searched"])
        searched[i, :m] = d["searched"]
        rank = np.array(d["rank"])
        q[i, :m] = rank.mean(1)
        q_half[i, :m] = rank[:, :HALF_WORLDS].mean(1)
        elo[i] = d["elo"] or np.nan
        human[i] = d["human"]
        players[i] = d["players"]
    del decisions
    np.savez(target, key=key, searched=searched, q=q, q_half=q_half, elo=elo, human=human, players=players)
    print(f"{source}: {n} decisions in {len(np.unique(key[:, 0]))} games", flush=True)


def people(args, compacted: list[Path], target: Path) -> None:
    """log p_people and log p_strong of every searched move, for every source's decisions."""
    models = [action_net.load(args.people).eval(), action_net.load(args.strong).eval()]
    # The searched indices number y5's move list, which depends only on the payment mode.
    assert action_net.plays_canonical(models[0]) == action_net.plays_canonical(models[1]), "one move list for both"
    wanted = {}
    for s in (np.load(path) for path in compacted):
        for (game, seat, turn), row in zip(s["key"], s["searched"]):
            wanted.setdefault((int(game), int(turn)), {})[int(seat)] = row
    with gzip.open(args.games, "rt") as f:
        exported = json.load(f)
    assert exported["split"] != "test", "test is sealed"
    games = exported["games"]
    out_key, out_lp = [], []
    for (game_number, turn), seats in sorted(wanted.items()):
        game = games[game_number - 1]
        state = bga_games.replay(game, before=turn)
        players = len(game["wonders"])
        step = game["steps"][turn]
        acting = [p["seat"] for p in step["plays"] if p["seat"] not in game["skipped"]]
        logp = []
        for model in models:
            _, moves = network_moves(model, state, players, acting)
            logp.append({seat: np.log(np.maximum([a["probability"] for a in moves[seat][0]], 1e-30)) for seat in seats})
        for seat, row in seats.items():
            idx = row[row >= 0]
            lp = np.full((2, WIDTH), np.nan)
            for j in range(2):
                lp[j, : len(idx)] = logp[j][seat][idx]
            out_key.append((game_number, seat, turn))
            out_lp.append(lp)
    np.savez(target, key=np.array(out_key), lp=np.array(out_lp))
    print("people probabilities for", len(out_key), "decisions", flush=True)


def fit(work: Path, names: list[str]) -> None:
    lp_all = np.load(work / "people.npz")
    index = {tuple(k): i for i, k in enumerate(lp_all["key"].tolist())}
    sources = {name: np.load(work / f"{name}.npz") for name in names}
    # The same decisions for every source, so their Q compare fairly.
    common = set.intersection(*({tuple(k) for k in s["key"].tolist()} for s in sources.values()))
    print(f"decisions judged by every source: {len(common)}")
    for name, s in sources.items():
        keys = s["key"].tolist()
        rows = np.array([i for i, k in enumerate(keys) if tuple(k) in common])
        size = (s["searched"][rows] >= 0).sum(1)
        clean = rows[size <= TOP]  # the person's move was among y5's top 4
        lp = lp_all["lp"][[index[tuple(keys[i])] for i in clean]]
        q = s["q"][clean]
        valid = ~np.isnan(q)
        human = s["human"][clean]
        odd = s["key"][clean, 0] % 2 == 1
        features = {"ppl": np.nan_to_num(lp[:, 0]), "strong": np.nan_to_num(lp[:, 1]), "q": np.nan_to_num(q), "q32": np.nan_to_num(s["q_half"][clean])}
        print(f"\n{name}: {len(clean)} of {len(rows)} decisions with the person's move in y5's top {TOP}")
        report(features, valid, human, odd)
        elo = s["elo"][clean]
        edges = np.nanquantile(elo, [0, 1 / 3, 2 / 3, 1])
        for low, high in itertools.pairwise(edges):
            band = (elo >= low) & (elo <= high)
            w = fit_weights({k: v[band] for k, v in features.items()}, valid[band], human[band], ["ppl", "q"], [1.0, 1.0])
            print(f"  rating {low:.0f}-{high:.0f}: {band.sum()} decisions, fit {w[0]:.2f} ppl + Q/{1 / w[1]:.3f}")


def nll(logits: torch.Tensor, valid: torch.Tensor, human: torch.Tensor) -> torch.Tensor:
    logits = logits.masked_fill(~valid, -1e9)
    return -(logits.log_softmax(1).gather(1, human[:, None])).mean()


def fit_weights(features: dict, valid, human, terms: list[str], init: list[float]):
    """Weights w minimising the NLL of softmax(sum w_i * feature_i) over S."""
    f = {k: torch.tensor(v, dtype=torch.float64) for k, v in features.items()}
    v, h = torch.tensor(valid), torch.tensor(human)
    w = torch.tensor(init, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll(sum(w[i] * f[t] for i, t in enumerate(terms)), v, h)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def report(features: dict, valid: np.ndarray, human: np.ndarray, odd: np.ndarray) -> None:
    f = {k: torch.tensor(v, dtype=torch.float64) for k, v in features.items()}
    v = torch.tensor(valid)
    h = torch.tensor(human)
    train, test = torch.tensor(odd), torch.tensor(~odd)

    def score(logits, mask):
        masked = logits[mask].masked_fill(~v[mask], -1e9)
        top1 = (masked.argmax(1) == h[mask]).double().mean().item()
        return nll(logits[mask], v[mask], h[mask]).item(), top1

    def fitted(terms: list[str], init: list[float]):
        w = fit_weights({k: x[odd] for k, x in features.items()}, valid[odd], human[odd], terms, init)
        return w, sum(w[i] * f[t] for i, t in enumerate(terms))

    # The uniform model breaks ties at random, or its top-1 would favour S's first move.
    rows = [("uniform over S", torch.rand(f["q"].shape, dtype=torch.float64) * 1e-6), ("people", f["ppl"]), ("piKL prior (ppl + 0.05 strong)", f["ppl"] + 0.05 * f["strong"])]
    for lam in (0.3, 0.1, 0.05, 0.03):
        rows.append((f"people + Q/{lam}", f["ppl"] + f["q"] / lam))
    w, logits = fitted(["ppl"], [1.0])
    rows.append((f"fit: people at T={1 / w[0]:.2f}", logits))
    w, logits = fitted(["ppl", "q"], [1.0, 1.0])
    rows.append((f"fit: {w[0]:.2f} ppl + Q/{1 / w[1]:.3f}" if w[1] > 0 else f"fit: {w[0]:.2f} ppl + {w[1]:.2f} Q", logits))
    w, logits = fitted(["ppl", "strong", "q"], [1.0, 0.05, 1.0])
    rows.append((f"fit: {w[0]:.2f} ppl + {w[1]:.3f} strong + {w[2]:.1f} Q", logits))
    w, logits = fitted(["ppl", "q32"], [1.0, 1.0])
    rows.append((f"fit, 32 worlds: {w[0]:.2f} ppl + Q/{1 / w[1]:.3f}", logits))
    w, logits = fitted(["q"], [1.0])
    rows.append((f"search alone: softmax(Q/{1 / w[0]:.3f})", logits))
    print(f"  {'model':45s} {'NLL even':>9s} {'top-1':>7s}   (fitted on {int(train.sum())} odd-game, scored on {int(test.sum())} even-game decisions)")
    for label, logits in rows:
        loss, top1 = score(logits, test)
        print(f"  {label:45s} {loss:9.4f} {100 * top1:6.1f}%")


if __name__ == "__main__":
    main()
