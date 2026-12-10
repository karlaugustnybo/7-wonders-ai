"""Simple baselines for predicting people's moves, scored like ``people fit``.

    cd python && uv run python -m py7wonders_ml.people_baselines \\
        --train people/bga-v3.pt --test people/bga-new.pt --half 1 \\
        --network people-b3=PATH

Every model scores each legal action; a decision's probabilities are a
softmax over its actions, and the loss is -log P(played set), as in
``people``. Each one shows how much a fancier model buys:

- ``uniform``: every legal action alike.
- ``popularity``: one weight per (card, kind), a conditional logit.
- ``logit``: popularity plus a linear score of the action features.
- ``trees``: gradient-boosted trees on the action features, the card and the
  observation, fitted pointwise (was this action played?) and turned into a
  softmax per decision with a temperature fitted on the validation games.
- each ``--network``, and the even mixture of its probabilities with the trees'.

Top-1 splits ties evenly: the labeller lists the built card first among a
hand's builds, so taking the first of tied actions would leak the answer.
The models train on ``--half`` of the train shards (-1 for both), and every
``--heldout-every``-th game picks the epoch and the temperature.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from . import action_net
from .people import load_shards
from .trainer import Rows, width_groups

KINDS = 4  # the action features start with a one-hot kind: build, wonder, discard, Babel tile
CARD_IDS = 81  # card id + 1; 0 pads
TEMPERATURES = np.geomspace(0.05, 20.0, 120)
LINEAR_EPOCHS_MAX = 2000
PATIENCE = 30


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    train_rows, train_labels = load_shards(args.train)
    test, test_labels = load_shards(args.test)
    mine = np.ones(len(train_rows), bool) if args.half < 0 else train_labels["half"] == args.half
    heldout = train_labels["game_key"] % args.heldout_every == 0
    fit, val = Decisions(select(train_rows, mine & ~heldout)), Decisions(select(train_rows, mine & heldout))
    strong = test_labels["elo"] >= args.elo_strong
    tests = {"all": Decisions(test), f"{args.elo_strong}+": Decisions(select(test, strong))}
    print(f"baselines: {len(fit)} fit, {len(val)} validation, {len(test)} test decisions ({int(strong.sum())} rated {args.elo_strong}+)", flush=True)

    report("uniform", {name: torch.zeros(d.actions) for name, d in tests.items()}, tests)
    for name, model in (("popularity", Popularity()), ("logit", Logit(fit.rows.action_features.shape[1]))):
        train_linear(model, fit, val)
        with torch.no_grad():
            report(name, {k: model(d) for k, d in tests.items()}, tests)
    trees, temperature = train_trees(fit, val, args.seed)
    tree_scores = {k: torch.from_numpy(trees.decision_function(tree_inputs(d))).float() / temperature for k, d in tests.items()}
    report(f"trees ({trees.n_iter_} trees, T {temperature:.2f})", tree_scores, tests)
    for spec in args.network:
        name, path = spec.split("=", 1)
        net = action_net.load(path).eval()
        scores = {k: network_scores(net, d) for k, d in tests.items()}
        report(name, scores, tests)
        mixed = {k: mixture(scores[k], tree_scores[k], d) for k, d in tests.items()}
        report(f"{name} + trees", mixed, tests)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="label shards (people_label) to fit on")
    ap.add_argument("--test", nargs="+", required=True, help="label shards to score on, from tables the train shards lack")
    ap.add_argument("--half", type=int, choices=[-1, 0, 1], default=-1, help="the train tables to fit on (-1: both)")
    ap.add_argument("--heldout-every", type=int, default=10)
    ap.add_argument("--elo-strong", type=int, default=1600, help="also report decisions by players rated at least this")
    ap.add_argument("--network", nargs="*", default=[], metavar="NAME=PATH", help="people networks to score and mix with the trees")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def select(rows: Rows, mask: np.ndarray) -> Rows:
    return rows.select(torch.from_numpy(np.nonzero(mask)[0]))


class Decisions:
    """Rows with the flat-to-padded layout every score needs: scores are flat
    (one per action, in ``Rows`` order) and pad to [decisions, widest]."""

    def __init__(self, rows: Rows):
        self.rows = rows
        self.actions = len(rows.action_ids)
        slots = torch.arange(int(rows.counts.max()))
        self.valid = slots[None, :] < rows.counts[:, None]
        self.positions = (rows.offsets[:, None] + slots[None, :]).clamp(max=self.actions - 1)
        self.played = (rows.policy_target[self.positions] > 0) & self.valid
        self.kind = rows.action_features[:, :KINDS].float().argmax(1)
        self.decision = torch.repeat_interleave(torch.arange(len(rows)), rows.counts)
        assert bool((self.played.sum(1) > 0).all()), "a decision without a played move"

    def __len__(self) -> int:
        return len(self.rows)

    def log_probs(self, scores: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(scores[self.positions].masked_fill(~self.valid, -math.inf), dim=1)

    def loss(self, scores: torch.Tensor) -> torch.Tensor:
        """-log P(played set) per decision."""
        return -torch.logsumexp(self.log_probs(scores).masked_fill(~self.played, -math.inf), dim=1)

    def top1(self, scores: torch.Tensor) -> float:
        padded = scores[self.positions].masked_fill(~self.valid, -math.inf)
        best = padded == padded.max(1, keepdim=True).values
        return float(((best & self.played).sum(1) / best.sum(1)).mean())


class Popularity(torch.nn.Module):
    """How often people take each card in each way, whatever the position."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Embedding(CARD_IDS * KINDS, 1)
        torch.nn.init.zeros_(self.weight.weight)

    def forward(self, d: Decisions) -> torch.Tensor:
        return self.weight(d.rows.action_ids * KINDS + d.kind).squeeze(1)


class Logit(Popularity):
    """Popularity plus a linear score of what the action gains and costs."""

    def __init__(self, features: int):
        super().__init__()
        self.linear = torch.nn.Linear(features, 1, bias=False)
        torch.nn.init.zeros_(self.linear.weight)

    def forward(self, d: Decisions) -> torch.Tensor:
        return super().forward(d) + self.linear(d.rows.action_features.float()).squeeze(1)


def train_linear(model: torch.nn.Module, fit: Decisions, val: Decisions) -> None:
    """Full-batch Adam with a little weight decay, stopped on the validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=1e-4)
    best, best_state, since = math.inf, None, 0
    for _ in range(LINEAR_EPOCHS_MAX):
        loss = fit.loss(model(fit)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val_loss = float(val.loss(model(val)).mean())
        if val_loss < best - 1e-5:
            best, best_state, since = val_loss, {k: t.clone() for k, t in model.state_dict().items()}, 0
            continue
        since += 1
        if since >= PATIENCE:
            break
    model.load_state_dict(best_state)


def tree_inputs(d: Decisions) -> np.ndarray:
    """One row per action: its features, its card (categorical) and its decision's observation."""
    rows = d.rows
    return np.concatenate(
        [rows.action_features.float().numpy(), rows.action_ids.numpy()[:, None].astype(np.float32), rows.obs[d.decision].numpy()],
        axis=1,
    )


def train_trees(fit: Decisions, val: Decisions, seed: int) -> tuple[HistGradientBoostingClassifier, float]:
    played = (fit.rows.policy_target > 0).numpy()
    # A decision with k played moves (an unseen wonder or discard card) weighs each 1/k.
    k = np.bincount(fit.decision.numpy(), weights=played)[fit.decision.numpy()]
    weight = np.where(played, 1.0 / k, 1.0)
    trees = HistGradientBoostingClassifier(
        max_iter=1000,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=[fit.rows.action_features.shape[1]],
        early_stopping=True,
        n_iter_no_change=PATIENCE,
        random_state=seed,
    )
    trees.fit(tree_inputs(fit), played.astype(int), sample_weight=weight, X_val=tree_inputs(val), y_val=(val.rows.policy_target > 0).numpy().astype(int))
    scores = torch.from_numpy(trees.decision_function(tree_inputs(val))).float()
    temperature = float(min(TEMPERATURES, key=lambda t: float(val.loss(scores / t).mean())))
    return trees, temperature


def network_scores(net, d: Decisions) -> torch.Tensor:
    rows = d.rows
    hands = rows.hands
    rows.hands = hands[:, : action_net.hand_slots(net)]
    scores = torch.empty(d.actions)
    with torch.no_grad():
        for index in width_groups(rows.counts, 16_384, None):
            logits = net.heads(*rows.batch(index, "cpu"))[0]
            valid = torch.arange(logits.shape[1])[None, :] < rows.counts[index][:, None]
            scores[(rows.offsets[index][:, None] + torch.arange(logits.shape[1])[None, :])[valid]] = logits[valid]
    rows.hands = hands
    return scores


def mixture(a: torch.Tensor, b: torch.Tensor, d: Decisions) -> torch.Tensor:
    """Flat scores whose softmax is the even mixture of the two models' probabilities."""
    mixed = torch.logaddexp(d.log_probs(a), d.log_probs(b))
    flat = torch.empty(d.actions)
    flat[d.positions[d.valid]] = mixed[d.valid]
    return flat


def report(name: str, scores: dict[str, torch.Tensor], tests: dict[str, Decisions]) -> None:
    parts = [f"{k} log-loss {float(d.loss(scores[k]).mean()):.4f} top-1 {d.top1(scores[k]):.1%}" for k, d in tests.items()]
    print(f"{name:32s} " + "   ".join(parts), flush=True)


if __name__ == "__main__":
    main()
