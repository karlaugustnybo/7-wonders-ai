"""Simple baselines for predicting people's moves, scored like ``people fit``.

    cd python && uv run python -m py7wonders_ml.people_baselines \\
        --train people/bga-v3.pt --test people/bga-new.pt \\
        --network people-b3=PATH

Every model scores each legal action; a decision's probabilities are a
softmax over its actions, and the loss is -log P(played set), as in
``people``. Each one shows how much a fancier model buys:

- ``uniform``: every legal action alike.
- ``popularity``: one weight per (card, kind), a conditional logit.
- ``logit``: popularity plus a linear score of the action features.
- ``cart``: one decision tree on the action features, the card and the
  observation, fitted pointwise (was this action played?). Its leaf
  frequencies, as log-probabilities, become a softmax per decision with a
  fitted temperature.
- ``forest``: a random forest on the same inputs, scored the same way.
- ``trees``: gradient-boosted trees on the same inputs, the card as a
  categorical, scored by their log-odds and a fitted temperature.
- each ``--network``, and the even mixture of its probabilities with the
  gradient-boosted trees'.

Tuning is grouped K-fold cross-validation over the train games: for fold k
a model fits on the other folds but k+1, stops early and fits its
temperature on fold k+1, and is scored on fold k, so every train game
validates once. Each family keeps the setting with the lowest
cross-validated loss; on the test shards it plays as the average of its K
fold models' scores. The test shards are scored once, after tuning.

Top-1 splits ties evenly: the labeller lists the built card first among a
hand's builds, so taking the first of tied actions would leak the answer.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from . import action_net
from .people import load_shards
from .trainer import Rows, width_groups

KINDS = 4  # the action features start with a one-hot kind: build, wonder, discard, Babel tile
CARD_IDS = 81  # card id + 1; 0 pads
TEMPERATURES = np.geomspace(0.05, 20.0, 120)
LINEAR_EPOCHS_MAX = 2000
PATIENCE = 30
WEIGHT_DECAYS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
TREE_DEFAULT = {"max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 1.0, "max_features": 1.0}
TREE_SPACE = {
    "max_leaf_nodes": (15, 31, 63, 127),
    "min_samples_leaf": (20, 50, 100, 200, 400),
    "l2_regularization": (0.0, 1.0, 10.0),
    "max_features": (0.3, 0.6, 1.0),
}
CART_DEFAULT = {"max_depth": 8, "min_samples_leaf": 100}
CART_SPACE = {"max_depth": (4, 6, 8, 12, 16, None), "min_samples_leaf": (20, 50, 100, 200, 400, 800)}
# Each forest fits FOREST_TREES trees on half the rows; a leaf keeps at least 20
# rows so the K fold forests the search holds stay well under the memory cap.
FOREST_TREES = 100
FOREST_DEFAULT = {"max_features": "sqrt", "min_samples_leaf": 20, "max_depth": None}
FOREST_SPACE = {"max_features": ("sqrt", 0.05, 0.1), "min_samples_leaf": (20, 50, 100, 200), "max_depth": (12, 20, None)}
PROBABILITY_MIN = 1e-4  # a leaf that never saw a played move would otherwise score -inf
FAMILIES = ("popularity", "logit", "cart", "forest", "trees")

Scorer = Callable[["Decisions"], torch.Tensor]  # flat calibrated scores, one per action


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    train_rows, train_labels = load_shards(args.train)
    test, test_labels = load_shards(args.test)
    mine = np.ones(len(train_rows), bool) if args.half < 0 else train_labels["half"] == args.half
    rows = select(train_rows, mine)
    folds = make_folds(rows, train_labels["game_key"][mine], args.folds)
    strong = test_labels["elo"] >= args.elo_strong
    tests = {"all": Decisions(test), f"{args.elo_strong}+": Decisions(select(test, strong))}
    games = len(np.unique(train_labels["game_key"][mine]))
    print(f"baselines: {len(rows)} train decisions from {games} games in {args.folds} folds; {len(test)} test decisions ({int(strong.sum())} rated {args.elo_strong}+)", flush=True)

    report("uniform", {name: torch.zeros(d.actions) for name, d in tests.items()}, tests)
    rng = np.random.default_rng(args.seed)
    trials = {
        "popularity": [{"weight_decay": w} for w in WEIGHT_DECAYS],
        "logit": [{"weight_decay": w} for w in WEIGHT_DECAYS],
        "cart": random_trials(CART_DEFAULT, CART_SPACE, args.trials, rng),
        "forest": random_trials(FOREST_DEFAULT, FOREST_SPACE, args.trials, rng),
        "trees": random_trials(TREE_DEFAULT, TREE_SPACE, args.trials, rng),
    }
    ensembles = {}
    for family in args.families:
        configs = trials[family]
        best = (math.inf, None, None)
        for config in configs:
            start = time.time()
            scorers, losses = cross_validate(family, config, folds, args.seed, args.jobs)
            mean, spread = float(np.mean(losses)), float(np.std(losses, ddof=1) / math.sqrt(len(losses)))
            print(f"  cv {family:10s} {config}  log-loss {mean:.4f} ± {spread:.4f}  ({time.time() - start:.0f} s)", flush=True)
            if mean < best[0]:
                best = (mean, config, scorers)
        ensembles[family] = {k: average(best[2], d) for k, d in tests.items()}
        report(f"{family} (cv {best[0]:.4f})", ensembles[family], tests)
    for spec in args.network:
        # A bare path is named after its run folder, so the molab queue can
        # pass `hf:people-b3/best.pt` (it resolves only whole `hf:` arguments).
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        net = action_net.load(path).eval()
        scores = {k: network_scores(net, d) for k, d in tests.items()}
        report(name, scores, tests)
        if "trees" in ensembles:
            report(f"{name} + trees", {k: mixture(scores[k], ensembles["trees"][k], d) for k, d in tests.items()}, tests)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="label shards (people_label) to tune and fit on")
    ap.add_argument("--test", nargs="+", required=True, help="label shards to score on once, from tables the train shards lack")
    ap.add_argument("--half", type=int, choices=[-1, 0, 1], default=-1, help="the train tables to fit on (-1: both)")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds, grouped by game")
    ap.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES), help="model families to tune and score")
    ap.add_argument("--trials", type=int, default=8, help="settings to try per tree family: the default, then random draws")
    ap.add_argument("--elo-strong", type=int, default=1600, help="also report decisions by players rated at least this")
    ap.add_argument("--network", nargs="*", default=[], metavar="[NAME=]PATH", help="people networks to score and mix with the trees; NAME defaults to the folder")
    ap.add_argument("--jobs", type=int, default=2, help="threads for the random forest (2 is this machine's budget)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    assert args.folds >= 3, "a fold scores, the next stops early, and the rest fit"
    assert args.trials >= 1
    return args


@dataclass
class Fold:
    fit: Decisions
    stop: Decisions  # early stopping and the temperature
    score: Decisions


def make_folds(rows: Rows, game_key: np.ndarray, k: int) -> list[Fold]:
    # Mix the keys before the modulus: game numbers run in order within a shard.
    fold = (game_key.astype(np.uint64) * np.uint64(2654435761) % np.uint64(2**32)).astype(np.int64) % k
    out = []
    for i in range(k):
        stop = (i + 1) % k
        out.append(Fold(Decisions(select(rows, (fold != i) & (fold != stop))), Decisions(select(rows, fold == stop)), Decisions(select(rows, fold == i))))
    return out


def random_trials(default: dict, space: dict, count: int, rng: np.random.Generator) -> list[dict]:
    """The default setting, then distinct random draws from the space."""
    combinations = math.prod(len(values) for values in space.values())
    trials = [dict(default)]
    while len(trials) < min(count, combinations):
        draw = {name: values[rng.integers(len(values))] for name, values in space.items()}
        if draw not in trials:
            trials.append(draw)
    return trials


def cross_validate(family: str, config: dict, folds: list[Fold], seed: int, jobs: int) -> tuple[list[Scorer], list[float]]:
    """One model per fold, and each fold's mean held-out loss."""
    scorers, losses = [], []
    for fold in folds:
        scorer = fit_model(family, config, fold.fit, fold.stop, seed, jobs)
        with torch.no_grad():
            losses.append(float(fold.score.loss(scorer(fold.score)).mean()))
        scorers.append(scorer)
    return scorers, losses


def fit_model(family: str, config: dict, fit: Decisions, stop: Decisions, seed: int, jobs: int) -> Scorer:
    if family == "trees":
        return train_trees(fit, stop, config, seed)
    if family == "cart":
        return train_leaves(DecisionTreeClassifier(random_state=seed, **config), fit, stop)
    if family == "forest":
        forest = RandomForestClassifier(n_estimators=FOREST_TREES, max_samples=0.5, n_jobs=jobs, random_state=seed, **config)
        return train_leaves(forest, fit, stop)
    model = Popularity() if family == "popularity" else Logit(fit.rows.action_features.shape[1])
    train_linear(model, fit, stop, config["weight_decay"])
    return model


def average(scorers: list[Scorer], d: Decisions) -> torch.Tensor:
    with torch.no_grad():
        return torch.stack([scorer(d) for scorer in scorers]).mean(0)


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


def train_linear(model: torch.nn.Module, fit: Decisions, val: Decisions, weight_decay: float) -> None:
    """Full-batch Adam with weight decay, stopped on the validation loss."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=weight_decay)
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


def pointwise_targets(d: Decisions) -> tuple[np.ndarray, np.ndarray]:
    """Per action: was it played, and its weight. A decision with k played
    moves (an unseen wonder or discard card) weighs each 1/k."""
    played = (d.rows.policy_target > 0).numpy()
    k = np.bincount(d.decision.numpy(), weights=played)[d.decision.numpy()]
    return played.astype(int), np.where(played, 1.0 / k, 1.0)


def fit_temperature(val: Decisions, scores: torch.Tensor) -> float:
    return float(min(TEMPERATURES, key=lambda t: float(val.loss(scores / t).mean())))


def train_leaves(model: DecisionTreeClassifier | RandomForestClassifier, fit: Decisions, val: Decisions) -> Scorer:
    """Fit a tree or forest pointwise; it scores an action by the log of its
    leaves' played frequency. The validation fold sets only the temperature."""
    played, weight = pointwise_targets(fit)
    model.fit(tree_inputs(fit), played, sample_weight=weight)

    def raw(d: Decisions) -> torch.Tensor:
        probability = model.predict_proba(tree_inputs(d))[:, 1]
        return torch.from_numpy(np.log(np.clip(probability, PROBABILITY_MIN, 1.0))).float()

    temperature = fit_temperature(val, raw(val))
    return lambda d: raw(d) / temperature


def train_trees(fit: Decisions, val: Decisions, config: dict, seed: int) -> Scorer:
    played, weight = pointwise_targets(fit)
    trees = HistGradientBoostingClassifier(
        max_iter=1000,
        learning_rate=0.1,
        categorical_features=[fit.rows.action_features.shape[1]],
        early_stopping=True,
        n_iter_no_change=PATIENCE,
        random_state=seed,
        **config,
    )
    val_inputs = tree_inputs(val)
    trees.fit(tree_inputs(fit), played, sample_weight=weight, X_val=val_inputs, y_val=(val.rows.policy_target > 0).numpy().astype(int))
    temperature = fit_temperature(val, torch.from_numpy(trees.decision_function(val_inputs)).float())
    return lambda d: torch.from_numpy(trees.decision_function(tree_inputs(d))).float() / temperature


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
