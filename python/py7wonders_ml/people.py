"""People models: networks fitted to the moves people made on BGA.

Search rolls its worlds out with a policy, and the arena seats opponents;
both stand in for the people the AI will meet. Finished BGA tables
(``bga_games``) become one row per human decision, and ``fit`` trains a
network to make those moves.

    cd python && uv run python -m py7wonders_ml.people_label \\
        --tables /tmp/bga-snapshot --model MODEL --out people.pt
    trainer people-fit --init MODEL --data people.pt --half 0 --out DIR

``people_label`` writes the shards; it needs the table tracker
(``py7wonders.track``) and runs locally, while ``fit`` runs on molab.

A spectator never sees a hand, so each position is the engine's guess,
consistent with the whole log (``py7wonders.track(..., before=k)``): every
card someone later built from a hand is in it, the face-down rest is
guessed. A build names its card; a wonder stage or a discard does not, so
every move of that kind (and, with free payments, that payment) counts as
played. ``fit`` maximises the probability of the played set, so a model
that spreads a discard over the cards is not punished for the choice
nobody saw.

Tables split into two halves by a hash of the table id: ``--half 0`` and
``--half 1`` train on disjoint people-tables (people-A, people-B), so one
can sit in the arena while the other drives the search's rollouts without
sharing a game. Every ``--heldout-every``-th game of the half picks the
epoch; the other half is the clean test. Shards hold no names or table ids.

Each row carries the BGA rating of the player behind it. ``--elo-min``
trains and picks the epoch on stronger players only (fine-tune a people
model with it to imitate them); the test then also reports the other
half's rows at that rating ("other-strong"). ``--rating`` instead feeds the
rating to the network (``action_net.add_rating_input``), so one model plays
any rating; validation is reported per rating band either way.

``people_baselines`` scores simpler models (card popularity, a conditional
logit, gradient-boosted trees) on the same shards, to show what a network buys.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import action_net
from .trainer import Rows, concat, device_of, width_groups

SHARD_VERSION = 3  # 2: rows carry the player's BGA rating ("elo"); 3: turn, side, outcome, split
SHARD_VERSIONS_READ = (2, 3)  # version 3 only adds columns
# Rating bands [low, high) for reports, shared with bga_eda's fidelity targets.
RATING_BANDS = ((0, 1400), (1400, 1500), (1500, 1600), (1600, 1700), (1700, 10_000))
TEMPERATURES = np.geomspace(0.5, 50.0, 70)  # the grid calibrate searches; below 1 sharpens a fine-tuned people model


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    fit(args)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["fit"])
    ap.add_argument("--out", required=True, help="the run directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", required=True, help="the network to train")
    ap.add_argument("--data", nargs="+", required=True, help="label shards (people_label)")
    ap.add_argument("--val", nargs="*", default=[], help="validation shards, reported every epoch (never test)")
    ap.add_argument("--train-games", type=int, default=0, help="train on the first N games of --data, in shard order (0: all)")
    ap.add_argument("--half", type=int, choices=[0, 1], default=0, help="the tables to train on")
    ap.add_argument("--heldout-every", type=int, default=10, help="every Nth game of the half picks the epoch")
    ap.add_argument("--elo-min", type=int, default=0, help="train and pick the epoch on players rated at least this")
    ap.add_argument("--rating", action="store_true", help="feed each row's BGA rating to the network (zero-initialised)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--minutes", type=float, default=60.0, help="wall-clock budget")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--anchor", type=float, default=0.0, help="weight of KL(init || model) on the moves")
    ap.add_argument("--minibatch-slots", type=int, default=16_384)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


# ---- fit --------------------------------------------------------------------


def fit(args) -> None:
    model = action_net.load(args.init).to(args.device)
    anchor = action_net.load(args.init).to(args.device).eval() if args.anchor > 0 else None
    rows, labels = load_shards(args.data, expect_split="train")
    assert int(labels["canonical"]) == action_net.plays_canonical(model), "the shards were labelled for other payments"
    assert int(labels["pass_gain"]) == action_net.uses_pass_gain(model), "the shards were labelled for other action columns"
    assert rows.hands.shape[1] >= action_net.hand_slots(model), "the shards lack the hands the network reads"
    rows.hands = rows.hands[:, : action_net.hand_slots(model)]
    if args.rating:
        action_net.add_rating_input(model)
        if anchor is not None:
            action_net.add_rating_input(anchor)  # zero weights: the same moves, and it reads the same rows
        rows.obs = with_rating(rows.obs, labels["elo"])
    mine = labels["half"] == args.half
    heldout = labels["game_key"] % args.heldout_every == 0
    strong = labels["elo"] >= args.elo_min
    # Shards hold games in dataset (hash) order, so fewer games nest in more.
    within = labels["game_index"] < args.train_games if args.train_games > 0 else np.ones(len(mine), dtype=bool)
    masks = {"train": mine & ~heldout & strong & within, "heldout": mine & heldout & strong, "other": ~mine}
    if args.elo_min > 0:
        masks["other-strong"] = ~mine & strong
    splits = {name: rows.select(torch.from_numpy(np.nonzero(mask)[0])) for name, mask in masks.items()}
    if args.val:
        splits["val"], val_labels = load_shards(args.val, expect_split="val")
        assert int(val_labels["canonical"]) == int(labels["canonical"]), "the validation shards were labelled for other payments"
        splits["val"].hands = splits["val"].hands[:, : action_net.hand_slots(model)]
        if args.rating:
            splits["val"].obs = with_rating(splits["val"].obs, val_labels["elo"])
        for low, high in RATING_BANDS:
            band = (val_labels["elo"] >= low) & (val_labels["elo"] < high)
            if band.any():
                splits[f"val/elo{low}-{high}"] = splits["val"].select(torch.from_numpy(np.nonzero(band)[0]))
    assert len(splits["train"]) > 0 and len(splits["heldout"]) > 0, "no rows at that rating"
    print("fit: " + ", ".join(f"{len(r)} {name} rows" for name, r in splits.items()) + f" from {len(args.data)} shards; device={args.device}", flush=True)
    for name in tests(splits):
        print(f"fit: uniform on {name}: " + format_stats(uniform_stats(splits[name])), flush=True)
    report(0, model, splits, None)
    temperature = calibrate(model, splits["train"])
    print(f"fit: temperature {temperature:.2f} fitted on train, folded into the scorer", flush=True)
    if anchor is not None:
        fold_temperature(anchor, temperature)  # stay near the calibrated init, not the sure one
    report(0, model, splits, None)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(args, model, anchor, optimizer, splits["train"], rng)
        stats = report(epoch, model, splits, train_loss)
        meta = {"mode": "people-fit", "epoch": epoch, **stats, "args": vars(args)}
        action_net.save(model, out / "latest.pt", **meta)
        if stats["heldout"]["log_loss"] < best:
            best = stats["heldout"]["log_loss"]
            action_net.save(model, out / "best.pt", **meta)
            print(f"[{epoch:>3}] new best", flush=True)
        if time.time() - start >= args.minutes * 60:
            break
    print(f"done; best held-out log-loss {best:.4f}; checkpoints in {out}", flush=True)


def with_rating(obs: torch.Tensor, elo: np.ndarray) -> torch.Tensor:
    """``obs`` [N, D] with each row's rating column appended."""
    assert len(obs) == len(elo), "one rating per row"
    return torch.cat([obs, torch.from_numpy(action_net.rating_column(elo)).to(obs.dtype)], 1)


def calibrate(model, rows: Rows) -> float:
    """Fit one temperature to the training moves and divide the scorer's
    output by it. A strong network is far surer than people are (its
    log-loss on their moves is several times uniform's), and descending
    from there spends the first epochs only on that scale."""
    device = device_of(model)
    groups = []
    with torch.no_grad():
        for index in width_groups(rows.counts, 16_384, None):
            groups.append((model.heads(*rows.batch(index, device))[0], rows.policy_targets(index, device)))

    def loss(temperature: float) -> float:
        return sum(float(-played_logp(F.log_softmax(logits / temperature, dim=1), target).sum()) for logits, target in groups)

    temperature = float(min(TEMPERATURES, key=loss))
    fold_temperature(model, temperature)
    return temperature


def fold_temperature(model, temperature: float) -> None:
    last = model.scorer[-1]
    assert isinstance(last, torch.nn.Linear) and last.out_features == 1, "the scorer must end in one linear output"
    with torch.no_grad():
        last.weight /= temperature
        last.bias /= temperature


def train_epoch(args, model, anchor, optimizer, rows: Rows, rng) -> float:
    device = device_of(model)
    model.train()
    loss_sum, count = 0.0, 0
    for index in width_groups(rows.counts, args.minibatch_slots, rng):
        batch = rows.batch(index, device)
        logp = F.log_softmax(model.heads(*batch)[0], dim=1)
        loss = -played_logp(logp, rows.policy_targets(index, device)).mean()
        if anchor is not None:
            with torch.no_grad():
                anchor_logp = F.log_softmax(anchor.heads(*batch)[0], dim=1)
            valid = batch[2] > 0
            kl = (anchor_logp.exp() * (anchor_logp - logp) * valid).sum(1).mean()
            loss = loss + args.anchor * kl
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * len(index)
        count += len(index)
    model.eval()
    return loss_sum / max(1, count)


def played_logp(logp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """log P(the move was one of the played set), per row; ``target`` is
    positive exactly on the played moves (padded [B, W])."""
    return torch.logsumexp(logp.masked_fill(target <= 0, -math.inf), dim=1)


def evaluate(model, rows: Rows, slots: int) -> dict[str, float]:
    device = device_of(model)
    model.eval()
    loss_sum = hits = 0.0
    with torch.no_grad():
        for index in width_groups(rows.counts, slots, None):
            logp = F.log_softmax(model.heads(*rows.batch(index, device))[0], dim=1)
            target = rows.policy_targets(index, device)
            loss_sum += float(-played_logp(logp, target).sum())
            hits += float((target.gather(1, logp.argmax(1, keepdim=True)) > 0).sum())
    n = max(1, len(rows))
    return {"log_loss": loss_sum / n, "top1": hits / n}


def uniform_stats(rows: Rows) -> dict[str, float]:
    played = torch.zeros(len(rows))
    played.index_add_(0, torch.repeat_interleave(torch.arange(len(rows)), rows.counts), (rows.policy_target > 0).float())
    share = played / rows.counts
    return {"log_loss": float(-share.log().mean()), "top1": float(share.mean())}


def report(epoch: int, model, splits: dict[str, Rows], train_loss: float | None) -> dict[str, dict[str, float]]:
    stats = {name: evaluate(model, splits[name], 16_384) for name in tests(splits)}
    line = "  ".join(f"{name} {format_stats(s)}" for name, s in stats.items())
    prefix = "init" if train_loss is None else f"train {train_loss:.4f}"
    print(f"[{epoch:>3}] {prefix}  {line}", flush=True)
    return stats


def tests(splits: dict[str, Rows]) -> list[str]:
    return [name for name in splits if name != "train"]


def format_stats(stats: dict[str, float]) -> str:
    return f"log-loss {stats['log_loss']:.4f} top-1 {stats['top1']:.1%}"


def load_shards(paths: list[str], expect_split: str | None = None) -> tuple[Rows, dict[str, np.ndarray]]:
    """Rows and per-row labels from ``people_label`` shards. With
    ``expect_split``, every shard must be a dataset shard of that split, so a
    test shard can never enter a fit (docs/roadmap.md, "The test set is
    sealed"). ``game_index`` numbers games across the shards in order."""
    parts, labels = [], []
    games_before = 0
    for number, path in enumerate(paths):
        shard = torch.load(path, map_location="cpu", weights_only=True)
        assert int(shard["version"]) in SHARD_VERSIONS_READ, f"{path}: label it again"
        assert shard.get("split") != "test", f"{path} is a test shard"
        if expect_split is not None:
            assert shard.get("split") == expect_split, f"{path} is not a {expect_split} shard (split {shard.get('split')!r})"
        counts = shard["counts"].long()
        n = len(counts)
        parts.append(
            Rows(
                obs=shard["obs"],
                action_features=shard["action_features"],
                action_ids=shard["action_ids"].long(),
                offsets=torch.cumsum(counts, 0) - counts,
                counts=counts,
                target=torch.zeros(n, dtype=torch.int64),
                value_target=torch.full((n,), float("nan")),
                logp=torch.zeros(n),
                value=torch.zeros(n),
                aux_target=torch.full((n, action_net.AUX_OUTPUTS), float("nan")),
                policy_target=shard["played"].float() / torch.repeat_interleave(played_counts(shard["played"], counts), counts),
                potential=torch.zeros(n),
                reward=torch.zeros(n),
                hands=shard["hands"],
            )
        )
        offset = games_before
        games_before += int(shard["game"].max()) + 1 if n else 0
        labels.append(
            {
                # Game numbers restart in every shard: key them by shard too.
                "game_key": shard["game"].numpy().astype(np.int64) * 7919 + number * 104_729,
                "game_index": shard["game"].numpy().astype(np.int64) + offset,
                "half": shard["half"].numpy(),
                "elo": shard["elo"].numpy().astype(np.int64),
                "canonical": np.full(n, int(shard["canonical"])),
                "pass_gain": np.full(n, int(shard["pass_gain"])),
            }
        )
    merged = {key: np.concatenate([lab[key] for lab in labels]) for key in labels[0]}
    for flag in ("canonical", "pass_gain"):
        assert len(set(merged[flag].tolist())) == 1, f"the shards disagree on {flag}"
        merged[flag] = merged[flag][0]
    return concat(parts), merged


def played_counts(played: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    rows = torch.repeat_interleave(torch.arange(len(counts)), counts)
    return torch.zeros(len(counts)).index_add_(0, rows, played.float())


if __name__ == "__main__":
    main()
