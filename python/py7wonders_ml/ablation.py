"""Input ablation: how much a trained network relies on each piece of information.

The network plays the strength arena with one group of its inputs scrambled,
and its strength is compared deal by deal with the same network playing
intact. No retraining: this measures what *this* network leans on, not what
a network trained without the information could reach.

Scrambling replaces values instead of zeroing them, so the network still sees
inputs that look like real games:

* observation groups take their values from another decision at the same age
  and turn (a bounded pool of recent decisions), so coins or scores keep a
  realistic size for that point of the game but stop matching this table
  (age and turn themselves come from any point of the game);
* action groups (and the card identity) are shuffled among the legal actions
  of the same decision, so an action's features no longer describe it.

Only the candidate is ablated; the opponents play intact.

    PYTHONPATH=python uv run python -m py7wonders_ml.ablation --list
    PYTHONPATH=python uv run python -m py7wonders_ml.ablation \\
        --agent bench/champion.pt --ablate score@others coins@others
    PYTHONPATH=python uv run python -m py7wonders_ml.ablation --agent bench/champion.pt   # every default group

An ablation is ``GROUP`` or ``GROUP@SCOPE`` (seat groups only), and several
join with ``+`` into one, e.g. ``score@others+military@others``. Action
groups joined this way share one shuffle, so they stay together and leave
the action as a block.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .resources import apply_limits, footprint_mb

apply_limits()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from . import benchmark  # noqa: E402
from .action_net import ACTION_FEATURES_V3, is_action_model  # noqa: E402

# Schema v3 layout (crates/engine/src/schema_v3.rs). Keep in step with it.
GLOBAL_FEATURES = 7
SEAT_FEATURES = 42
SEATS = 7
HAND_FEATURES = 8
OBSERVATION_SIZE = GLOBAL_FEATURES + SEATS * SEAT_FEATURES + HAND_FEATURES

GLOBAL_GROUPS = {
    "age": range(0, 3),
    "turn": range(3, 4),
    "hand-size": range(5, 6),
    "discards": range(6, 7),
    # Column 4 (player count) is left out: it is constant within a suite.
}
# Offsets inside one seat block.
SEAT_GROUPS = {
    "coins": range(1, 2),
    "military": range(2, 4),  # shield strength, military points
    "science": range(4, 8),  # tablet, compass, gear, wildcards
    "colours": range(8, 16),  # built cards per colour
    "production": range(16, 30),  # fixed and either/or, per resource
    "discounts": range(30, 34),
    "wonder": range(34, 36),  # stages built, stages left
    "powers": range(36, 41),  # special-power flags
    "score": range(41, 42),  # final score if the game ended now
}
# Seat slots are ordered self, left, right, left², right², left³, right³.
SCOPES = {
    "self": (0,),
    "neighbours": (1, 2),
    "far": (3, 4, 5, 6),
    "others": (1, 2, 3, 4, 5, 6),
    "all": tuple(range(SEATS)),
}
HAND_GROUPS = {"hand-colours": range(OBSERVATION_SIZE - HAND_FEATURES, OBSERVATION_SIZE)}
ACTION_GROUPS = {
    "action-type": range(0, 4),
    "card-colour": range(4, 12),
    "card-age": range(12, 13),
    "chains": range(13, 14),
    "stage": range(14, 15),
    "gain": range(15, 40),
    "payment": range(40, 46),
}
CARD = "card"  # the card id behind the learned card embedding

# What `--ablate` runs when it is not given: everything about the other
# players (what you would have to track at a real table), your own score,
# and each global, hand and action group.
DEFAULT_ABLATIONS = (
    [f"{g}@others" for g in SEAT_GROUPS]
    + ["score@self"]
    + list(GLOBAL_GROUPS)
    + list(HAND_GROUPS)
    + list(ACTION_GROUPS)
    + [CARD]
)

POOL_ROWS_MAX = 512  # donor observations kept per (age, turn)


@dataclass(frozen=True)
class Ablation:
    name: str
    observation_columns: tuple[int, ...]
    action_columns: tuple[int, ...]
    card: bool


def parse_ablation(spec: str) -> Ablation:
    """``GROUP[@SCOPE]`` terms joined by ``+``; raises SystemExit on a bad spec."""
    observation: set[int] = set()
    action: set[int] = set()
    card = False
    for term in spec.split("+"):
        group, _, scope = term.partition("@")
        if group in SEAT_GROUPS:
            if scope not in SCOPES:
                raise SystemExit(f"{term!r}: seat groups need @SCOPE, one of {sorted(SCOPES)}")
            for slot in SCOPES[scope]:
                start = GLOBAL_FEATURES + slot * SEAT_FEATURES
                observation.update(start + offset for offset in SEAT_GROUPS[group])
            continue
        if scope:
            raise SystemExit(f"{term!r}: only seat groups take a scope")
        if group in GLOBAL_GROUPS:
            observation.update(GLOBAL_GROUPS[group])
        elif group in HAND_GROUPS:
            observation.update(HAND_GROUPS[group])
        elif group in ACTION_GROUPS:
            action.update(ACTION_GROUPS[group])
        elif group == CARD:
            card = True
        else:
            raise SystemExit(f"unknown group {group!r}; see --list")
    return Ablation(spec, tuple(sorted(observation)), tuple(sorted(action)), card)


class AblatedNet(nn.Module):
    """``inner`` with the inputs of ``ablation`` scrambled on every call.

    Exposes ``config`` so the arena treats it like the network it wraps
    (payment lists, pass gain, hand inputs). Deterministic given ``seed``
    and the order of calls.
    """

    def __init__(self, inner: nn.Module, ablation: Ablation, seed: int):
        super().__init__()
        self.inner = inner
        self.config = inner.config
        self.ablation = ablation
        self.generator = np.random.default_rng(seed)
        # (age, turn) -> donor observations seen at that point of the game.
        self.pool: dict[tuple[int, int], np.ndarray] = {}
        assert inner.config["obs_size"] == OBSERVATION_SIZE, "ablation groups assume schema v3"

    def forward(self, obs, features, card_ids, hands=None):
        if self.ablation.observation_columns:
            obs = self._scramble_observations(obs)
        if self.ablation.action_columns or self.ablation.card:
            features, card_ids = self._shuffle_actions(features, card_ids)
        return self.inner(obs, features, card_ids, hands)

    def _scramble_observations(self, obs: torch.Tensor) -> torch.Tensor:
        rows = obs.cpu().numpy()
        out = rows.copy()
        columns = list(self.ablation.observation_columns)
        # Donors match the decision's age and turn, unless those are what is
        # ablated: then any point of the game donates, in one shared pool.
        if self.ablation.observation_columns[0] < 4:
            keys = [(0, 0)] * len(rows)
        else:
            keys = [(int(row[0:3].argmax()), round(float(row[3]) * 6)) for row in rows]
        # Pool first, then draw, so the first decisions at a new turn still
        # have donors. A row can draw itself with probability 1 / pool size;
        # the arena plays all its games in lockstep, so pools hold ~100 rows.
        for key, row in zip(keys, rows):
            self._remember(key, row)
        for index, key in enumerate(keys):
            pool = self.pool[key]
            out[index, columns] = pool[self.generator.integers(len(pool)), columns]
        return torch.from_numpy(out).to(obs.device)

    def _remember(self, key: tuple[int, int], row: np.ndarray) -> None:
        pool = self.pool.get(key)
        if pool is None:
            self.pool[key] = row[None].copy()
        elif len(pool) < POOL_ROWS_MAX:
            self.pool[key] = np.concatenate([pool, row[None]])
        else:
            pool[self.generator.integers(POOL_ROWS_MAX)] = row

    def _shuffle_actions(self, features: torch.Tensor, card_ids: torch.Tensor):
        # The arena packs each decision's legal actions first and pads with
        # card id 0, so sorting random keys with padding at +inf permutes the
        # legal prefix and leaves padding in place (stable sort).
        valid = (card_ids > 0).cpu().numpy()
        keys = np.where(valid, self.generator.random(valid.shape), np.inf)
        order = torch.from_numpy(np.argsort(keys, axis=1, kind="stable")).to(features.device)
        features = features.clone()
        columns = torch.tensor(self.ablation.action_columns, dtype=torch.long, device=features.device)
        if len(columns):
            selected = features[..., columns]
            gathered = torch.gather(selected, 1, order.unsqueeze(-1).expand_as(selected))
            features[..., columns] = gathered
        if self.ablation.card:
            card_ids = torch.gather(card_ids, 1, order)
        return features, card_ids


# ---- Arena -------------------------------------------------------------------


def run(agent_path: str, ablations: list[Ablation], suite_name: str, seed: int, device: str) -> list[dict]:
    """Each ablation (and the intact network first) through the suite's
    headline suites; one record per run with every suite's arena result."""
    suites = [s for s in benchmark.SUITES[suite_name] if s.headline]
    candidate = benchmark.load_checkpoint_model(agent_path)
    assert is_action_model(candidate), f"{agent_path} is not an action-scoring network"
    assert candidate.config["action_size"] >= ACTION_FEATURES_V3
    opponents = {s.opponent: benchmark.load_checkpoint_model(s.opponent.removeprefix("ckpt:")) for s in suites}
    for spec in opponents:
        assert spec.startswith("ckpt:"), f"batched arena needs network opponents, not {spec!r}"

    records = []
    for ablation in [None, *ablations]:
        started = time.time()
        results = {}
        for index, s in enumerate(suites):
            net = candidate if ablation is None else AblatedNet(candidate, ablation, seed + index)
            results[s.name] = benchmark.run_suite_batched(net, opponents[s.opponent], s, device)
        records.append({"ablation": "none" if ablation is None else ablation.name, "suites": results,
                        "elapsed_secs": time.time() - started})
        print_row(records[-1], records[0], suites)
    return records


def strength(record: dict, suites) -> float:
    return 100 * float(np.mean([record["suites"][s.name]["rank_score"] for s in suites]))


def paired_delta(record: dict, baseline: dict, suites) -> tuple[float, float]:
    """Strength change against the intact run on the same deals, and its
    standard error (the `benchmark compare` statistic)."""
    total, variance = 0.0, 0.0
    for s in suites:
        diff = np.array(record["suites"][s.name]["per_deal"]) - np.array(baseline["suites"][s.name]["per_deal"])
        total += diff.mean()
        variance += diff.var(ddof=1) / len(diff)
    return 100 * total / len(suites), 100 * math.sqrt(variance) / len(suites)


def print_row(record: dict, baseline: dict, suites) -> None:
    if record is baseline:
        head = "  ".join(f"{s.name + ' win/pts':>24}" for s in suites)
        print(f"{'ablation':<32} {'strength':>8} {'Δ vs intact':>14}  {head}")
    delta, se = paired_delta(record, baseline, suites)
    cells = "  ".join(
        f"{record['suites'][s.name]['win_rate'] * 100:>15.1f}% {record['suites'][s.name]['avg_score']:>6.1f}"
        for s in suites
    )
    shown = "" if record is baseline else f"{delta:+6.1f} ± {1.96 * se:4.1f}"
    print(f"{record['ablation'][:32]:<32} {strength(record, suites):>8.1f} {shown:>14}  {cells}", flush=True)


def print_groups() -> None:
    print("seat groups (need @SCOPE):", ", ".join(SEAT_GROUPS))
    print("scopes:", ", ".join(f"{k} {list(v)}" for k, v in SCOPES.items()), "(0 = you, 1 left, 2 right, ...)")
    print("global groups:", ", ".join(GLOBAL_GROUPS))
    print("hand groups:", ", ".join(HAND_GROUPS))
    print("action groups:", ", ".join([*ACTION_GROUPS, CARD]))
    print("default run:", " ".join(DEFAULT_ABLATIONS))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.ablation", description=__doc__.split("\n\n")[0])
    ap.add_argument("--agent", default=str(benchmark.REPO / "bench" / "champion.pt"), help="checkpoint path")
    ap.add_argument("--ablate", nargs="+", help="ablations to run (default: DEFAULT_ABLATIONS)")
    ap.add_argument("--suite", choices=benchmark.SUITES, default="quick", help="its headline suites are played")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, help="write the records as JSON")
    ap.add_argument("--list", action="store_true", help="print the groups and exit")
    args = ap.parse_args(argv)
    if args.list:
        print_groups()
        return
    ablations = [parse_ablation(spec) for spec in (args.ablate or DEFAULT_ABLATIONS)]
    started = time.time()
    records = run(args.agent, ablations, args.suite, args.seed, args.device)
    _, peak = footprint_mb()
    print(f"\nΔ is strength against the intact network on the same deals, ± 95%. "
          f"elapsed {time.time() - started:.0f}s, peak memory {peak:.0f} MB")
    if args.out:
        args.out.write_text(json.dumps({"agent": args.agent, "suite": args.suite, "seed": args.seed,
                                        "records": records}, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
