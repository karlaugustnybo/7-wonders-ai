"""Playing-strength benchmark: a fixed, seat-rotated arena with a leaderboard.

Every candidate plays the same held-out deals. Each deal is replayed once per
seat with the candidate in that seat and fixed opponents elsewhere
("duplicate" format), so seat and deal luck cancel and two agents can be
compared paired, deal by deal.

Headline metric: **strength** = mean rank score x 100 over the vs-champion
suites, where rank score = fraction of opponents beaten per game (ties
count half). 50 means on par with the champion (``bench/champion.pt``, a
frozen checkpoint), 100 means winning every game. Older schemas measured
against the heuristic (1) and `tuned` (2); their entries are kept in the
history but not compared.

    PYTHONPATH=python uv run python -m py7wonders_ml.benchmark strength --agent tuned
    PYTHONPATH=python uv run python -m py7wonders_ml.benchmark strength \\
        --agent ckpt:python/checkpoints_v2_3p/best_model.pt --log
    PYTHONPATH=python uv run python -m py7wonders_ml.benchmark leaderboard
    PYTHONPATH=python uv run python -m py7wonders_ml.benchmark compare NAME_A NAME_B
    PYTHONPATH=python uv run python -m py7wonders_ml.benchmark env-speed

Agent specs: ``random`` | ``greedy`` | ``heuristic`` | ``tuned`` | ``rollout`` (Rust),
``ckpt:PATH`` (any checkpoint in this repo, greedy argmax policy), or
``py:module:factory`` where ``factory()`` returns an object with
``act(env, player) -> index into env.legal_actions(player)``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .resources import apply_limits, footprint_mb

apply_limits()

import numpy as np  # noqa: E402

import py7wonders  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HISTORY = REPO / "bench" / "strength-history.jsonl"
# Bump when the suites change: entries are only compared within one schema.
# Schema 2 replaced the heuristic with `tuned` as the headline opponent;
# schema 3 replaced `tuned` with the champion checkpoint.
SCHEMA = 3
# Rules the engine plays. Results under other rules are not comparable, so the
# leaderboard and `compare` only read entries logged under this one. Bump it
# whenever card, Wonder or scoring data changes. "2e.1": the audited Second
# Edition rules (2026-12-06); "2e-promos" was the same with promo guilds dealt.
RULES = "2e.1"
# Deal seeds live far above anything the training scripts use, so the
# benchmark stays held out. Never train on seeds in [DEAL_BASE, DEAL_BASE + 1e6).
DEAL_BASE = 900_000_000
# Agents implemented in Rust (`agents::make_agent`), played via
# `builtin_action_index`.
BUILTINS = ("random", "greedy", "heuristic", "tuned", "rollout", "rollout-points")
# The headline opponent: action-ppo-v1, frozen. It is a file, never retrained in
# place; replacing it means bumping SCHEMA and re-logging the baselines.
CHAMPION = f"ckpt:{REPO / 'bench' / 'champion.pt'}"


class Agent(Protocol):
    def act(self, env: py7wonders.SevenWondersEnv, player: int) -> int: ...


@dataclass(frozen=True)
class Suite:
    name: str
    players: int
    opponent: str  # agent spec, e.g. "tuned" or "ckpt:bench/champion.pt"
    deals: int
    headline: bool  # counts toward the strength score


SUITES: dict[str, list[Suite]] = {
    "standard": [
        Suite("3p-vs-champion", 3, CHAMPION, 200, True),
        Suite("7p-vs-champion", 7, CHAMPION, 100, True),
        Suite("7p-vs-tuned", 7, "tuned", 30, False),
        Suite("7p-vs-random", 7, "random", 30, False),
    ],
    "quick": [
        Suite("3p-vs-champion", 3, CHAMPION, 40, True),
        Suite("7p-vs-champion", 7, CHAMPION, 20, True),
        Suite("7p-vs-random", 7, "random", 10, False),
    ],
    # Training only deals 3 and 7 players; this checks the counts in between.
    # The champion saw the same counts, so tuned (count-agnostic rules) is the
    # reference that shows whether an edge carries over or merely tracks the champion.
    "counts": [
        Suite(f"{n}p-vs-{name}", n, opponent, deals, opponent == CHAMPION)
        for n in (3, 4, 5, 6, 7)
        for name, opponent, deals in (("champion", CHAMPION, 100), ("tuned", "tuned", 60))
    ],
}


# ---- Agents ----------------------------------------------------------------


class BuiltinAgent:
    """A Rust baseline playing one seat. Deterministic given (salt, call order)."""

    def __init__(self, name: str, salt: int = 0):
        self.name = name
        self.salt = salt
        self.calls = 0

    def act(self, env, player):
        self.calls += 1
        seed = (self.salt * 1_000_003 + player * 7919 + self.calls) & 0xFFFF_FFFF_FFFF
        return env.builtin_action_index(self.name, player, seed)


class PolicyAgent:
    """Greedy (argmax) policy of a network mapping obs -> (logits, value)."""

    def __init__(self, model):
        import torch

        from .env_utils import observation_tensor_for_model

        self.torch = torch
        self.obs_fn = observation_tensor_for_model
        self.model = model.eval()

    def act(self, env, player):
        n = len(env.legal_actions(player=player))
        if n <= 1:
            return 0
        obs = self.torch.tensor(self.obs_fn(self.model, env, player)).unsqueeze(0)
        with self.torch.no_grad():
            logits, _ = self.model(obs)
        k = min(n, logits.shape[-1])
        return int(logits[0, :k].argmax())


def load_checkpoint_model(path: str):
    """Rebuild whichever network architecture a repo checkpoint was saved from."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    arch = ckpt.get("architecture")
    obs_size = ckpt.get("obs_size", 369)
    max_actions = ckpt.get("max_actions", 512)
    if arch == "action-scoring":
        from .action_net import from_checkpoint

        return from_checkpoint(ckpt)
    if arch == "residual":
        from .legacy import ResidualNetwork

        model = ResidualNetwork(obs_size, max_actions, ckpt["hidden"], ckpt["n_blocks"])
    elif arch == "v2":
        from .legacy import PolicyValueNetworkV2

        model = PolicyValueNetworkV2(obs_size, max_actions, ckpt["hidden"], ckpt["n_layers"])
    else:
        from .model import PolicyValueNetwork

        hidden, in_size = sd["backbone.0.weight"].shape
        model = PolicyValueNetwork(in_size, sd["policy_head.weight"].shape[0], hidden)
    model.load_state_dict(sd)
    return model


def load_agent(spec: str) -> Agent:
    if spec in BUILTINS:
        return BuiltinAgent(spec, salt=1)
    if spec.startswith("ckpt:"):
        model = load_checkpoint_model(spec[5:])
        from .action_net import ActionScoringAgent, ActionScoringNet

        if isinstance(model, ActionScoringNet):
            return ActionScoringAgent(model)
        return PolicyAgent(model)
    if spec.startswith("py:"):
        module, _, attr = spec[3:].rpartition(":")
        return getattr(importlib.import_module(module), attr)()
    raise SystemExit(f"unknown agent spec {spec!r}")


_OPPONENTS: dict[str, Agent] = {}


def opponent_agent(spec: str, salt: int) -> Agent:
    """Builtins get a fresh per-game salt; other agents are loaded once."""
    if spec in BUILTINS:
        return BuiltinAgent(spec, salt)
    if spec not in _OPPONENTS:
        _OPPONENTS[spec] = load_agent(spec)
    return _OPPONENTS[spec]


def agent_identity(spec: str) -> str:
    """Short content hash for checkpoints so renamed/overwritten files are caught."""
    if spec.startswith("ckpt:"):
        return hashlib.sha256(Path(spec[5:]).read_bytes()).hexdigest()[:12]
    return ""


# ---- Arena -----------------------------------------------------------------


def play_game(candidate: Agent, seat: int, suite: Suite, deal: int) -> tuple[float, bool, int, float]:
    """Play one deal with the candidate in `seat`.

    Returns (rank score, won, score, margin over the mean opponent). Rank score
    is the fraction of opponents beaten, ties counting half, so a mirror match
    averages exactly 0.5.
    """
    n = suite.players
    env = py7wonders.SevenWondersEnv(players=n, seed=DEAL_BASE + deal)
    env.reset()
    opponent = opponent_agent(suite.opponent, salt=deal * 8 + seat)
    while not env.is_done():
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                joint.append(None)
                continue
            agent = candidate if p == seat else opponent
            joint.append(legal[agent.act(env, p)])
        env.step(joint)
    r = env.result()
    scores, ranks = r["scores"], r["ranks"]
    me = ranks[seat]
    others = [i for i in range(n) if i != seat]
    beaten = sum((ranks[i] > me) + 0.5 * (ranks[i] == me) for i in others)
    margin = scores[seat] - sum(scores[i] for i in others) / len(others)
    return beaten / (n - 1), me == 1, scores[seat], margin


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run_suite(candidate: Agent, suite: Suite) -> dict:
    n = suite.players
    deal_rank_scores = []
    wins = games = 0
    scores, margins = [], []
    for d in range(suite.deals):
        per_deal = []
        for seat in range(n):
            rank_score, won, score, margin = play_game(candidate, seat, suite, d)
            per_deal.append(rank_score)
            wins += won
            games += 1
            scores.append(score)
            margins.append(margin)
        deal_rank_scores.append(float(np.mean(per_deal)))
    rs = np.array(deal_rank_scores)
    se = float(rs.std(ddof=1) / math.sqrt(len(rs))) if len(rs) > 1 else 0.0
    lo, hi = wilson(wins, games)
    return {
        "players": n,
        "opponent": suite.opponent,
        "deals": suite.deals,
        "games": games,
        "rank_score": float(rs.mean()),
        "rank_score_se": se,
        "win_rate": wins / games,
        "win_rate_ci": [lo, hi],
        "avg_score": float(np.mean(scores)),
        "avg_margin": float(np.mean(margins)),
        "per_deal": [round(x, 4) for x in deal_rank_scores],
    }


def git_commit() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    )
    return out.stdout.strip()


def cmd_strength(args) -> None:
    candidate = load_agent(args.agent)
    name = args.name or args.agent
    suites = SUITES[args.suite]
    t0 = time.time()
    results = {}
    print(f"{name}  [{args.suite}]")
    print(f"{'suite':<18} {'games':>6} {'rank score':>16} {'win rate':>20} {'score':>7} {'margin':>7}")
    for s in suites:
        r = run_suite(candidate, s)
        results[s.name] = r
        lo, hi = r["win_rate_ci"]
        print(
            f"{s.name:<18} {r['games']:>6} "
            f"{r['rank_score'] * 100:>8.1f} ± {1.96 * r['rank_score_se'] * 100:>4.1f}  "
            f"{r['win_rate'] * 100:>6.1f}% [{lo * 100:4.1f},{hi * 100:5.1f}] "
            f"{r['avg_score']:>7.1f} {r['avg_margin']:>+7.1f}"
        )
    head = [results[s.name] for s in suites if s.headline]
    strength = 100 * float(np.mean([r["rank_score"] for r in head]))
    strength_se = 100 * math.sqrt(sum(r["rank_score_se"] ** 2 for r in head)) / len(head)
    elapsed = time.time() - t0
    _, peak = footprint_mb()
    print(f"\nSTRENGTH {strength:.1f} ± {1.96 * strength_se:.1f}   (50 = parity with the champion)")
    print(f"elapsed {elapsed:.0f}s, peak memory {peak:.0f} MB")
    if args.log:
        entry = {
            "schema": SCHEMA,
            "rules": RULES,
            "name": name,
            "agent": args.agent,
            "agent_sha": agent_identity(args.agent),
            "suite": args.suite,
            "commit": git_commit(),
            "unix_time": int(time.time()),
            "strength": strength,
            "strength_se": strength_se,
            "elapsed_secs": elapsed,
            "peak_mb": peak,
            "suites": results,
        }
        HISTORY.parent.mkdir(exist_ok=True)
        with HISTORY.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"logged to {HISTORY.relative_to(REPO)}")


def read_history() -> list[dict]:
    if not HISTORY.exists():
        return []
    return [json.loads(line) for line in HISTORY.read_text().splitlines() if line.strip()]


def latest_by_name(suite: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in read_history():
        if e["suite"] == suite and e.get("rules") == RULES and e["schema"] == SCHEMA:
            out[e["name"]] = e
    return out


def cmd_leaderboard(args) -> None:
    entries = sorted(latest_by_name(args.suite).values(), key=lambda e: -e["strength"])
    if not entries:
        print(f"no '{args.suite}' entries in {HISTORY}")
        return
    cols = [s.name for s in SUITES[args.suite]]
    print(f"{'#':>2} {'name':<44} {'strength':>13}  " + "  ".join(f"{c:>15}" for c in cols))
    for i, e in enumerate(entries, 1):
        cells = "  ".join(f"{e['suites'][c]['rank_score'] * 100:>15.1f}" for c in cols)
        print(f"{i:>2} {e['name'][:44]:<44} {e['strength']:>6.1f} ± {1.96 * e['strength_se']:>4.1f}  {cells}")


def cmd_compare(args) -> None:
    """Paired comparison on identical deals: is A stronger than B?"""
    latest = latest_by_name(args.suite)
    a, b = latest[args.a], latest[args.b]
    total, var = 0.0, 0.0
    heads = [s for s in SUITES[args.suite] if s.headline]
    for s in SUITES[args.suite]:
        da = np.array(a["suites"][s.name]["per_deal"])
        db = np.array(b["suites"][s.name]["per_deal"])
        diff = da - db
        se = diff.std(ddof=1) / math.sqrt(len(diff))
        print(f"{s.name:<18} {diff.mean() * 100:+6.1f} ± {1.96 * se * 100:4.1f}")
        if s.headline:
            total += diff.mean()
            var += se**2
    d = 100 * total / len(heads)
    se = 100 * math.sqrt(var) / len(heads)
    verdict = "A stronger" if d - 1.96 * se > 0 else "B stronger" if d + 1.96 * se < 0 else "not significant"
    print(f"\nstrength A - B: {d:+.1f} ± {1.96 * se:.1f}  → {verdict}")


def cmd_env_speed(args) -> None:
    """Python-side decisions/sec for a training-shaped loop (obs + legal + step)."""
    for players in (3, 7):
        decisions = 0
        t0 = time.perf_counter()
        for g in range(args.games):
            env = py7wonders.SevenWondersEnv(players=players, seed=DEAL_BASE + g)
            env.reset()
            rng = np.random.default_rng(g)
            while not env.is_done():
                joint = []
                for p in range(players):
                    env.observation_tensor(player=p)
                    legal = env.legal_actions(player=p)
                    if not legal:  # seat sits this step out
                        joint.append(None)
                        continue
                    joint.append(legal[int(rng.integers(len(legal)))])
                    decisions += 1
                env.step(joint)
        dt = time.perf_counter() - t0
        print(f"{players}p: {args.games / dt:8.1f} games/s  {decisions / dt:9.0f} decisions/s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strength", help="evaluate one agent")
    s.add_argument("--agent", required=True)
    s.add_argument("--name", help="leaderboard name (default: the agent spec)")
    s.add_argument("--suite", choices=SUITES, default="standard")
    s.add_argument("--log", action="store_true", help=f"append to {HISTORY.name}")
    lb = sub.add_parser("leaderboard")
    lb.add_argument("--suite", choices=SUITES, default="standard")
    c = sub.add_parser("compare", help="paired significance test between two logged agents")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--suite", choices=SUITES, default="standard")
    e = sub.add_parser("env-speed", help="Python binding throughput")
    e.add_argument("--games", type=int, default=100)
    args = ap.parse_args(argv)
    {"strength": cmd_strength, "leaderboard": cmd_leaderboard, "compare": cmd_compare,
     "env-speed": cmd_env_speed}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
