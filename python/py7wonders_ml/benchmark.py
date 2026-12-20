"""Playing-strength benchmark: a fixed, seat-rotated arena with a leaderboard.

Every candidate plays the same held-out deals. Each deal is replayed once per
seat with the candidate in that seat and fixed opponents elsewhere
("duplicate" format), so seat and deal luck cancel and two agents can be
compared paired, deal by deal.

Headline metric: **strength** = mean rank score x 100 over the vs-champion
suites, where rank score = fraction of opponents beaten per game (ties
count half). 50 means on par with the champion (``bench/champion.pt``, a
frozen checkpoint), 100 means winning every game. Older schemas measured
against the heuristic (1), `tuned` (2) and the first champion,
action-ppo-v1 (3); their entries are kept in the history but not compared.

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
# schema 3 replaced `tuned` with the champion checkpoint; schema 4 froze
# big-ppo-shaping as the champion (the old one is bench/champion-ppo-v1.pt).
SCHEMA = 4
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
# The headline opponent: big-ppo-shaping, frozen. It is a file, never retrained in
# place; replacing it means bumping SCHEMA and re-logging the baselines.
CHAMPION = f"ckpt:{REPO / 'bench' / 'champion.pt'}"
# The strongest network when the field suite was added (soup-w2, 75.9 against
# the first champion), frozen like the champion. Beating the champion stopped
# separating good candidates; the field suite measures against this instead.
RIVAL = f"ckpt:{REPO / 'bench' / 'rival.pt'}"
# Mixed tables: "mix:A|B|..." seats a different opponent at each seat after the
# candidate's left, cycling the list, so every deal sees the same field.
MIX = "mix:"


class Agent(Protocol):
    def act(self, env: py7wonders.SevenWondersEnv, player: int) -> int: ...


@dataclass(frozen=True)
class Suite:
    name: str
    players: int
    opponent: str  # agent spec, e.g. "tuned", "ckpt:bench/champion.pt" or "mix:A|B"
    deals: int
    headline: bool  # counts toward the strength score
    sides: str = "day"  # wonder sides dealt: "day", "night" or "random" (a coin flip per board)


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
    # The trainer's quick check for a run that trains on random sides: it
    # keeps the best.pt that plays the boards it trained on, not Day alone.
    # At 40 and 20 deals its spread between checkpoints (52 to 56) was as
    # wide as a forks stage's gain, and best.pt fell on the wrong one
    # (EXPERIMENTS, Ref B's forks stage); eight times the deals cost seconds.
    "quick-random": [
        Suite("3p-vs-champion-random", 3, CHAMPION, 320, True, "random"),
        Suite("7p-vs-champion-random", 7, CHAMPION, 160, True, "random"),
    ],
    # Training only deals 3 and 7 players; this checks the counts in between.
    # The champion saw the same counts, so tuned (count-agnostic rules) is the
    # reference that shows whether an edge carries over or merely tracks the champion.
    "counts": [
        Suite(f"{n}p-vs-{name}", n, opponent, deals, opponent == CHAMPION)
        for n in (3, 4, 5, 6, 7)
        for name, opponent, deals in (("champion", CHAMPION, 100), ("tuned", "tuned", 60))
    ],
    # Opponents beyond the champion: the rival network, and 7p tables that mix
    # styles, where a policy tuned against copies of one network may not hold.
    # Strength here is 50 at parity with the rival.
    "field": [
        Suite("3p-vs-rival", 3, RIVAL, 200, True),
        Suite("7p-vs-rival", 7, RIVAL, 60, True),
        Suite("7p-mixed", 7, f"{MIX}{RIVAL}|{CHAMPION}|tuned|heuristic|{RIVAL}|greedy", 60, False),
        Suite("3p-vs-tuned", 3, "tuned", 100, False),
        Suite("4p-vs-rival", 4, RIVAL, 60, False),
    ],
    # Night sides: every suite above deals Day boards only, as training did.
    # Random sides are what a table of people who pick their side looks like;
    # all-night tables are the furthest from training.
    "sides": [
        Suite("3p-vs-champion-random", 3, CHAMPION, 200, True, "random"),
        Suite("7p-vs-champion-random", 7, CHAMPION, 100, True, "random"),
        Suite("3p-vs-champion-night", 3, CHAMPION, 100, False, "night"),
        Suite("7p-vs-tuned-random", 7, "tuned", 30, False, "random"),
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
    from .action_net import ARCHITECTURES, from_checkpoint

    if arch in ARCHITECTURES:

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
        from .action_net import ActionScoringAgent, is_action_model

        if is_action_model(model):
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


def play_game(candidate: Agent, seat: int, suite: Suite, deal: int) -> dict:
    """Play one deal with the candidate in `seat`; returns the env's result."""
    n = suite.players
    env = py7wonders.SevenWondersEnv(players=n, seed=DEAL_BASE + deal, wonder_sides=suite.sides)
    env.reset()
    specs = suite.opponent.removeprefix(MIX).split("|") if suite.opponent.startswith(MIX) else [suite.opponent]
    # The k-th seat after the candidate gets specs[(k - 1) % len]: the field is the same
    # from every seat, so seat rotation still balances wonders and turn order.
    opponents = [opponent_agent(specs[((p - seat) % n - 1) % len(specs)], salt=deal * 8 + seat) for p in range(n)]
    while not env.is_done():
        joint = []
        for p in range(n):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                joint.append(None)
                continue
            agent = candidate if p == seat else opponents[p]
            joint.append(legal[agent.act(env, p)])
        env.step(joint)
    return env.result()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run_suite(candidate: Agent, suite: Suite) -> dict:
    games = [(d, seat) for d in range(suite.deals) for seat in range(suite.players)]
    return _summarise(suite, games, [play_game(candidate, seat, suite, d) for d, seat in games])


def run_suite_batched(candidate, opponent, suite: Suite, device) -> dict:
    """``run_suite`` for two action-scoring networks, every game at once.

    Same deals, seats and greedy argmax as ``run_suite``, but each table step
    scores all pending decisions of a network in one forward pass on
    ``device``, instead of one tiny pass per decision. The trainer's eval
    calls it: one pass per decision made a quick eval take minutes on a busy
    molab CPU. Results match ``run_suite`` up to float ties in the argmax.
    """
    from .action_net import plays_canonical

    n = suite.players
    games = [(d, seat) for d in range(suite.deals) for seat in range(n)]
    envs = [py7wonders.SevenWondersEnv(players=n, seed=DEAL_BASE + d, wonder_sides=suite.sides) for d, _ in games]
    for env in envs:
        env.reset()
    nets = {True: candidate.eval().to(device), False: opponent.eval().to(device)}
    # Bounded: every game ends after its three ages; a stuck game trips the assert.
    for _ in range(STEPS_MAX):
        active = [g for g, env in enumerate(envs) if not env.is_done()]
        if not active:
            break
        # Each network chooses from the list it was trained on: every payment
        # plan, or one per play.
        legal = {
            (g, p): envs[g].legal_actions(p, canonical=plays_canonical(nets[p == games[g][1]]))
            for g in active
            for p in range(n)
        }
        choice = {key: 0 for key, actions in legal.items() if len(actions) == 1}
        for is_candidate, net in nets.items():
            keys = [k for k, a in legal.items() if len(a) > 1 and (k[1] == games[k[0]][1]) == is_candidate]
            choice |= _argmax_batch(net, envs, keys, device, plays_canonical(net))
        for g in active:
            envs[g].step([legal[g, p][choice[g, p]] if legal[g, p] else None for p in range(n)])
    assert all(env.is_done() for env in envs), f"{suite.name}: games still running after {STEPS_MAX} steps"
    return _summarise(suite, games, [env.result() for env in envs])


# Table steps per game, far above the ~20 of a real base game (extra turns included).
STEPS_MAX = 200


def _argmax_batch(net, envs, keys, device, canonical: bool) -> dict:
    """Greedy choice for each (game, player) in ``keys``.

    Payment splits make a few action lists hundreds long while most are short,
    so one padded batch spends most of its work on padding. Rows are grouped by
    width rounded up to a power of two, one forward pass per group, which keeps
    padding under half of each group.
    """
    from .action_net import uses_pass_gain

    pass_gain = uses_pass_gain(net)
    encoded = [envs[g].action_features_v3(p, canonical=canonical, pass_gain=pass_gain) for g, p in keys]
    groups: dict[int, list[int]] = {}
    for row, (_, ids) in enumerate(encoded):
        groups.setdefault(max(1, len(ids) - 1).bit_length(), []).append(row)
    choices = {}
    for rows in groups.values():
        picked = _argmax_group(net, envs, [keys[r] for r in rows], [encoded[r] for r in rows], device)
        choices.update(zip((keys[r] for r in rows), picked))
    return choices


def _argmax_group(net, envs, keys, encoded, device) -> list[int]:
    import torch

    from . import action_net

    width = max(len(ids) for _, ids in encoded)
    action_size = net.config["action_size"]
    features = np.zeros((len(keys), width, action_size), np.float32)
    card_ids = np.zeros((len(keys), width), np.int64)  # 0 = padding, masked by the net
    for row, (flat, ids) in enumerate(encoded):
        features[row, : len(ids)] = np.asarray(flat, np.float32).reshape(len(ids), action_size)
        card_ids[row, : len(ids)] = ids
    obs = np.asarray([envs[g].observation_tensor_v3(p) for g, p in keys], np.float32)
    hands = None
    if action_net.hand_slots(net):
        # Acting reads only what the seat remembers, never the oracle block.
        flat = np.asarray([envs[g].hands_v3(p) for g, p in keys], np.int64)
        hands = torch.from_numpy(flat.reshape(len(keys), action_net.HAND_SEATS, action_net.HAND_CARDS)).to(device)
    with torch.no_grad():
        logits, _ = net(
            torch.from_numpy(obs).to(device),
            torch.from_numpy(features).to(device),
            torch.from_numpy(card_ids).to(device),
            hands,
        )
    return logits.argmax(dim=1).tolist()


def _summarise(suite: Suite, games: list[tuple[int, int]], results: list[dict]) -> dict:
    """The suite record from finished games, listed deal by deal with every seat.

    Rank score is the fraction of opponents beaten, ties counting half, so a
    mirror match averages exactly 0.5.
    """
    n = suite.players
    deal_rank_scores = []
    wins = 0
    scores, margins = [], []
    for start in range(0, len(games), n):
        per_deal = []
        for (_, seat), r in zip(games[start : start + n], results[start : start + n]):
            ranks, points = r["ranks"], r["scores"]
            others = [i for i in range(n) if i != seat]
            per_deal.append(sum((ranks[i] > ranks[seat]) + 0.5 * (ranks[i] == ranks[seat]) for i in others) / (n - 1))
            wins += ranks[seat] == 1
            scores.append(points[seat])
            margins.append(points[seat] - sum(points[i] for i in others) / len(others))
        deal_rank_scores.append(float(np.mean(per_deal)))
    rs = np.array(deal_rank_scores)
    lo, hi = wilson(wins, len(games))
    return {
        "players": n,
        "opponent": suite.opponent,
        "deals": suite.deals,
        "games": len(games),
        "rank_score": float(rs.mean()),
        "rank_score_se": float(rs.std(ddof=1) / math.sqrt(len(rs))) if len(rs) > 1 else 0.0,
        "win_rate": wins / len(games),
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
    parity = "the rival" if args.suite == "field" else "the champion"
    print(f"\nSTRENGTH {strength:.1f} ± {1.96 * strength_se:.1f}   (50 = parity with {parity})")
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
