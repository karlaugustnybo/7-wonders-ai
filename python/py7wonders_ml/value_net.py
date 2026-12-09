"""A value network of its own: the rank score a seat will finish with,
from its observation, for search to score cut rollouts (``--value-model``).

The action net's value head shares a 128-wide state with the policy and
learns from PPO's returns. On z1's 79k search-labelled rows (3p) it misses
the 256-world search mean by MSE 0.047, though that target's own noise is
~0.0003; a fresh head on its state trained on the search means does no
better (0.047). A plain MLP on the observation, trained on y5's greedy
self-play outcomes, falls with data: 100k rows 0.066, 400k 0.054, 1.5M
0.043. Width did not matter at 1.5M (1024: 0.044), nor did the hands
(remembered or every hand). So ``trainer value`` streams fresh self-play:
it plays chunks of games with a frozen policy, scores each chunk before
training on it (a held-out set for free), then trains on it once.

    trainer value --policy MODEL --players 3,7 --minutes 60 --out DIR \\
        [--eval-data SHARDS...]

``--eval-data`` takes label shards; their rows' search means are the
yardstick above, and best.pt is kept by it (else by the chunk's error).
That yardstick only covers positions on the policy's own path. A depth-1
search asks about the positions right after its other candidates, which
greedy play never reaches: a net trained on greedy play (0.040) searched
worse at depth 1 than y5's head (41.9 vs 45.4). ``--explore P`` has each
decision, with probability P, play a uniform pick among the policy's top
``--explore-moves`` (search's candidates), so those positions and their
outcomes are in the data; the values learned are the slightly perturbed
policy's. At 2 CPU minutes ``--explore 0.1`` did not help (41.7), and at
depth 3 the greedy net matched y5's head within noise (59.8 vs 60.9).

What a depth-1 search (and PPO's credit per move) needs is the difference
V(after move a) - V(after move b), and a lower MSE does not buy it: on
held-out positions every value head picked worse moves than the policy's
top move (y5's head -0.70 rank points x100, these nets -0.85), while full
rollouts gained +2.9. ``--siblings K`` trains on that difference: at a
share of self-play decisions (``--sibling-share``) each of the policy's top
K moves is played in ``--sibling-worlds`` worlds shared by the moves and
rolled out greedily to the end, as search does; the net learns each
outcome from the root's observation after the move, plus
``--sibling-weight`` times the error of the outcomes' differences between
a root's moves in one world. The yardstick and best.pt follow the pick:
the net's favourite by the mean over half the worlds, scored by the other
half's outcomes against the top move's.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse  # noqa: E402
import itertools  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402

ARCHITECTURE = "value_mlp"
VALUE_SEED_BASE = 600_000_000  # deals: away from the trainer's (0+), the labels' (700M) and the arenas' (900M)
VALUE_SEED_STRIDE = 10_000_000  # per --seed
VALUE_SEED_GROUP_STRIDE = 1_000_000  # per player count; each finished table uses one
EVAL_CHUNK_ROWS = 65_536
BRANCH_TABLES_MAX = 8192  # VecEnv.branch's cap (crates/py7wonders/src/vec_env.rs)
# --siblings rollouts: the network greedy to the end, like search's (trainer.search_worlds).
SIBLING_ROLLOUT = argparse.Namespace(rollout="network", rollout_depth=0, rollout_sample=False, rollout_opponent_temperature=0.0, value_model=None)


class ValueNet(nn.Module):
    """obs [B, D] -> predicted rank score [B] in (0, 1)."""

    def __init__(self, observation_size: int, hidden: int) -> None:
        super().__init__()
        self.config = {"observation_size": observation_size, "hidden": hidden}
        self.mlp = nn.Sequential(
            nn.Linear(observation_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(obs.float()).squeeze(-1))


def save(model: ValueNet, path: Path, **extra) -> None:
    partial = path.with_name(path.name + ".partial")
    torch.save({"architecture": ARCHITECTURE, "config": model.config, "model_state_dict": model.state_dict(), **extra}, partial)
    partial.replace(path)


def load(path: str | Path) -> ValueNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("architecture") != ARCHITECTURE:
        raise ValueError(f"{path} is not a {ARCHITECTURE} checkpoint")
    model = ValueNet(**ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


_loaded: dict[tuple[str, str], ValueNet] = {}


def estimate(path: str, obs: torch.Tensor, device: torch.device | str) -> np.ndarray:
    """The value net at ``path`` (loaded once per device) on ``obs`` [B, D]:
    rank scores [B]. Search calls this at every cut, so it caches the net."""
    key = (path, str(device))
    if key not in _loaded:
        _loaded[key] = load(path).to(device)
    with torch.no_grad():
        return _loaded[key](obs.to(device)).cpu().numpy()


# ---- training ---------------------------------------------------------------


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    train(args)


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.trainer value")
    ap.add_argument("mode", choices=["value"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", required=True, help="action net that plays every seat, greedy and frozen")
    ap.add_argument("--init", help="value net to continue from (default: fresh)")
    ap.add_argument("--players", default="3,7", help="comma-separated player counts, one table group each")
    ap.add_argument("--wonder-sides", choices=("day", "night", "random"), default="random")
    ap.add_argument("--num-envs", type=int, default=512, help="tables per player count")
    ap.add_argument("--chunk-rows", type=int, default=2_000_000, help="rows played before each training pass")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak; decays to 0 on a cosine over --minutes")
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--explore", type=float, default=0.0, help="share of decisions that play a uniform pick among the policy's top --explore-moves")
    ap.add_argument("--explore-moves", type=int, default=4)
    ap.add_argument("--siblings", type=int, default=0, help="train on the positions after each of a root's top N moves, rolled out in shared worlds (0: plain self-play)")
    ap.add_argument("--sibling-worlds", type=int, default=8, help="worlds per root, shared by its moves; half pick and half score the yardstick")
    ap.add_argument("--sibling-share", type=float, default=1 / 3, help="share of self-play decisions that become roots")
    ap.add_argument("--sibling-weight", type=float, default=10.0, help="weight of the error in outcome differences between a root's moves in one world")
    ap.add_argument("--eval-data", nargs="*", default=[], help="label shards: held-out rows scored against their search means")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.players = [int(p) for p in args.players.split(",")]
    assert all(3 <= p <= 7 for p in args.players), "player counts are 3..7"
    assert len(args.players) * VALUE_SEED_GROUP_STRIDE <= VALUE_SEED_STRIDE, "too many player counts for the seed block"
    assert VALUE_SEED_BASE + (args.seed + 1) * VALUE_SEED_STRIDE <= 700_000_000, "value deals would reach the labels'"
    assert args.chunk_rows >= args.minibatch, "a chunk must hold a minibatch"
    assert 0.0 <= args.explore <= 1.0, "--explore is a probability"
    assert args.explore_moves >= 2, "exploring needs an alternative to the top move"
    assert args.siblings == 0 or args.siblings >= 2, "--siblings compares at least two moves"
    assert args.siblings == 0 or args.explore == 0.0, "--siblings roots already play every candidate"
    assert args.sibling_worlds >= 2 and args.sibling_worlds % 2 == 0, "the pick yardstick splits the worlds in halves"
    assert args.siblings * args.sibling_worlds <= BRANCH_TABLES_MAX, "one root's rollouts must fit a branch"
    assert 0.0 < args.sibling_share <= 1.0, "--sibling-share is a probability"
    return args


@dataclass
class Tables:
    """One player count's tables; ``steps`` holds rows until their games end."""

    venv: py7wonders.VecEnv
    game: np.ndarray  # game id per table, unique across the run
    steps: list[tuple[np.ndarray, np.ndarray]]  # (obs float16 [n, D], game * 7 + seat [n])


def train(args) -> None:
    from .trainer import observe_threads

    policy = action_net.load(args.policy).to(args.device).eval()
    games = itertools.count()
    groups = [make_tables(args, policy, k, players, games, observe_threads()) for k, players in enumerate(args.players)]
    observation_size = groups[0].venv.observation_size
    model = (load(args.init) if args.init else ValueNet(observation_size, args.hidden)).to(args.device)
    assert model.config["observation_size"] == observation_size, "the value net reads another observation size"
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    eval_obs, eval_target = load_eval(args.eval_data)
    outcome = Outcomes()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"value: policy={args.policy} players={args.players} tables={args.num_envs} per count, eval rows {len(eval_obs)}, device={args.device}", flush=True)
    best = math.inf
    start = time.time()
    trained = 0
    for chunk in itertools.count():
        eval_mse = mse(model, eval_obs, eval_target, args.device) if len(eval_obs) else math.nan
        if args.siblings:
            # obs [roots, worlds, moves, D]; train on (root, world) groups of moves.
            obs, target = play_siblings(args, policy, groups, rng)
            gain, gain_error, rollouts = pick_gain(model, obs, target, args.device)
            score = -gain
            note = f"{len(obs)} roots; before training: pick gain {gain:+.3f} ± {gain_error:.3f} (rollouts {rollouts:+.3f}), eval MSE {eval_mse:.4f}"
            obs, target = obs.reshape(-1, args.siblings, obs.shape[-1]), target.reshape(-1, args.siblings)
        else:
            obs, target = play_chunk(args, policy, groups, games, outcome, rng)
            chunk_mse = mse(model, obs, target, args.device)
            score = eval_mse if len(eval_obs) else chunk_mse
            note = f"{len(obs)} rows; before training: chunk MSE {chunk_mse:.4f}, eval MSE {eval_mse:.4f}"
            obs, target = obs[:, None], target[:, None]
        if score < best:
            best = score
            save(model, out / "best.pt", rows_trained=trained, score=score, eval_mse=eval_mse, args=vars(args))
        elapsed = time.time() - start
        print(f"{elapsed:6.0f}s  chunk {chunk}: {note}; {trained} rows trained", flush=True)
        if elapsed >= args.minutes * 60:
            break
        train_chunk(args, model, optimizer, obs, target, elapsed)
        trained += obs.shape[0] * obs.shape[1]
        save(model, out / "latest.pt", rows_trained=trained, args=vars(args))
    print(f"done; best score {best:.4f} (eval MSE, or minus the pick gain); {trained} rows trained; checkpoints in {out}", flush=True)


def make_tables(args, policy, index: int, players: int, games: itertools.count, threads: int) -> Tables:
    venv = py7wonders.VecEnv(
        num_envs=args.num_envs,
        players=players,
        seed=VALUE_SEED_BASE + args.seed * VALUE_SEED_STRIDE + index * VALUE_SEED_GROUP_STRIDE,
        wonder_sides=args.wonder_sides,
        canonical_payments=action_net.plays_canonical(policy),
        pass_gain=action_net.uses_pass_gain(policy),
        threads=threads,
    )
    return Tables(venv=venv, game=np.fromiter(games, np.int64, count=args.num_envs), steps=[])


class Outcomes:
    """Final rank score per (game, seat), in a table that grows by doubling."""

    def __init__(self) -> None:
        self.rank = np.full((1024, 7), np.nan, np.float32)

    def record(self, game: int, rank: np.ndarray) -> None:
        while game >= len(self.rank):
            self.rank = np.concatenate([self.rank, np.full_like(self.rank, np.nan)])
        self.rank[game, : len(rank)] = rank

    def lookup(self, key: np.ndarray) -> np.ndarray:
        game, seat = key // 7, key % 7
        known = game < len(self.rank)
        return np.where(known, self.rank[np.minimum(game, len(self.rank) - 1), seat], np.nan)


def play_chunk(args, policy, groups: list[Tables], games: itertools.count, outcome: Outcomes, rng) -> tuple[torch.Tensor, torch.Tensor]:
    """Step every group until ``--chunk-rows`` rows have outcomes; returns
    them and keeps rows of unfinished games for the next chunk."""
    from .trainer import observe_rows, step

    ready_obs: list[np.ndarray] = []
    ready_target: list[np.ndarray] = []
    ready = 0
    while ready < args.chunk_rows:
        for group in groups:
            venv, players = group.venv, group.venv.players
            rows, seat_index = observe_rows(venv, None, half=False)
            group.steps.append((rows.obs.numpy().astype(np.float16), group.game[seat_index // players] * 7 + seat_index % players))
            choices = np.full(venv.num_envs * players, -1, np.int32)
            choices[seat_index] = act(args, policy, rows, rng)
            done, rank_score, _ = step(venv, choices)
            for e in np.nonzero(done)[0]:
                outcome.record(int(group.game[e]), rank_score[e])
                group.game[e] = next(games)
            # A step is complete once every game in it has ended.
            while group.steps and not np.isnan(outcome.lookup(group.steps[0][1])).any():
                obs, key = group.steps.pop(0)
                ready_obs.append(obs)
                ready_target.append(outcome.lookup(key))
                ready += len(obs)
    return torch.from_numpy(np.concatenate(ready_obs)), torch.from_numpy(np.concatenate(ready_target))


def play_siblings(args, policy, groups: list[Tables], rng) -> tuple[torch.Tensor, torch.Tensor]:
    """Step greedy self-play until ``--chunk-rows`` sibling rows are played.
    Returns per root, world and move the root's observation after the move
    [R, W, K, D] and its final rank score [R, W, K]; roots where a move
    ended the game (no observation after it) are dropped."""
    from .trainer import greedy_act, observe_rows, step, top_moves

    roots_per_branch = BRANCH_TABLES_MAX // (args.siblings * args.sibling_worlds)
    obs_parts: list[np.ndarray] = []
    outcome_parts: list[np.ndarray] = []
    ready = 0
    while ready < args.chunk_rows:
        for group in groups:
            venv, players = group.venv, group.venv.players
            rows, seat_index = observe_rows(venv, None, half=False)
            candidates, valid = top_moves(policy, rows, args.siblings)
            roots = np.nonzero(valid.all(1) & (rng.random(len(rows)) < args.sibling_share))[0]
            for first in range(0, len(roots), roots_per_branch):
                obs, outcome = sibling_rollouts(args, policy, venv, rows, seat_index, candidates, roots[first : first + roots_per_branch], rng)
                kept = ~np.isnan(obs[..., 0]).any(axis=(1, 2))
                obs_parts.append(obs[kept])
                outcome_parts.append(outcome[kept])
                ready += int(kept.sum()) * args.sibling_worlds * args.siblings
            choices = np.full(venv.num_envs * players, -1, np.int32)
            choices[seat_index] = greedy_act(policy, rows)[0].numpy()
            step(venv, choices)
    return torch.from_numpy(np.concatenate(obs_parts)), torch.from_numpy(np.concatenate(outcome_parts))


def sibling_rollouts(args, policy, venv, rows, seat_index: np.ndarray, candidates: np.ndarray, roots: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Each root's candidate moves, each in every world (the moves share a
    world's seed: common random numbers), rolled out to the end."""
    from .trainer import rollout_values

    players, worlds, moves = venv.players, args.sibling_worlds, args.siblings
    r, w, c = (a.ravel() for a in np.meshgrid(roots, np.arange(worlds), np.arange(moves), indexing="ij"))
    seats = seat_index[r] % players
    seeds = int(rng.integers(2**62)) + r * worlds + w
    branch = venv.branch((seat_index[r] // players).tolist(), seats.tolist(), seeds.tolist(), oracle=False)
    successor = np.full((len(r), venv.observation_size), np.nan, np.float32)
    outcome = rollout_values(policy, branch, seats, candidates[r, c], rows.counts.numpy()[r], SIBLING_ROLLOUT, successor)
    shape = (len(roots), worlds, moves)
    return successor.astype(np.float16).reshape(*shape, -1), outcome.reshape(shape)


def act(args, policy, rows, rng) -> np.ndarray:
    """The policy's top move per row; with ``--explore``, a share of rows
    play a uniform pick among its top ``--explore-moves`` instead."""
    from .trainer import policy_act, top_moves

    choice = policy_act(policy, rows, sample=False)[0].numpy()
    explore = np.nonzero(rng.random(len(choice)) < args.explore)[0]
    if len(explore):
        candidates, valid = top_moves(policy, rows.select(torch.from_numpy(explore)), args.explore_moves)
        # A uniform pick among each row's valid candidates (the top move always is).
        pick = np.floor(rng.random(len(explore)) * valid.sum(1)).astype(np.int64)
        choice[explore] = candidates[np.arange(len(explore)), pick]
    return choice


def train_chunk(args, model: ValueNet, optimizer, obs: torch.Tensor, target: torch.Tensor, elapsed: float) -> None:
    """One pass over the chunk's groups: obs [G, K, D], target [G, K], where
    a group is one root's K moves in one world (K = 1 without --siblings).
    The learning rate follows a cosine over the run's wall clock."""
    for group in optimizer.param_groups:
        group["lr"] = args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, elapsed / (args.minutes * 60))))
    model.train()
    moves = obs.shape[1]
    for batch in torch.randperm(len(obs)).split(max(1, args.minibatch // moves)):
        prediction = model(obs[batch].to(args.device))
        truth = target[batch].to(args.device)
        loss = ((prediction - truth) ** 2).mean()
        if moves > 1:
            spread = (prediction - prediction.mean(1, keepdim=True)) - (truth - truth.mean(1, keepdim=True))
            loss = loss + args.sibling_weight * (spread**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()


def mse(model: ValueNet, obs: torch.Tensor, target: torch.Tensor, device) -> float:
    return float(((predict(model, obs, device) - target) ** 2).mean()) if len(obs) else math.nan


def predict(model: ValueNet, obs: torch.Tensor, device) -> torch.Tensor:
    """The net on obs [..., D], in chunks: values [...] on the CPU."""
    flat = obs.reshape(-1, obs.shape[-1])
    with torch.no_grad():
        values = [model(flat[first : first + EVAL_CHUNK_ROWS].to(device)).cpu() for first in range(0, len(flat), EVAL_CHUNK_ROWS)]
    return torch.cat(values).reshape(obs.shape[:-1]) if values else torch.zeros(obs.shape[:-1])


def pick_gain(model: ValueNet, obs: torch.Tensor, outcome: torch.Tensor, device) -> tuple[float, float, float]:
    """The --siblings yardstick on roots obs [R, W, K, D], outcome [R, W, K]:
    the move the net picks by its mean over the first half of the worlds,
    scored by the other half's outcomes, minus the policy's top move's (rank
    score x100); its standard error; and the same for picking by the first
    half's outcomes (a full-rollout search's gain, the ceiling)."""
    half = obs.shape[1] // 2
    truth = outcome[:, half:].mean(1)
    at = torch.arange(len(truth))
    gain = (truth[at, predict(model, obs[:, :half], device).mean(1).argmax(1)] - truth[:, 0]) * 100
    rollouts = (truth[at, outcome[:, :half].mean(1).argmax(1)] - truth[:, 0]) * 100
    return float(gain.mean()), float(gain.std() / math.sqrt(len(gain))), float(rollouts.mean())


def load_eval(paths: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Label shards' observations and their top move's search mean."""
    obs, target = [], []
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        obs.append(shard["obs"].half())
        target.append(shard["mean"][:, 0].float())
    if not obs:
        return torch.zeros((0, 0)), torch.zeros(0)
    return torch.cat(obs), torch.cat(target)
