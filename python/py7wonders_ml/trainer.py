"""Train the action-scoring policy (schema v3) on batched base-game tables.

Two modes, run in this order:

    # 1. Imitate the teacher (`--teacher`, default the tuned heuristic) with
    #    online DAgger: the teacher labels every decision, while the network
    #    increasingly drives play itself, so it learns to recover from its own
    #    mistakes.
    cd python && uv run python -m py7wonders_ml.trainer imitate --out checkpoints_action/imitate

    # 2. Improve past it with PPO, starting from the imitation checkpoint.
    #    Learner seats play teacher opponents (and itself on some tables);
    #    the reward is the arena's rank score, so training and evaluation agree.
    cd python && uv run python -m py7wonders_ml.trainer selfplay \\
        --init checkpoints_action/imitate/best.pt --out checkpoints_action/ppo

Both modes evaluate on the quick arena suite every ``--eval-every`` iterations,
write ``latest.pt`` and keep ``best.pt`` by arena strength. Confirm a new best
with the standard suite and ``benchmark compare`` before relying on it.

Decisions are stored ragged: only real legal actions are kept (a state can
have 300+ once every payment split counts), and minibatches group rows of
similar width so padding stays small.

Budget: 2 threads and the 4 GB footprint watchdog via ``apply_limits()``; the
imitation replay buffer is capped by ``--buffer-mb``.
"""

from __future__ import annotations

from .resources import apply_limits, footprint_mb

apply_limits()

import argparse  # noqa: E402
import copy  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Iterator  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net  # noqa: E402
from .action_net import ActionScoringNet  # noqa: E402

# Training deals must stay clear of the arena's held-out seeds.
ARENA_DEAL_BASE = 900_000_000
SEED_STRIDE = 10_000_000  # seeds per VecEnv; each finished table uses one
INFERENCE_SLOTS = 65_536  # padded action slots per no-grad forward pass while acting
WANDB_PROJECT = "7-wonders"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # TF32 matmuls: several times faster on the GPU's tensor cores, and
    # plenty precise for a policy trained with clipped, noisy gradients.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    venvs = make_venvs(args)
    model = initial_model(args, venvs[0]).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    out = Path(args.out)
    best = -math.inf
    t0 = time.time()
    imitation = ImitationState(venvs)
    # A frozen checkpoint in the non-learner seats of some tables: once the
    # learner beats the teacher, the teacher alone stops teaching it much.
    opponent = initial_opponent(args, venvs[0])
    print(f"{args.mode}: players={args.players} envs={args.num_envs} params={param_count(model):,} device={args.device}")
    tracker = start_tracking(args, param_count(model))
    for iteration in range(1, args.iterations + 1):
        clock = Stopwatch()
        if args.mode == "imitate":
            stats = imitate_iteration(args, iteration, model, optimizer, venvs, imitation, rng, clock)
        else:
            stats = selfplay_iteration(args, model, optimizer, venvs, rng, clock, opponent)
        current, peak = footprint_mb()
        line = "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items())
        print(f"[{iteration:>4}] {time.time() - t0:6.0f}s  {line}  mem={current:.0f}/{peak:.0f}MB", flush=True)
        print(f"       seconds {clock}", flush=True)
        metrics = {**stats, **{f"seconds/{phase}": s for phase, s in clock.seconds.items()}, "memory_mb": current}
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            eval_start = time.perf_counter()
            strength = arena_strength(model)
            meta = {"mode": args.mode, "iteration": iteration, "quick_strength": strength, "args": vars(args)}
            action_net.save(model, out / "latest.pt", **meta)
            note = ""
            if strength > best:
                best = strength
                action_net.save(model, out / "best.pt", **meta)
                note = "  (new best)"
            print(f"       quick arena strength {strength:.1f}{note} ({time.perf_counter() - eval_start:.1f} s)", flush=True)
            metrics |= {"quick_strength": strength, "quick_strength_best": best, "seconds/eval": time.perf_counter() - eval_start}
        if tracker is not None:
            tracker.log(metrics, step=iteration)
    print(f"done; best quick strength {best:.1f}; checkpoints in {out}")
    if tracker is not None:
        tracker.summary["best_quick_strength"] = best
        tracker.finish()


def start_tracking(args, params: int):
    """A Weights & Biases run when ``WANDB_API_KEY`` is set (molab), else None.

    The run takes its name from the output directory, which the queue sets to
    the run name, so wandb, Hugging Face and the logs all agree.
    """
    if not os.environ.get("WANDB_API_KEY"):
        return None
    import wandb  # Only molab installs it; a key without the package is a setup error.

    config = {k: v for k, v in vars(args).items() if k != "device"} | {"params": params, "device": str(args.device)}
    return wandb.init(project=WANDB_PROJECT, name=Path(args.out).name, group=args.mode, config=config)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.trainer")
    ap.add_argument("mode", choices=["imitate", "selfplay"])
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--init", help="start from this action-scoring checkpoint")
    ap.add_argument("--players", default="3,7", help="comma-separated player counts")
    ap.add_argument("--num-envs", type=int, default=64, help="tables per player count")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="where the network trains and acts; the tables always run on the CPU",
    )
    ap.add_argument(
        "--teacher",
        choices=("tuned", "heuristic"),
        default="tuned",
        help="built-in agent that labels imitation and plays the opponent seats",
    )
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--card-dim", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2, help="linear layers in each encoder")
    ap.add_argument("--minibatch-slots", type=int, default=16_384, help="padded action slots per minibatch")
    ap.add_argument("--value-coef", type=float, default=0.5)
    # Imitation.
    ap.add_argument("--steps", type=int, default=40, help="imitate: table steps per iteration")
    ap.add_argument("--epochs", type=int, default=1, help="imitate: passes over the buffer per iteration")
    ap.add_argument("--buffer-mb", type=float, default=600.0, help="imitate: replay cap")
    ap.add_argument(
        "--expert-until",
        type=float,
        default=0.5,
        help="imitate: share of iterations over which the teacher's share of play decays to 0",
    )
    # Self-play (PPO).
    ap.add_argument("--games", type=int, default=256, help="selfplay: finished tables per iteration")
    ap.add_argument(
        "--self-play-share",
        type=float,
        default=0.25,
        help="selfplay: share of tables where every seat is the learner",
    )
    ap.add_argument("--opponent", help="selfplay: frozen action-scoring checkpoint for opponent seats")
    ap.add_argument(
        "--opponent-share",
        type=float,
        default=0.5,
        help="selfplay: share of tables where --opponent, not the teacher, fills the other seats",
    )
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--kl-max", type=float, default=0.03)
    args = ap.parse_args(argv)
    args.players = [int(p) for p in args.players.split(",")]
    if args.mode == "selfplay" and not args.init:
        print("warning: selfplay without --init starts from a random policy")
    return args


def make_venvs(args) -> list[py7wonders.VecEnv]:
    venvs = []
    for k, players in enumerate(args.players):
        base = (args.seed * len(args.players) + k) * SEED_STRIDE
        assert base + SEED_STRIDE <= ARENA_DEAL_BASE, "training seeds would reach the arena deals"
        venvs.append(py7wonders.VecEnv(num_envs=args.num_envs, players=players, seed=base))
    return venvs


def initial_model(args, venv: py7wonders.VecEnv) -> ActionScoringNet:
    if args.init:
        model = action_net.load(args.init)
        action_net.grow_card_vocab(model, venv.card_vocab_size)
    else:
        model = ActionScoringNet(
            venv.observation_size, venv.action_size, venv.card_vocab_size, args.hidden, args.card_dim, args.depth
        )
    assert model.config["obs_size"] == venv.observation_size
    assert model.config["action_size"] == venv.action_size
    assert model.config["card_vocab"] == venv.card_vocab_size
    return model


def initial_opponent(args, venv: py7wonders.VecEnv) -> ActionScoringNet | None:
    if not args.opponent:
        return None
    opponent = action_net.load(args.opponent).to(args.device)
    assert opponent.config["card_vocab"] == venv.card_vocab_size
    return opponent


def opponent_table(seed: int, share: float) -> bool:
    """Whether a deal seats the ``--opponent`` checkpoint (rather than the
    teacher) in its non-learner seats, fixed per deal by its seed. Uses other
    seed bits than ``learner_seats``, so the two choices are independent."""
    return (seed * 2246822519 % 2**32) / 2**32 < share


def param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class Stopwatch:
    """Seconds per phase of one iteration, so the log shows where time goes.

    ``table`` is Rust (observe, teacher, step), ``act`` the policy's forward
    passes, ``book`` Python bookkeeping, ``update`` the gradient steps. Device
    work is timed up to its synchronising copy back to the CPU.
    """

    def __init__(self) -> None:
        self.seconds: defaultdict[str, float] = defaultdict(float)

    @contextmanager
    def __call__(self, phase: str) -> Iterator[None]:
        start = time.perf_counter()
        yield
        self.seconds[phase] += time.perf_counter() - start

    def __str__(self) -> str:
        return " ".join(f"{phase}={s:.2f}" for phase, s in self.seconds.items())


# ---- Decisions, stored ragged ------------------------------------------------


@dataclass
class Rows:
    """Decisions with their legal actions stored back to back.

    Row ``i`` owns actions ``offsets[i] : offsets[i] + counts[i]``.
    """

    obs: torch.Tensor  # [N, D] float32
    action_features: torch.Tensor  # [M, F] float32, or float16 in the replay buffer
    action_ids: torch.Tensor  # [M] int64, card id + 1
    offsets: torch.Tensor  # [N] int64
    counts: torch.Tensor  # [N] int64, >= 1
    target: torch.Tensor  # [N] int64: teacher label (imitate) or action taken (selfplay)
    value_target: torch.Tensor  # [N] float32, NaN until the table finishes
    logp: torch.Tensor  # [N] behaviour log-probability (selfplay; else 0)
    value: torch.Tensor  # [N] value estimate when acting (selfplay; else 0)

    def __len__(self) -> int:
        return len(self.counts)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values())

    def batch(self, index: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Padded model inputs for rows ``index`` on ``device``: obs, features [B, W, F], ids [B, W]."""
        counts = self.counts[index]
        slots = torch.arange(int(counts.max()))
        valid = slots[None, :] < counts[:, None]
        positions = (self.offsets[index][:, None] + slots[None, :]).clamp(max=len(self.action_ids) - 1)
        features = self.action_features[positions].float() * valid[..., None]
        ids = self.action_ids[positions] * valid
        return self.obs[index].to(device), features.to(device), ids.to(device)

    def select(self, index: torch.Tensor) -> Rows:
        counts = self.counts[index]
        offsets = torch.cumsum(counts, 0) - counts
        within = torch.arange(int(counts.sum())) - torch.repeat_interleave(offsets, counts)
        positions = torch.repeat_interleave(self.offsets[index], counts) + within
        return Rows(
            obs=self.obs[index],
            action_features=self.action_features[positions],
            action_ids=self.action_ids[positions],
            offsets=offsets,
            counts=counts,
            target=self.target[index],
            value_target=self.value_target[index],
            logp=self.logp[index],
            value=self.value[index],
        )


def observe_rows(venv: py7wonders.VecEnv, encode: np.ndarray | None, half: bool) -> tuple[Rows, np.ndarray]:
    """Observe ``venv`` and return the rows of acting seats that ``encode``
    selects ([E * P] bool; ``None`` takes every seat), with their indices into
    all table seats. Rust encodes only those seats."""
    mask = None if encode is None else encode.astype(np.uint8).tobytes()
    counts, obs, features, ids = venv.observe(mask)
    counts = np.frombuffer(counts, np.int32)
    acting = counts > 0
    index = np.nonzero(acting if encode is None else acting & encode)[0]
    counts_kept = torch.from_numpy(counts[index].astype(np.int64))
    action_features = torch.from_numpy(np.frombuffer(features, np.float32).reshape(-1, venv.action_size).copy())
    assert len(action_features) == int(counts_kept.sum()), "observe returned a different action count"
    n = len(index)
    rows = Rows(
        obs=torch.from_numpy(np.frombuffer(obs, np.float32).reshape(n, venv.observation_size).copy()),
        action_features=action_features.half() if half else action_features,
        action_ids=torch.from_numpy(np.frombuffer(ids, np.int32).astype(np.int64)),
        offsets=torch.cumsum(counts_kept, 0) - counts_kept,
        counts=counts_kept,
        target=torch.zeros(n, dtype=torch.int64),
        value_target=torch.full((n,), float("nan")),
        logp=torch.zeros(n),
        value=torch.zeros(n),
    )
    return rows, index


def concat(parts: list[Rows]) -> Rows:
    shifts = torch.cumsum(torch.tensor([0] + [len(p.action_ids) for p in parts[:-1]]), 0)

    def cat(name: str) -> torch.Tensor:
        return torch.cat([getattr(p, name) for p in parts])

    return Rows(
        obs=cat("obs"),
        action_features=cat("action_features"),
        action_ids=cat("action_ids"),
        offsets=torch.cat([p.offsets + shift for p, shift in zip(parts, shifts)]),
        counts=cat("counts"),
        target=cat("target"),
        value_target=cat("value_target"),
        logp=cat("logp"),
        value=cat("value"),
    )


def width_groups(counts: torch.Tensor, slots_max: int, rng: np.random.Generator | None) -> list[torch.Tensor]:
    """Split rows into groups of similar action count, each padding to at most
    ``slots_max`` (rows x widest row) so activation memory stays bounded.

    With ``rng``, ties are broken randomly and group order is shuffled (for
    training); without, the split is deterministic (for acting).
    """
    keys = counts.numpy().astype(np.float64)
    if rng is not None:
        keys = keys + rng.random(len(keys))
    order = np.argsort(keys, kind="stable")
    widths = counts.numpy()[order]
    assert widths.max(initial=0) <= slots_max, "one row exceeds the slot budget"
    groups = []
    start = 0
    while start < len(order):
        # Widths ascend, so the last row sets the padding; shrink until it fits.
        size = min(len(order) - start, slots_max // int(widths[start]))
        while size * int(widths[start + size - 1]) > slots_max:
            size = slots_max // int(widths[start + size - 1])
        groups.append(torch.from_numpy(order[start : start + size]))
        start += size
    if rng is None:
        return groups
    return [groups[i] for i in rng.permutation(len(groups))]


def policy_act(model: ActionScoringNet, rows: Rows, sample: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(choice, log-probability, value) per row; greedy unless ``sample``."""
    n = len(rows)
    choice = torch.zeros(n, dtype=torch.int64)
    logp = torch.zeros(n)
    value = torch.zeros(n)
    with torch.no_grad():
        for index in width_groups(rows.counts, INFERENCE_SLOTS, None):
            logits, v = model(*rows.batch(index, device_of(model)))
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample() if sample else logits.argmax(-1)
            choice[index] = a.cpu()
            logp[index] = dist.log_prob(a).cpu()
            value[index] = v.cpu()
    return choice, logp, value


def device_of(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def step(venv: py7wonders.VecEnv, choices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply choices; returns (done [E] bool, rank_score [E, P])."""
    done, rank_score, _ = venv.step(choices.astype(np.int32).tobytes())
    return (
        np.frombuffer(done, np.uint8).astype(bool),
        np.frombuffer(rank_score, np.float32).reshape(venv.num_envs, venv.players),
    )


class Pending:
    """Rows of tables still playing: per table, (rows, row index, seat)."""

    def __init__(self, num_envs: int):
        self.tables: list[list[tuple[Rows, int, int]]] = [[] for _ in range(num_envs)]

    def add(self, rows: Rows, seat_index: np.ndarray, players: int) -> None:
        for i, s in enumerate(seat_index):
            self.tables[s // players].append((rows, i, s % players))

    def take(self, table: int) -> list[tuple[Rows, int, int]]:
        out, self.tables[table] = self.tables[table], []
        return out


# ---- Imitation (DAgger) -----------------------------------------------------


class ImitationState:
    """Carried across iterations: the replay buffer, steps waiting for their
    tables to finish (value targets), and unfinished rows per VecEnv."""

    def __init__(self, venvs: list[py7wonders.VecEnv]):
        self.buffer: Rows | None = None
        self.waiting: list[Rows] = []
        self.pending = [Pending(v.num_envs) for v in venvs]


def imitate_iteration(args, iteration, model, optimizer, venvs, state: ImitationState, rng, clock: Stopwatch) -> dict:
    decay = max(1.0, args.expert_until * args.iterations)
    expert_share = max(0.0, 1.0 - (iteration - 1) / decay)
    agree = total = 0
    for venv, pending in zip(venvs, state.pending):
        for _ in range(args.steps):
            with clock("table"):
                rows, seat_index = observe_rows(venv, None, half=True)
                labels = np.frombuffer(venv.agent_choices(args.teacher), np.int32)
            rows.target = torch.from_numpy(labels[seat_index].astype(np.int64))
            with clock("act"):
                own, _, _ = policy_act(model, rows, sample=False)
            with clock("book"):
                agree += int((own == rows.target).sum())
                total += len(rows)
                choices = labels.copy()
                follow_model = rng.random(len(rows)) >= expert_share
                choices[seat_index[follow_model]] = own.numpy()[follow_model]
                pending.add(rows, seat_index, venv.players)
                state.waiting.append(rows)
            with clock("table"):
                done, rank_score = step(venv, choices)
            with clock("book"):
                settle(pending, done, rank_score)
    # Steps whose tables have all finished join the buffer; the rest wait.
    ready = [r for r in state.waiting if not torch.isnan(r.value_target).any()]
    state.waiting = [r for r in state.waiting if torch.isnan(r.value_target).any()]
    if ready:
        budget = int(args.buffer_mb * 2**20)
        kept = []
        if state.buffer is not None:
            room = budget - sum(r.nbytes() for r in ready)
            if room > 0:
                kept = [evict_oldest(state.buffer, room)]
            state.buffer = None
        state.buffer = evict_oldest(concat(kept + ready), budget)
        del kept
    with clock("update"):
        losses = train_imitation(args, model, optimizer, state.buffer, rng) if state.buffer is not None else {}
    buffer_mb = state.buffer.nbytes() / 2**20 if state.buffer is not None else 0.0
    return {"expert": expert_share, "agree": agree / max(1, total), **losses, "buffer_mb": buffer_mb}


def settle(pending: Pending, done: np.ndarray, rank_score: np.ndarray) -> None:
    """Write each finished table's rank scores into its rows' value targets."""
    for e in np.nonzero(done)[0]:
        for rows, i, seat in pending.take(e):
            rows.value_target[i] = float(rank_score[e, seat])


def evict_oldest(buffer: Rows, budget_bytes: int) -> Rows:
    if buffer.nbytes() <= budget_bytes:
        return buffer
    keep = int(len(buffer) * budget_bytes / buffer.nbytes())
    return buffer.select(torch.arange(len(buffer) - keep, len(buffer)))


def train_imitation(args, model, optimizer, buffer: Rows, rng) -> dict:
    device = device_of(model)
    model.train()
    policy_sum = value_sum = 0.0
    batches = 0
    for _ in range(args.epochs):
        for index in width_groups(buffer.counts, args.minibatch_slots, rng):
            logits, value = model(*buffer.batch(index, device))
            policy_loss = F.cross_entropy(logits, buffer.target[index].to(device))
            value_loss = F.mse_loss(value, buffer.value_target[index].to(device))
            loss = policy_loss + args.value_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            policy_sum += policy_loss.item()
            value_sum += value_loss.item()
            batches += 1
    model.eval()
    return {"policy_loss": policy_sum / batches, "value_loss": value_sum / batches}


# ---- Self-play (PPO) --------------------------------------------------------


def learner_seats(seed: int, players: int, self_play_share: float) -> np.ndarray:
    """Which seats the learner plays at a table, fixed per deal by its seed.

    Most tables seat one learner (rotating with the seed) among teacher
    opponents; a ``self_play_share`` of tables seat the learner everywhere.
    """
    mask = np.zeros(players, bool)
    if (seed * 2654435761 % 2**32) / 2**32 < self_play_share:
        mask[:] = True
    else:
        mask[seed % players] = True
    return mask


def selfplay_iteration(args, model, optimizer, venvs, rng, clock: Stopwatch, opponent=None) -> dict:
    collected: list[Rows] = []
    learner_rank: list[float] = []
    finished = steps = 0
    games_per_venv = max(1, args.games // len(venvs))
    for venv in venvs:
        players = venv.players
        pending = Pending(venv.num_envs)
        done_here = 0
        # A table finishes in ~20 steps; the bound only guards against a stall.
        for _ in range(100 * games_per_venv):
            if done_here >= games_per_venv:
                break
            steps += 1
            with clock("book"):
                seeds = venv.seeds()
                learner = np.concatenate([learner_seats(s, players, args.self_play_share) for s in seeds])
                # Seats the checkpoint opponent plays; the teacher plays the rest.
                ckpt = np.zeros_like(learner)
                if opponent is not None:
                    table_ckpt = np.concatenate([np.full(players, opponent_table(s, args.opponent_share)) for s in seeds])
                    ckpt = table_ckpt & ~learner
            with clock("table"):
                rows, seat_index = observe_rows(venv, learner | ckpt, False)
                choices = np.frombuffer(venv.agent_choices(args.teacher), np.int32).copy()
            if ckpt.any():
                with clock("act"):
                    is_ckpt = ckpt[seat_index]
                    opp_rows = rows.select(torch.from_numpy(np.nonzero(is_ckpt)[0]))
                    rows = rows.select(torch.from_numpy(np.nonzero(~is_ckpt)[0]))
                    opp_index, seat_index = seat_index[is_ckpt], seat_index[~is_ckpt]
                    if len(opp_rows):
                        choices[opp_index] = policy_act(opponent, opp_rows, sample=False)[0].numpy()
            if len(rows):
                with clock("act"):
                    rows.target, rows.logp, rows.value = policy_act(model, rows, sample=True)
                with clock("book"):
                    choices[seat_index] = rows.target.numpy()
                    pending.add(rows, seat_index, players)
                    collected.append(rows)
            with clock("table"):
                done, rank_score = step(venv, choices)
            with clock("book"):
                for e in np.nonzero(done)[0]:
                    finish_trajectories(pending.take(e), rank_score[e], args.gae_lambda)
                    learner_rank.extend(rank_score[e][learner_seats(seeds[e], players, args.self_play_share)])
                    done_here += 1
        finished += done_here
        # Rows of tables still playing keep NaN targets and are left out.
    with clock("update"):
        stats = ppo_update(args, model, optimizer, collected, rng)
    return {"games": finished, "steps": steps, "learner_rank": float(np.mean(learner_rank)), **stats}


def finish_trajectories(rows: list[tuple[Rows, int, int]], rank_score: np.ndarray, lam: float) -> None:
    """GAE (gamma = 1) per seat; the only reward is the final rank score.

    Writes the return target into ``value_target``; the advantage is
    recovered as ``value_target - value``.
    """
    by_seat: dict[int, list[tuple[Rows, int]]] = {}
    for r, i, seat in rows:
        by_seat.setdefault(seat, []).append((r, i))
    for seat, trajectory in by_seat.items():
        next_value = float(rank_score[seat])
        advantage = 0.0
        for r, i in reversed(trajectory):
            v = float(r.value[i])
            advantage = (next_value - v) + lam * advantage
            r.value_target[i] = advantage + v
            next_value = v


def ppo_update(args, model, optimizer, collected: list[Rows], rng) -> dict:
    """Clipped PPO over every finished-game row, in width-grouped minibatches."""
    data = concat(collected)
    data = data.select(torch.nonzero(~torch.isnan(data.value_target)).squeeze(-1))
    assert len(data), "no finished learner games this iteration; raise --games"
    advantage = data.value_target - data.value
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
    device = device_of(model)
    advantage = advantage.to(device)
    target = data.target.to(device)
    old_logp = data.logp.to(device)
    value_target = data.value_target.to(device)
    model.train()
    totals = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0}
    batches = epochs = 0
    kl = 0.0
    for _ in range(args.ppo_epochs):
        epochs += 1
        kl_sum = 0.0
        groups = width_groups(data.counts, args.minibatch_slots, rng)
        for index in groups:
            logits, value = model(*data.batch(index, device))
            index = index.to(device)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(target[index])
            ratio = torch.exp(logp - old_logp[index])
            adv = advantage[index]
            pi_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
            v_loss = F.mse_loss(value, value_target[index])
            entropy = dist.entropy().mean()
            loss = pi_loss + args.value_coef * v_loss - args.entropy_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            kl_sum += (old_logp[index] - logp).mean().item()
            totals["pi_loss"] += pi_loss.item()
            totals["v_loss"] += v_loss.item()
            totals["entropy"] += entropy.item()
            batches += 1
        kl = kl_sum / len(groups)
        if kl > args.kl_max:
            break
    model.eval()
    return {"rows": len(data), **{k: v / batches for k, v in totals.items()}, "kl": kl, "epochs": epochs}


# ---- Evaluation ---------------------------------------------------------------


def arena_strength(model: ActionScoringNet, suite: str = "quick") -> float:
    """Headline strength on the arena's held-out deals (50 = parity with the champion)."""
    from . import benchmark

    heads = [s for s in benchmark.SUITES[suite] if s.headline]
    device = device_of(model)
    candidate = copy.deepcopy(model)
    results = []
    for s in heads:
        assert s.opponent.startswith("ckpt:"), f"{s.name}: the batched eval plays networks only"
        results.append(benchmark.run_suite_batched(candidate, champion(s.opponent[5:]), s, device)["rank_score"])
    return 100 * float(np.mean(results))


_CHAMPIONS: dict[str, ActionScoringNet] = {}


def champion(path: str) -> ActionScoringNet:
    """The arena opponent network, loaded once per process."""
    if path not in _CHAMPIONS:
        _CHAMPIONS[path] = action_net.load(path)
    return _CHAMPIONS[path]


if __name__ == "__main__":
    main()
