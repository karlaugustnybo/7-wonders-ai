"""Rollout and engine throughput: Rust `VecEnv` + torch against the GPU engine.

Primary: search rollouts. A persona network plays every seat of determinized
mid-game worlds (`VecEnv.branch`) to the end, as `trainer.rollout_values`
does. The CPU baseline is `rollout_values` itself on 8192-copy branches (the
most `branch` makes, by default); the GPU plays the same exported worlds with
`gpu_rollout.play_out`, first on those very copies (their results must agree)
and then on larger batches. Secondary: the engine alone with uniformly random
legal moves, full games from the deal.

    python -m py7wonders_ml.gpu_bench --model PATH --players 4 --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import py7wonders

from . import action_net, gpu_diff, resources, trainer
from .gpu_engine import ENGINE_MODES, PHASE_DISCARD_BUILD, PHASE_DRAFT, PHASE_OVER, Content, Engine
from .gpu_rollout import STEPS_MAX, GreedyPolicy, play_out

BRANCH_COPIES_MAX = 8192  # VecEnv.branch's limit
VEC_ENVS_MAX = 1024  # VecEnv's num_envs limit
PROFILE_STEPS = 6  # Age I's drafting steps


def main(argv: list[str] | None = None) -> None:
    resources.apply_limits()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="persona checkpoint (ActionScoringNet)")
    parser.add_argument("--players", type=int, nargs="*", default=[4, 7])
    parser.add_argument("--sides", default="random")
    parser.add_argument("--copies", type=int, default=BRANCH_COPIES_MAX, help="tables per Rust branch")
    parser.add_argument("--roots", type=int, default=256, help="mid-game positions per branch")
    parser.add_argument("--mid-steps", type=int, default=7, help="greedy steps from the deal to the roots")
    parser.add_argument("--cpu-repeats", type=int, default=3, help="8192-copy branches timed on the CPU path")
    parser.add_argument("--gpu-tables", type=int, nargs="*", default=[8192, 32768, 131072])
    parser.add_argument("--engine-tables", type=int, nargs="*", default=[8192, 65536, 262144])
    parser.add_argument("--cpu-threads", type=int, default=4, help="VecEnv threads (molab has 4 cores)")
    parser.add_argument(
        "--dtype",
        nargs="+",
        choices=["float32", "bfloat16", "float16"],
        default=["float32"],
        help="the GPU policy's precisions, each timed and checked for agreement",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--label-rows", type=int, default=0, help="time offline_exit's search on this many positions, CPU and GPU rollouts (0: skip)")
    parser.add_argument("--label-worlds", type=int, default=64)
    parser.add_argument(
        "--engine",
        nargs="+",
        choices=list(ENGINE_MODES),
        default=["eager"],
        help="gpu_engine.ENGINE_MODES, run in turn",
    )
    parser.add_argument(
        "--diff-games", type=int, nargs="+", default=[0], help="per --engine mode: first check it against Rust over this many random games"
    )
    parser.add_argument("--diff-model-games", type=int, nargs="+", default=[0], help="per --engine mode: and over this many games of --model's moves")
    args = parser.parse_args(argv)
    assert 1 <= args.copies <= BRANCH_COPIES_MAX
    torch.backends.cuda.matmul.allow_tf32 = False  # exact float32 matmuls, as on the CPU
    model = action_net.load(args.model).to(args.device).eval()
    content = Content(args.device)
    policies = {dtype: GreedyPolicy(model, content, getattr(torch, dtype)) for dtype in args.dtype}
    log(f"device {describe(args.device)}, model {args.model}, dtypes {args.dtype}, cpu threads {args.cpu_threads}")
    diff_games = per_mode(args.engine, args.diff_games)
    diff_model_games = per_mode(args.engine, args.diff_model_games)
    results = []
    for mode in args.engine:
        flags = ["--engine", mode]
        log(f"engine {mode}")
        # Any difference raises: no throughput is reported for an engine that is wrong.
        if diff_games[mode]:
            gpu_diff.main(["--games", str(diff_games[mode]), "--num-envs", "1024", "--device", args.device, *flags])
        if diff_model_games[mode]:
            gpu_diff.main(["--games", str(diff_model_games[mode]), "--num-envs", "512", "--device", args.device, "--model", args.model, *flags])
        for players in args.players:
            engine = Engine(content, players, args.sides, mode)
            for result in (
                rollouts(args, model, policies, engine),
                *(profile(engine, policies[dtype], dtype, max(args.gpu_tables), args.seed) for dtype in policies),
                engine_only(args, engine),
                *([labelling(args, model, players)] if args.label_rows and mode == args.engine[0] else []),
            ):
                results.append({"engine": mode, **result})
            # Written after every configuration, so a later failure keeps these.
            if args.out is not None:
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / "gpu_bench.json").write_text(json.dumps(results, indent=1))


def per_mode(modes: list[str], counts: list[int]) -> dict[str, int]:
    """One count for every mode, or one count per mode."""
    if len(counts) == 1:
        counts = counts * len(modes)
    assert len(counts) == len(modes), f"give one count or one per --engine mode ({modes})"
    return dict(zip(modes, counts, strict=True))


def log(message: str) -> None:
    print(f"[gpu_bench {time.strftime('%H:%M:%S')}] {message}", flush=True)


def describe(device: str) -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(device)
    return device


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


# -- rollouts ------------------------------------------------------------------


def rollouts(args, model, policies: dict[str, GreedyPolicy], engine: Engine) -> dict:
    players = engine.players
    venv, roots = mid_game(args, model, players)
    worlds = args.copies // len(roots)
    copies = len(roots) * worlds
    seed_next = [args.seed * 1_000_003 + 17]

    def branch():
        seeds = (seed_next[0] + np.arange(copies)).tolist()
        seed_next[0] += copies
        tables = np.repeat(roots, worlds).tolist()
        return venv.branch(tables, [0] * copies, seeds)

    # The root (seat 0) plays its first action, slot 0 (discard its first
    # card, always legal), then the network plays every seat.
    forced = np.zeros(copies, np.int64)
    counts = np.asarray(root_counts(venv, players))[np.repeat(roots, worlds)]
    rollout_args = SimpleNamespace(
        rollout="network",
        rollout_depth=0,
        rollout_sample=False,
        rollout_opponent_temperature=0.0,
        value_model=None,
    )

    # CPU path: Rust steps the copies, torch on --device scores the moves.
    cpu_seconds = 0.0
    cpu_values, decisions = [], 0
    gpu_values: dict[str, list[np.ndarray]] = {dtype: [] for dtype in policies}
    for _ in range(args.cpu_repeats):
        copy = branch()
        words = np.frombuffer(copy.export_states(), np.int32).reshape(copies, -1).copy()
        sync(args.device)
        start = time.perf_counter()
        values = trainer.rollout_values(model, copy, np.zeros(copies, np.int64), forced, counts, rollout_args)
        sync(args.device)
        cpu_seconds += time.perf_counter() - start
        cpu_values.append(values)
        for dtype, policy in policies.items():
            result = gpu_play(engine, policy, words)
            gpu_values[dtype].append(result["values"])
        decisions += result["decisions"]  # the last policy's; the CPU's when they agree
    cpu_values = np.concatenate(cpu_values)
    agree = {dtype: float((cpu_values == np.concatenate(values)).mean()) for dtype, values in gpu_values.items()}
    means = ", ".join(f"{dtype} {np.concatenate(values).mean():.4f}" for dtype, values in gpu_values.items())
    cpu_rate = decisions / cpu_seconds
    rollouts_cpu = args.cpu_repeats * copies / cpu_seconds
    log(
        f"{players}p rollouts, CPU VecEnv(threads={args.cpu_threads}) + torch: {copies} copies x {args.cpu_repeats}, "
        f"{rollouts_cpu:,.0f} rollouts/s, {cpu_rate:,.0f} decisions/s "
        f"({decisions / (args.cpu_repeats * copies):.1f} decisions per rollout); "
        f"GPU agrees on {', '.join(f'{v:.2%} ({k})' for k, v in agree.items())} of rollout results; "
        f"mean {cpu_values.mean():.4f}, GPU {means}"
    )
    out = {
        "kind": "rollouts",
        "players": players,
        "cpu": {"copies": copies, "repeats": args.cpu_repeats, "rollouts_s": rollouts_cpu, "decisions_s": cpu_rate},
        "agreement": agree,
        "gpu": [],
    }

    # GPU path at growing batch sizes: several branches' worlds stacked.
    for tables in args.gpu_tables:
        parts = -(-tables // copies)
        words = np.concatenate([np.frombuffer(branch().export_states(), np.int32).reshape(copies, -1) for _ in range(parts)])
        for dtype, policy in policies.items():
            # Warm-up at the same size: allocator, kernels, and a compiled
            # engine's graphs, which are specialised to the table count.
            gpu_play(engine, policy, words[:tables])
            result = gpu_play(engine, policy, words[:tables])
            rate = result["decisions"] / result["seconds"]
            log(
                f"{players}p rollouts, GPU {dtype}: {tables} tables, {tables / result['seconds']:,.0f} rollouts/s, "
                f"{rate:,.0f} decisions/s ({result['steps']} steps, {result['seconds'] * 1000 / result['steps']:.1f} ms/step), "
                f"{rate / cpu_rate:.1f}x the CPU path, peak {result['peak_gb']:.1f} GB"
            )
            out["gpu"].append(
                {"dtype": dtype, "tables": tables, "rollouts_s": tables / result["seconds"], "decisions_s": rate, "speedup": rate / cpu_rate}
            )
    return out


def gpu_play(engine: Engine, policy: GreedyPolicy, words: np.ndarray) -> dict:
    """Play exported copies to the end with the root (seat 0) forced to slot 0."""
    device = str(engine.device)
    state = engine.from_words(torch.from_numpy(words))
    forced = torch.full((state.tables, state.players), -1, dtype=torch.int64, device=engine.device)
    forced[:, 0] = 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        result = play_out(engine, state, policy, forced)
    sync(device)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0.0
    values = result.rank_score[:, 0].cpu().numpy()
    return {"values": values, "decisions": result.decisions, "steps": result.steps, "seconds": seconds, "peak_gb": peak}


def mid_game(args, model, players: int) -> tuple[py7wonders.VecEnv, np.ndarray]:
    """Tables played greedily for --mid-steps, and those where seat 0 drafts."""
    venv = py7wonders.VecEnv(
        num_envs=args.roots,
        players=players,
        seed=args.seed,
        wonder_sides=args.sides,
        canonical_payments=True,
        threads=args.cpu_threads,
    )
    for _ in range(args.mid_steps):
        rows, index = trainer.observe_rows(venv, None, half=False)
        choices = np.full(args.roots * players, -1, np.int32)
        choices[index] = trainer.greedy_act(model, rows)[0].numpy()
        done, _, _ = trainer.step(venv, choices)
        assert not done.any(), "a game ended before the mid-game"
    words = np.frombuffer(venv.export_states(), np.int32).reshape(args.roots, -1)
    counts = np.asarray(root_counts(venv, players))
    roots = np.flatnonzero((words[:, 0] == PHASE_DRAFT) & (counts > 0))
    assert len(roots) > 0, "no table has seat 0 drafting"
    # A power of two divides the branch evenly.
    keep = 1 << int(np.log2(len(roots)))
    return venv, roots[:keep]


def root_counts(venv: py7wonders.VecEnv, players: int) -> np.ndarray:
    """Seat 0's legal action count per table."""
    mask = np.zeros(venv.num_envs * players, np.uint8)
    counts, _, _, _ = venv.observe(mask.tobytes())
    return np.frombuffer(counts, np.int32).reshape(-1, players)[:, 0]


def profile(engine: Engine, policy: GreedyPolicy, dtype: str, tables: int, seed: int) -> dict:
    """Milliseconds per rollout step in each part, synchronised around each,
    over the first PROFILE_STEPS steps from the deal (drafting only)."""
    device = str(engine.device)
    state = engine.setup(list(range(seed, seed + tables)))
    t, n = state.tables, state.players
    parts: dict[str, float] = {}

    def timed(name, f):
        sync(device)
        start = time.perf_counter()
        out = f()
        sync(device)
        parts[name] = parts.get(name, 0.0) + time.perf_counter() - start
        return out

    with torch.no_grad():
        for _ in range(PROFILE_STEPS):
            d = timed("derive", lambda: engine.derive(state))
            legal = timed("legal", lambda: engine.legal(state, d))
            obs = timed("observe", lambda: engine.observe(state, d))
            dynamic = timed("action_dynamic", lambda: engine.action_dynamic(state, d, legal))
            h = timed("net_state", lambda: policy.state(obs.reshape(t * n, -1)))
            choice = timed("net_draft", lambda: policy.act_draft(h, state, legal, dynamic).reshape(t, n))
            timed("step", lambda: engine.step(state, d, legal, choice))
    ms = {name: seconds * 1000 / PROFILE_STEPS for name, seconds in parts.items()}
    log(f"{n}p profile, {dtype}, {tables} tables, ms/step: " + ", ".join(f"{k} {v:.2f}" for k, v in ms.items()))
    return {"kind": "profile", "players": n, "dtype": dtype, "tables": tables, "ms_per_step": ms}


def labelling(args, model, players: int) -> dict:
    """Labelled positions per second: `offline_exit.search_labels` (top 4
    moves x --label-worlds worlds, played to the end) on mid-game positions,
    with VecEnv and with GPU rollouts. The labels must agree. The GPU search
    first runs once untimed: a labelling run takes hours, so torch.compile's
    warm-up is not part of its rate."""
    from . import offline_exit

    venv, _ = mid_game(args, model, players)
    rows, seat_index = trainer.observe_rows(venv, None, half=False)
    open_rows = np.arange(min(args.label_rows, len(seat_index)))
    out = {"kind": "label", "players": players, "rows": len(open_rows), "worlds": args.label_worlds}
    labels = {}
    for device in ("cpu", "gpu"):
        search_args = SimpleNamespace(
            candidates=4,
            worlds=args.label_worlds,
            search_worlds_max=0,
            search_oracle=False,
            rollout="network",
            rollout_depth=0,
            rollout_sample=False,
            rollout_opponent_temperature=0.0,
            value_model=None,
            rollout_device=device,
        )
        if device == "gpu":
            start = time.perf_counter()
            offline_exit.search_labels(search_args, model, venv, rows, seat_index, open_rows, np.random.default_rng(args.seed))
            sync(args.device)
            out["gpu_warm_up_s"] = time.perf_counter() - start
        sync(args.device)
        start = time.perf_counter()
        labels[device] = offline_exit.search_labels(search_args, model, venv, rows, seat_index, open_rows, np.random.default_rng(args.seed))
        sync(args.device)
        out[f"{device}_positions_s"] = len(open_rows) / (time.perf_counter() - start)
    same = labels["cpu"]["mean"] == labels["gpu"]["mean"]
    out["agreement"] = float(same[~np.isnan(labels["cpu"]["mean"])].mean())
    log(
        f"{players}p labelling, {len(open_rows)} positions x 4 candidates x {args.label_worlds} worlds: "
        f"CPU rollouts {out['cpu_positions_s']:.1f} positions/s, GPU rollouts {out['gpu_positions_s']:.1f} positions/s "
        f"({out['gpu_positions_s'] / out['cpu_positions_s']:.1f}x, after a {out['gpu_warm_up_s']:.0f} s warm-up); "
        f"candidate means agree on {out['agreement']:.2%}"
    )
    return out


# -- engine only ---------------------------------------------------------------


def engine_only(args, engine: Engine) -> dict:
    """Full games from the deal with uniformly random legal moves."""
    players = engine.players
    rng = np.random.default_rng(args.seed)
    copies = args.copies
    base = py7wonders.VecEnv(
        num_envs=min(copies, VEC_ENVS_MAX),
        players=players,
        seed=args.seed + 99,
        wonder_sides=args.sides,
        canonical_payments=True,
        threads=args.cpu_threads,
    )
    # Exact copies (oracle + future) never re-deal, so each plays one game.
    # Copies of one deal share it, then part at the first random pick.
    copy = base.branch([i % base.num_envs for i in range(copies)], [0] * copies, [0] * copies, oracle=True, future=True)
    nothing = np.zeros(copies * players, np.uint8).tobytes()
    decisions = 0
    start = time.perf_counter()
    finished = np.zeros(copies, bool)
    for _ in range(STEPS_MAX):
        if finished.all():
            break
        counts = np.frombuffer(copy.observe(nothing)[0], np.int32)
        pick = np.floor(rng.random(len(counts)) * np.maximum(counts, 1)).astype(np.int32)
        done, _, _ = trainer.step(copy, np.where(counts > 0, pick, -1))
        finished |= done
        decisions += int((counts > 0).sum())
    assert finished.all(), "random games did not finish"
    cpu_rate = decisions / (time.perf_counter() - start)
    log(f"{players}p engine only, CPU VecEnv(threads={args.cpu_threads}): {copies} games, {cpu_rate:,.0f} decisions/s")
    out = {"kind": "engine", "players": players, "cpu_decisions_s": cpu_rate, "gpu": []}
    for tables in args.engine_tables:
        random_games(engine, tables, args.seed)  # warm-up at the same size, as above
        seconds, decisions, steps = random_games(engine, tables, args.seed + 1)
        rate = decisions / seconds
        log(
            f"{players}p engine only, GPU: {tables} games, {rate:,.0f} decisions/s "
            f"({seconds * 1000 / steps:.1f} ms/step), {rate / cpu_rate:.1f}x the CPU"
        )
        out["gpu"].append({"tables": tables, "decisions_s": rate, "speedup": rate / cpu_rate})
    return out


def random_games(engine: Engine, tables: int, seed: int) -> tuple[float, int, int]:
    device = str(engine.device)
    state = engine.setup(list(range(seed * 10_000_000, seed * 10_000_000 + tables)))
    generator = torch.Generator(engine.device).manual_seed(seed)
    decisions = torch.zeros((), dtype=torch.int64, device=engine.device)
    sync(device)
    start = time.perf_counter()
    for step in range(STEPS_MAX):
        if not bool((state.phase != PHASE_OVER).any()):
            break
        d = engine.derive(state)
        legal = engine.legal(state, d)
        noise = torch.rand(legal.mask.shape, generator=generator, device=engine.device)
        choice = torch.where(legal.mask.any(2), (noise * legal.mask).argmax(2), -1)
        building = state.phase == PHASE_DISCARD_BUILD
        if bool(building.any()):
            index = building.nonzero().squeeze(1)
            builder, pile_mask = engine.discard_builds(state, d, index)
            noise = torch.rand(pile_mask.shape, generator=generator, device=engine.device)
            choice[index, builder] = (noise * pile_mask).argmax(1)
        decisions += (choice >= 0).sum()
        engine.step(state, d, legal, choice)
    else:
        raise AssertionError("random games did not finish")
    sync(device)
    return time.perf_counter() - start, int(decisions), step


if __name__ == "__main__":
    main()
