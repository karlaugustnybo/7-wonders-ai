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
from .gpu_edifice import EdificeEngine
from .gpu_engine import ENGINE_MODES, PHASE_DISCARD_BUILD, PHASE_DRAFT, PHASE_OVER, Engine
from .gpu_leaders import LeadersEngine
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
    parser.add_argument("--additional-wonders", action="store_true", help="deal BGA's additional wonders (Carthage) too")
    parser.add_argument(
        "--leaders",
        choices=("off", "standard", "expert", "random"),
        default="off",
        help="Leaders tables, with a --model trained on them; the profile and engine-only timings, which deal on the GPU, are skipped",
    )
    parser.add_argument(
        "--edifice",
        action="store_true",
        help="Edifice tables (Carthage and Ur dealt too), with a --model trained on them; the timings that deal on the GPU are skipped",
    )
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
    parser.add_argument("--arena-rows", type=int, default=0, help="time search_arena's search on this many positions, CPU and GPU rollouts (0: skip)")
    parser.add_argument("--arena-worlds", type=int, default=256)
    parser.add_argument("--arena-personas", help="the arena search's --rollout-personas (default: --model greedy)")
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
    content = gpu_diff.make_content(args.device, args.leaders, args.additional_wonders, args.edifice)
    policies = {dtype: GreedyPolicy(model, content, getattr(torch, dtype)) for dtype in args.dtype}
    log(f"device {describe(args.device)}, model {args.model}, dtypes {args.dtype}, cpu threads {args.cpu_threads}")
    diff_games = per_mode(args.engine, args.diff_games)
    diff_model_games = per_mode(args.engine, args.diff_model_games)
    results = []
    for mode in args.engine:
        flags = ["--engine", mode, "--leaders", args.leaders, *(["--additional-wonders"] if args.additional_wonders else []), *(["--edifice"] if args.edifice else [])]
        log(f"engine {mode}")
        # Any difference raises: no throughput is reported for an engine that is wrong.
        if diff_games[mode]:
            gpu_diff.main(["--games", str(diff_games[mode]), "--num-envs", "1024", "--device", args.device, *flags])
        if diff_model_games[mode]:
            gpu_diff.main(["--games", str(diff_model_games[mode]), "--num-envs", "512", "--device", args.device, "--model", args.model, *flags])
        for players in args.players:
            engine = (EdificeEngine if args.edifice else Engine if args.leaders == "off" else LeadersEngine)(content, players, args.sides, mode)
            dealt_on_gpu = args.leaders == "off" and not args.edifice
            for result in (
                rollouts(args, model, policies, engine),
                *(profile(engine, policies[dtype], dtype, max(args.gpu_tables), args.seed) for dtype in policies if dealt_on_gpu),
                *([engine_only(args, engine)] if dealt_on_gpu else []),
                *([labelling(args, model, players)] if args.label_rows and mode == args.engine[0] else []),
                *([arena(args, model, players)] if args.arena_rows and mode == args.engine[0] else []),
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
        leaders=args.leaders,
        additional_wonders=args.additional_wonders,
        edifice=args.edifice,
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


def arena(args, model, players: int) -> dict:
    """Searched positions per second as search_arena's searcher plays them:
    top 4 moves x --arena-worlds worlds, the other seats played by
    --arena-personas, chunked by `search_tables_max`, with VecEnv and with
    GPU rollouts. Both play the same worlds, but sampled seats draw
    different moves, so the check is statistical: per (position,
    candidate), the difference of the two means against its standard
    error, and how often the gated search picks the same move, beside how
    often VecEnv agrees with itself when it samples with another seed."""
    from . import search_arena

    venv, _ = mid_game(args, model, players)
    rows, seat_index = trainer.observe_rows(venv, None, half=False)
    open_rows = np.flatnonzero(rows.counts.numpy() > 1)[: args.arena_rows]
    personas = search_arena.rollout_personas(args.arena_personas, model, args.device, {}) if args.arena_personas else None
    out = {"kind": "arena", "players": players, "rows": len(open_rows), "worlds": args.arena_worlds, "personas": args.arena_personas}
    per_world = {}
    for device in ("gpu", "cpu"):  # GPU first: its warm-up run is untimed.
        search_args = SimpleNamespace(
            candidates=4,
            worlds=args.arena_worlds,
            search_worlds_max=0,
            search_oracle=False,
            rollout="network",
            rollout_depth=0,
            rollout_sample=False,
            rollout_opponent_temperature=0.0,
            value_model=None,
            rollout_device=device,
        )
        chunk = trainer.search_tables_max(search_args) // (4 * args.arena_worlds)
        if device == "gpu":
            start = time.perf_counter()
            arena_worlds(search_args, model, venv, rows, seat_index, open_rows[:chunk], chunk, personas, args.seed, args.seed)
            sync(args.device)
            out["gpu_warm_up_s"] = time.perf_counter() - start
        sync(args.device)
        start = time.perf_counter()
        valid, per_world[device] = arena_worlds(search_args, model, venv, rows, seat_index, open_rows, chunk, personas, args.seed, args.seed)
        sync(args.device)
        out[f"{device}_positions_s"] = len(open_rows) / (time.perf_counter() - start)
    out.update(arena_agreement(per_world["cpu"], per_world["gpu"], valid))
    if personas is not None:
        _, resampled = arena_worlds(search_args, model, venv, rows, seat_index, open_rows, chunk, personas, args.seed, args.seed + 1)
        out["same_move_cpu"] = arena_agreement(per_world["cpu"], resampled, valid)["same_move"]
    log(
        f"{players}p arena search, {len(open_rows)} positions x 4 candidates x {args.arena_worlds} worlds, personas {args.arena_personas}: "
        f"CPU rollouts {out['cpu_positions_s']:.2f} positions/s, GPU rollouts {out['gpu_positions_s']:.2f} positions/s "
        f"({out['gpu_positions_s'] / out['cpu_positions_s']:.1f}x, after a {out['gpu_warm_up_s']:.0f} s warm-up); "
        f"CPU minus GPU mean {out['bias']:+.4f} (s.e. {out['bias_se']:.4f}), |z| > 2 on {out['z_over_2']:.1%} of candidates "
        f"(about 4.6% by chance), same move on {out['same_move']:.1%} of positions"
        f" (CPU against itself, resampled: {out.get('same_move_cpu', 1.0):.1%})"
    )
    return out


def arena_worlds(search_args, model, venv, rows, seat_index, open_rows, chunk, personas, seed, sample_seed) -> tuple[np.ndarray, np.ndarray]:
    """`trainer.search_worlds` over ``open_rows`` in chunks, as
    `search_arena.choose` plays them, with worlds seeded by row from
    ``seed`` so both devices fork the same worlds; sampled moves draw from
    ``sample_seed``."""
    valid = np.zeros((len(open_rows), 4), bool)
    per_world = np.full((len(open_rows), search_args.worlds, 4), np.nan)
    rng = np.random.default_rng(sample_seed)
    for start in range(0, len(open_rows), chunk):
        part = np.arange(start, min(len(open_rows), start + chunk))
        picked = rows.select(torch.from_numpy(open_rows[part]))
        world_base = seed * 1_000_000_007 + start * search_args.worlds
        _, valid[part], per_world[part] = trainer.search_worlds(
            model, venv, picked, seat_index[open_rows[part]], search_args, rng, personas=personas, world_base=world_base
        )
    return valid, per_world


def arena_agreement(cpu: np.ndarray, gpu: np.ndarray, valid: np.ndarray) -> dict:
    """Per (row, candidate) that exists: the difference of the CPU and GPU
    mean rank scores over the same worlds, as a z-score against the two
    means' standard errors; and per row, whether the search with gate z = 1
    picks the same move from both."""
    worlds = cpu.shape[1]
    difference = (cpu.mean(1) - gpu.mean(1))[valid]
    se = np.sqrt((cpu.var(1, ddof=1) + gpu.var(1, ddof=1)) / worlds)[valid]
    z = difference / np.maximum(se, 1e-9)

    def pick(per_world):
        best = trainer.candidate_means(per_world, valid).argmax(1)
        return np.where(trainer.paired_z(per_world, best) > 1.0, best, 0)

    return {
        "bias": float(difference.mean()),
        "bias_se": float(np.sqrt((se**2).mean() / len(se))),
        "z_over_2": float((np.abs(z) > 2).mean()),
        "same_move": float((pick(cpu) == pick(gpu)).mean()),
    }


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
        additional_wonders=args.additional_wonders,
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
