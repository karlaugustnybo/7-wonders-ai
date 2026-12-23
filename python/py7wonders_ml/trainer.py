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

Two experimental modes build on the same tables:

    # td: value-based, TD-Gammon style. Each action's logit is read as the
    #     predicted rank score after taking it (sigmoid), acted on by a
    #     softmax at ``--temperature`` and trained toward TD(lambda) returns.
    # exit: expert iteration. Decisions are searched with determinized
    #     rollouts that the network itself plays, and the network imitates
    #     the search's choices (``--candidates``, ``--worlds``).

Every mode evaluates on the quick arena suite every ``--eval-every`` iterations
(0: only at the end), writes ``latest.pt`` and keeps ``best.pt`` by arena
strength. ``--minutes`` caps the wall clock for fixed-budget screens. Confirm
a new best with the standard suite and ``benchmark compare`` before relying
on it.

Decisions are stored ragged: only real legal actions are kept (a state can
have 300+ once every payment split counts), and minibatches group rows of
similar width so padding stays small.

Budget: 2 threads and the 4 GB footprint watchdog via ``apply_limits()``; the
imitation replay buffer is capped by ``--buffer-mb``.
"""

from __future__ import annotations

from .resources import GpuMonitor, apply_limits, footprint_mb, take_threads_arg

apply_limits()

import argparse  # noqa: E402
import copy  # noqa: E402
import functools  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Generator, Iterator  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import py7wonders  # noqa: E402

from . import action_net, value_net  # noqa: E402
from .action_net import ActionScoringNet  # noqa: E402

# Training deals must stay clear of the arena's held-out seeds.
ARENA_DEAL_BASE = 900_000_000
SEED_STRIDE = 10_000_000  # seeds per VecEnv; each finished table uses one
INFERENCE_SLOTS = 65_536  # padded action slots per no-grad forward pass while acting
BRANCH_TABLES_MAX = 8192  # VecEnv.branch's limit on worlds per call
# GPU rollouts play several branches as one batch: 32768 float32 rollouts
# peak at 4.7 GB (4p) to 8.1 GB (7p) on molab (gpu-bench-11), and run ~1.5x
# more decisions/s than 8192.
GPU_SEARCH_TABLES_MAX = 32_768
FORK_AT_MAX = 18  # --fork-groups forks at a random step below the shortest game
LEADER_DECKS = ("off", "standard", "expert", "random")  # VecEnv(leaders=...)
LEADER_STEPS = 7  # a Leaders game adds four draft rounds and three recruitments
ROLLOUT_STEPS_MAX = 64  # a base game takes 18-20 steps, Leaders up to ~35; the bound only guards a stall
POINTS_SCALE = 50.0  # aux targets are final points / 50
STYLE_TERM_SHARE = 0.3  # --styles: chance that a styled seat weighs each term
STYLE_WEIGHT_MAX = 1.5  # --styles: a weighed term's weight is uniform below this
WANDB_PROJECT = "7-wonders"
# molab can reclaim a server mid-run; without evals a run would otherwise
# leave no checkpoint, so latest.pt is also written this often.
LATEST_SAVE_INTERVAL_S = 300.0


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    # Before anything builds a VecEnv: observe_threads() reads torch's count.
    argv = take_threads_arg(argv)
    if argv[:1] in (["search-arena"], ["tie-probe"]):
        # The molab queue only starts trainer modes; these run a measurement
        # instead, its results in train.log and npz files in --out.
        from . import search_arena, tie_probe

        measure, stem = (search_arena.main, "arena") if argv[0] == "search-arena" else (tie_probe.main, "probe")
        rest = argv[1:]
        out = Path(rest[rest.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        rest[rest.index("--out") + 1] = str(out / stem)
        measure(rest)
        return
    if argv[:1] in (["real-regret"], ["synthetic-val"]):
        # A measurement: the search judged on exported BGA games, or on
        # synthetic games with known hands, its decisions game by game in
        # regret/ inside the run folder.
        from . import real_regret, synthetic_val

        rest = argv[1:]
        out = Path(rest[rest.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        rest[rest.index("--out") + 1] = str(out / "regret")
        if argv[0] == "real-regret":
            real_regret.main(["judge", *rest])
        else:
            synthetic_val.main(rest)
        return
    if argv[:1] == ["gpu-bench"]:
        # A measurement: the GPU engine against Rust (gpu_diff), then its
        # throughput (gpu_bench), results in train.log and gpu_bench.json.
        from . import gpu_bench

        gpu_bench.main(argv[1:])
        return
    if argv[:1] == ["persona-archive"]:
        from . import persona_archive

        persona_archive.main(["search", *argv[1:]])
        return
    if argv[:1] == ["chain"]:
        run_chain(argv[1:])
        return
    if argv[:1] == ["pipe-bench"]:
        # A measurement: base and new code alternate in one run (pipe_bench).
        from . import pipe_bench

        pipe_bench.main(argv[1:])
        return
    if argv[:1] in (["label"], ["fit"]):
        from . import offline_exit

        offline_exit.main(argv)
        return
    if argv[:1] == ["value"]:
        value_net.main(argv)
        return
    if argv[:1] in (["soup"], ["canonical-copy"]):
        # Checkpoint surgery a recipe needs between training stages, as queue
        # entries so the stages can chain on molab (docs/models, B-ref).
        rest = argv[1:]
        out = Path(rest.pop(rest.index("--out") + 1))
        rest.remove("--out")
        if argv[0] == "soup":
            from . import soup

            soup.main([str(out / "best.pt"), *rest])
        else:
            canonical_copy(rest, out / "best.pt")
        return
    if argv[:1] == ["people-fit"]:
        from . import people

        people.main(["fit", *argv[1:]])
        return
    if argv[:1] == ["people-baselines"]:
        # A measurement like search-arena: its results are train.log, so the
        # queue's --out only has to exist.
        from . import people_baselines

        rest = argv[1:]
        Path(rest.pop(rest.index("--out") + 1)).mkdir(parents=True, exist_ok=True)
        rest.remove("--out")
        people_baselines.main(rest)
        return
    args = parse_args(argv)
    # TF32 matmuls: several times faster on the GPU's tensor cores, and
    # plenty precise for a policy trained with clipped, noisy gradients.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    venvs = make_venvs(args)
    model = initial_model(args, venvs[0]).to(args.device)
    assert action_net.plays_canonical(model) == args.canonical_payments, "the tables and the model disagree on payments"
    # Fused Adam: one kernel per step instead of several per parameter.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=torch.device(args.device).type == "cuda")
    out = Path(args.out)
    best = -math.inf
    t0 = time.time()
    latest_saved_at = t0
    imitation = ImitationState(venvs)
    regulariser = None
    if args.teacher_ckpt:
        imitation.teacher = action_net.load(args.teacher_ckpt).to(args.device)
        assert action_net.plays_canonical(imitation.teacher) == args.canonical_payments, "teacher plays other payments"
    # Frozen checkpoints in the non-learner seats of some tables: once the
    # learner beats the teacher, the teacher alone stops teaching it much.
    opponents = initial_opponents(args, venvs[0])
    print(f"{args.mode}: players={args.players} envs={args.num_envs} params={param_count(model):,} device={args.device}")
    tracker = start_tracking(args, param_count(model))
    budget_s = args.minutes * 60 if args.minutes else math.inf
    stale_evals = 0  # evals in a row without a new best, for --patience
    gpu = GpuMonitor() if str(args.device).startswith("cuda") else None
    for iteration in range(1, args.iterations + 1):
        clock = Stopwatch()
        # Share of the run done, by iterations or by the clock, whichever is further.
        progress = max((iteration - 1) / args.iterations, (time.time() - t0) / budget_s)
        if args.mode == "imitate":
            stats = imitate_iteration(args, progress, model, optimizer, venvs, imitation, rng, clock)
        elif args.mode == "exit":
            stats = exit_iteration(args, model, optimizer, venvs, imitation, rng, clock)
        else:
            if args.rnad and (iteration - 1) % args.rnad_every == 0:
                # R-NaD's outer loop: the fixed point of one stage regularises the next.
                regulariser = copy.deepcopy(model).eval()
            stats = selfplay_iteration(args, model, optimizer, venvs, rng, clock, opponents, regulariser)
            if args.league_every and iteration % args.league_every == 0:
                opponents.snapshot(model, f"self@{iteration}")
                print(f"       league: {opponents.summary()}", flush=True)
        current, peak = footprint_mb()
        line = "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items())
        gpu_text = f"  {gpu.take()}" if gpu is not None else ""
        print(f"[{iteration:>4}] {time.time() - t0:6.0f}s  {line}  mem={current:.0f}/{peak:.0f}MB{gpu_text}", flush=True)
        print(f"       seconds {clock}", flush=True)
        metrics = {**stats, **{f"seconds/{phase}": s for phase, s in clock.seconds.items()}, "memory_mb": current}
        last = iteration == args.iterations or time.time() - t0 >= budget_s
        if last or (args.eval_every and iteration % args.eval_every == 0):
            eval_start = time.perf_counter()
            strength = run_strength(args, model)
            meta = {"mode": args.mode, "iteration": iteration, "quick_strength": strength, "args": vars(args)}
            action_net.save(model, out / "latest.pt", **meta)
            note = ""
            if strength > best:
                best = strength
                stale_evals = 0
                action_net.save(model, out / "best.pt", **meta)
                note = "  (new best)"
            else:
                stale_evals += 1
            print(f"       quick arena strength {strength:.1f}{note} ({time.perf_counter() - eval_start:.1f} s)", flush=True)
            metrics |= {"quick_strength": strength, "quick_strength_best": best, "seconds/eval": time.perf_counter() - eval_start}
            latest_saved_at = time.time()
        elif time.time() - latest_saved_at >= LATEST_SAVE_INTERVAL_S:
            action_net.save(model, out / "latest.pt", mode=args.mode, iteration=iteration, args=vars(args))
            latest_saved_at = time.time()
        if tracker is not None:
            tracker.log(metrics, step=iteration)
        if last:
            break
        if args.patience and stale_evals >= args.patience:
            print(f"plateau: {stale_evals} quick-arena evals without a new best", flush=True)
            break
    print(f"done; best quick strength {best:.1f}; checkpoints in {out}")
    if tracker is not None:
        tracker.summary["best_quick_strength"] = best
        tracker.finish()


CHAIN_STAGE_SEPARATOR = "--then"


def canonical_copy(argv: list[str], out: Path) -> None:
    """``canonical-copy SOURCE``: SOURCE's weights, flagged to play canonical
    payments. A league opponent must play the run's payments, and the flag
    only changes which action list a frozen network is offered, so a network
    trained on every payment plays the shorter list as it is."""
    assert len(argv) == 1, "canonical-copy takes one checkpoint"
    model = action_net.load(argv[0])
    assert not action_net.plays_canonical(model), f"{argv[0]} already plays canonical payments"
    model.config["canonical_payments"] = True
    action_net.save(model, out, canonical_copy_of=argv[0])
    print(f"canonical-copy: {argv[0]} -> {out}", flush=True)


def run_chain(argv: list[str]) -> None:
    """``chain --out OUT --minutes M FIRST... --then SECOND...``: train the
    FIRST mode, then the SECOND from FIRST's best checkpoint, in one run.

    The molab queue starts one command per entry, so a run that distils until
    a plateau (``--patience``) and then switches to PPO is one chain. Both
    stages write to OUT; FIRST's best is kept as ``first-best.pt`` because
    SECOND writes its own ``best.pt``. SECOND gets ``--init`` and whatever
    is left of the chain's ``--minutes``.
    """
    assert argv[:1] == ["--out"], "chain: the worker passes --out first"
    out = Path(argv[1])
    assert argv[2:3] == ["--minutes"], "chain: --minutes M must follow --out"
    budget_s = float(argv[3]) * 60
    assert budget_s > 0, "chain: --minutes must be positive"
    rest = argv[4:]
    assert rest.count(CHAIN_STAGE_SEPARATOR) == 1, f"chain: expected one {CHAIN_STAGE_SEPARATOR}"
    split = rest.index(CHAIN_STAGE_SEPARATOR)
    first, second = rest[:split], rest[split + 1 :]
    assert first and second, "chain: both stages need a mode"
    assert "--init" not in second, "chain: the second stage starts from the first's best"
    assert "--minutes" not in second, "chain: the second stage gets the time that is left"
    t0 = time.time()
    main([first[0], "--out", str(out), *first[1:]])
    first_best = out / "first-best.pt"
    os.replace(out / "best.pt", first_best)
    left_minutes = (budget_s - (time.time() - t0)) / 60
    assert left_minutes > 1, f"chain: the first stage used the whole budget ({left_minutes:.1f} min left)"
    print(f"chain: {second[0]} from {first_best} for {left_minutes:.0f} minutes", flush=True)
    main([second[0], "--out", str(out), "--init", str(first_best), "--minutes", f"{left_minutes:.1f}", *second[1:]])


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
    ap.add_argument("mode", choices=["imitate", "selfplay", "td", "exit"])
    ap.add_argument("--out", required=True, help="checkpoint directory")
    ap.add_argument("--init", help="start from this action-scoring checkpoint")
    ap.add_argument("--players", default="3,7", help="comma-separated player counts")
    ap.add_argument("--num-envs", type=int, default=64, help="tables per player count")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=10, help="0: evaluate only at the end")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this much wall clock (0: no limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--wonder-sides",
        choices=("day", "night", "random"),
        default="day",
        help="wonder sides of the training tables (random: a coin flip per board)",
    )
    ap.add_argument("--leaders", choices=LEADER_DECKS, default="off", help="play the Leaders expansion; random shuffles the Expert leaders into half the deals")
    ap.add_argument("--additional-wonders", action="store_true", help="deal Carthage among the boards, as BGA's additional wonders do")
    ap.add_argument("--edifice", action="store_true", help="play the Edifice expansion, which deals Carthage and Ur among the boards")
    ap.add_argument("--eval-opponent", default=str(Path(__file__).resolve().parents[2] / "bench" / "champion.pt"), help="with --leaders, --additional-wonders or --edifice: the network the strength check plays against (hf:PATH fetches it)")
    ap.add_argument(
        "--patience",
        type=int,
        default=0,
        help="stop after this many quick-arena evals in a row without a new best (0: off)",
    )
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
    ap.add_argument(
        "--teacher-ckpt",
        help="imitate: distil this network instead of --teacher, matching its full move distribution",
    )
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--card-dim", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2, help="linear layers in each encoder (entity: attention layers)")
    ap.add_argument("--arch", choices=["mlp", "entity"], default="mlp", help="network for a fresh model")
    ap.add_argument("--attention-heads", type=int, default=4, help="entity: heads per attention layer")
    ap.add_argument(
        "--canonical-payments",
        action="store_true",
        help="offer one payment per play (cheapest; ties pay the richer neighbour)",
    )
    ap.add_argument("--aux-coef", type=float, default=0.0, help="weight of the final-points aux head (0: none)")
    ap.add_argument(
        "--memory",
        action="store_true",
        help="the network also reads the hands this seat held this age (zero-initialised on --init)",
    )
    ap.add_argument(
        "--oracle",
        action="store_true",
        help="selfplay/imitate: the value head also sees every hidden hand while training (oracle critic)",
    )
    ap.add_argument(
        "--restart-share",
        type=float,
        default=0.0,
        help="Go-Exploit: share of finished tables that resume from an archived mid-game position",
    )
    ap.add_argument(
        "--belief-coef",
        type=float,
        default=0.0,
        help="weight of a belief head that predicts the cards in every hidden hand (mlp only; 0: none)",
    )
    ap.add_argument(
        "--pass-gain",
        action="store_true",
        help="actions also describe what their card would give the next holder (zero-initialised on --init)",
    )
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
        "--sync-tables",
        action="store_true",
        help="selfplay/td: re-deal every started table when an iteration begins, so each trains on whole games;"
        " without it tables drift apart and about half of the moves played land in no update",
    )
    ap.add_argument(
        "--parallel-tables",
        action="store_true",
        help="selfplay: play each player count in its own thread, so the engine overlaps the forward passes",
    )
    ap.add_argument(
        "--self-play-share",
        type=float,
        default=0.25,
        help="selfplay: share of tables where every seat is the learner",
    )
    ap.add_argument(
        "--opponent",
        action="append",
        default=[],
        help="selfplay/td: frozen checkpoint, persona:FILE.json or field:SPEC (search_arena's network forms) for opponent seats; repeat for a league, each table seats one",
    )
    # A league (AlphaStar): past selves join the opponents, and PFSP sends
    # the tables to the ones the learner still loses to.
    ap.add_argument("--league-every", type=int, default=0, help="selfplay/td: every N iterations a frozen copy of the learner joins the opponents (0: never)")
    ap.add_argument("--league-size", type=int, default=8, help="past selves kept; the oldest leaves first")
    ap.add_argument(
        "--pfsp",
        type=float,
        default=0.0,
        help="weigh each opponent by (1 - x)^PFSP, x the learner's recent rank score against it (0: uniform)",
    )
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
    # A value net that ranks a position's moves as well as the policy (z12b)
    # makes a low --gae-lambda credit each move by the change in value it
    # caused, instead of by the whole game's noisy result.
    ap.add_argument(
        "--critic",
        help="selfplay: a value net (trainer value), frozen, gives PPO's baseline and bootstraps GAE in place of the network's value head",
    )
    ap.add_argument("--kl-max", type=float, default=0.03)
    ap.add_argument(
        "--fork-groups",
        type=int,
        default=0,
        help="selfplay: live tables per venv and iteration forked --fork-size ways for a sibling baseline (0: off)",
    )
    ap.add_argument("--fork-size", type=int, default=8, help="selfplay --fork-groups: copies of each forked table")
    ap.add_argument(
        "--fork-greedy",
        action="store_true",
        help="selfplay --fork-groups: copies sample only their first move and play on greedily; only that move trains",
    )
    ap.add_argument(
        "--margin-reward",
        type=float,
        default=0.0,
        help="selfplay: final reward is the rank score plus this times the final point margin / 50 (0: rank only)",
    )
    # People play for their own reasons: one network that reads a style and
    # is paid for it plays a whole field of personas, from the same weights.
    ap.add_argument(
        "--styles",
        type=float,
        default=0.0,
        help="selfplay: share of seats given a random style, paid its weighted category points / 50 on top of the rank score (0: off)",
    )
    ap.add_argument(
        "--styles-from",
        help="with --styles: draw each styled seat's weights from this bank (.npy [N, STYLE_TERMS], bga_live styles) instead of at random",
    )
    ap.add_argument(
        "--shaping",
        type=float,
        default=0.0,
        help="selfplay: potential-based reward, this times the running point margin / 50 (0: off)",
    )
    ap.add_argument(
        "--rnad",
        type=float,
        default=0.0,
        help="selfplay: R-NaD reward penalty, this times log(pi / pi_reg) of each move (0: off)",
    )
    ap.add_argument(
        "--rnad-every",
        type=int,
        default=20,
        help="selfplay --rnad: iterations between moving the regularisation policy to the learner",
    )
    ap.add_argument("--amp", action="store_true", help="selfplay: bf16 autocast for the PPO update's forward pass")
    # TD.
    ap.add_argument("--temperature", type=float, default=0.03, help="td: softmax temperature over action values")
    # Expert iteration.
    ap.add_argument("--search-rows", type=int, default=64, help="exit: decisions searched per table step")
    ap.add_argument("--candidates", type=int, default=4, help="exit: top policy moves each search compares")
    ap.add_argument("--worlds", type=int, default=8, help="exit: sampled hidden hands per search")
    ap.add_argument(
        "--gumbel",
        action="store_true",
        help="exit: Gumbel top-k candidates, and learn the improved policy instead of the best move",
    )
    ap.add_argument("--gumbel-scale", type=float, default=50.0, help="exit --gumbel: sigma(q) = scale * q")
    ap.add_argument(
        "--halving",
        action="store_true",
        help="exit --gumbel: sequential halving, spending --worlds per candidate over log2(k) rounds on the survivors",
    )
    add_rollout_args(ap)
    args = ap.parse_args(argv)
    # MCTS forks one world per searched row and simulation; the rollout
    # searches fork every candidate's worlds at once.
    forks = args.search_rows if args.mcts else args.search_rows * args.candidates * args.worlds
    assert forks <= BRANCH_TABLES_MAX, f"one search step forks {forks} worlds, over {BRANCH_TABLES_MAX}"
    args.players = [int(p) for p in args.players.split(",")]
    # Search reads the value head at the root, where an oracle would see hidden cards.
    assert not (args.oracle and args.mode == "exit"), "--oracle trains a critic for selfplay/imitate, not search"
    if args.fork_groups:
        assert args.mode == "selfplay", "--fork-groups replaces PPO's baseline; it has no meaning for td or exit"
        assert args.fork_size >= 2, "a leave-one-out baseline needs at least two copies"
        assert not args.rnad, "--fork-groups scores whole games and ignores --rnad's per-step reward"
        assert args.fork_groups * args.fork_size <= BRANCH_TABLES_MAX, "--fork-groups x --fork-size is over the branch limit"
    if args.critic:
        assert args.mode == "selfplay", "--critic gives PPO's baseline"
        assert not args.fork_groups, "--fork-groups brings its own baseline; drop --critic"
    assert args.fork_groups or not args.fork_greedy, "--fork-greedy needs --fork-groups"
    if args.styles:
        assert args.mode == "selfplay", "--styles pays selfplay seats"
        assert 0 < args.styles <= 1, "--styles is a share of seats"
        assert not args.fork_groups, "forked copies never re-deal, so they report no category points"
        assert not args.critic, "--critic predicts the rank score alone"
    assert args.styles or not args.styles_from, "--styles-from needs --styles"
    if args.league_every or args.pfsp:
        assert args.mode in ("selfplay", "td"), "a league fills selfplay's opponent seats"
        assert args.opponent_share > 0, "a league plays on --opponent-share of the tables"
    assert args.league_size >= 1, "a league keeps at least one past self"
    if args.parallel_tables:
        assert args.mode == "selfplay", "--parallel-tables plays selfplay's tables"
        assert not args.critic and not args.styles and not args.rnad, "--parallel-tables runs the device path alone"
    if args.sync_tables:
        assert args.mode in ("selfplay", "td"), "--sync-tables re-deals selfplay's tables"
        assert args.restart_share == 0, "--sync-tables would re-deal --restart-share's resumed positions"
    assert args.pfsp >= 0, "PFSP's power is not negative"
    if args.mode != "imitate" and not args.init:
        print(f"warning: {args.mode} without --init starts from a random policy")
    return args


def make_venvs(args) -> list[py7wonders.VecEnv]:
    venvs = []
    for k, players in enumerate(args.players):
        base = (args.seed * len(args.players) + k) * SEED_STRIDE
        assert base + SEED_STRIDE <= ARENA_DEAL_BASE, "training seeds would reach the arena deals"
        venvs.append(
            py7wonders.VecEnv(
                num_envs=args.num_envs,
                players=players,
                seed=base,
                wonder_sides=args.wonder_sides,
                canonical_payments=args.canonical_payments,
                restart_share=args.restart_share,
                pass_gain=args.pass_gain,
                threads=observe_threads(),
                leaders=args.leaders,
                additional_wonders=args.additional_wonders,
                edifice=args.edifice,
            )
        )
    return venvs


def observe_threads() -> int:
    """Threads for ``VecEnv.observe``: torch's own count, which
    ``apply_limits`` caps, since the two never run at once."""
    return max(1, min(torch.get_num_threads(), 64))


def initial_model(args, venv: py7wonders.VecEnv):
    if args.init:
        model = action_net.load(args.init)
        action_net.fit_to_tables(model, venv)
        action_net.grow_card_vocab(model, venv.card_vocab_size)
        # A model trained on every payment can learn the shorter list; the
        # reverse would offer it plays it never saw, so it must be explicit.
        assert args.canonical_payments or not action_net.plays_canonical(model), "pass --canonical-payments"
        model.config["canonical_payments"] = args.canonical_payments
        if args.aux_coef:
            action_net.add_aux_head(model)
    else:
        sizes = (venv.observation_size, venv.action_size, venv.card_vocab_size, args.hidden, args.card_dim, args.depth)
        aux = action_net.AUX_OUTPUTS if args.aux_coef else 0
        if args.arch == "entity":
            model = action_net.EntityNet(*sizes, args.canonical_payments, aux, args.attention_heads)
        else:
            model = ActionScoringNet(*sizes, args.canonical_payments, aux)
    action_net.add_hand_inputs(model, args.memory, args.oracle)
    if args.pass_gain:
        action_net.add_pass_gain(model)
    if args.belief_coef:
        action_net.add_belief_head(model)
    if args.styles:
        action_net.add_style_input(model)
    assert model.config["obs_size"] == venv.observation_size
    assert model.config["action_size"] == venv.action_size
    assert model.config["card_vocab"] == venv.card_vocab_size
    return model


def initial_opponents(args, venv: py7wonders.VecEnv) -> League:
    from . import personas  # it imports this module

    from .search_arena import network_personas  # it imports this module

    members, names, models = [], [], {}
    for path in args.opponent:
        if path.startswith(PERSONA):
            drawn = [personas.load(path.removeprefix(PERSONA), args.device)]
        elif path.startswith(FIELD):
            # One member per latent draw (&DRAWS); each table seats one.
            drawn = network_personas(path.removeprefix(FIELD), args.device, models)
        else:
            drawn = [personas.Persona(action_net.load(path).to(args.device))]
        for number, member in enumerate(drawn):
            action_net.fit_to_tables(member.model, venv)
            assert member.model.config["card_vocab"] == venv.card_vocab_size
            assert action_net.plays_canonical(member.model) == args.canonical_payments, f"{path} plays other payments"
            members.append(member)
            names.append(path if len(drawn) == 1 else f"{path}#{number}")
    return League(members, names, args.pfsp, args.league_size)


PERSONA = "persona:"
# ``field:SPEC``: one network as search_arena's --opponent reads it, e.g. a
# people model with a piKL anchor. The queue fetches only arguments that
# start with ``hf:``, so a spec's own ``hf:`` paths are fetched when loaded.
FIELD = "field:"
# PFSP's estimate of the learner's rank score against a member: recent
# games (each iteration's weigh LEAGUE_DECAY as much as the next's) on top
# of LEAGUE_PRIOR_GAMES pseudo-games at an even 0.5.
LEAGUE_DECAY = 0.9
LEAGUE_PRIOR_GAMES = 20.0


class League:
    """The opponents that fill non-learner seats: ``--opponent`` members
    (``personas.Persona``s; a plain one is a greedy network) and, with
    ``--league-every``, past copies of the learner.

    Each table seats one member, drawn with AlphaStar's prioritised
    fictitious self-play weight (1 - x)^power, x the learner's recent rank
    score against it (``rank``): the tables go to the members it still
    loses to, and a member it always beats drops out. Power 0 is uniform.
    """

    def __init__(self, members: list, names: list[str], power: float, size_max: int):
        assert len(members) == len(names), "one name per member"
        self.members = list(members)
        self.names = list(names)
        self.fixed = len(members)  # --opponent members never leave
        self.power = power
        self.size_max = size_max
        self.rank_sum = np.zeros(len(members))
        self.games = np.zeros(len(members))

    def __len__(self) -> int:
        return len(self.members)

    def rank(self) -> np.ndarray:
        """The learner's recent mean rank score against each member."""
        return (self.rank_sum + 0.5 * LEAGUE_PRIOR_GAMES) / (self.games + LEAGUE_PRIOR_GAMES)

    def weights(self) -> np.ndarray:
        """Each member's share of the league's tables."""
        weight = (1.0 - self.rank()) ** self.power
        return weight / weight.sum()

    def record(self, member: np.ndarray, rank: np.ndarray) -> None:
        """One iteration's games: the member each faced and the learner's rank score."""
        assert len(member) == len(rank), "one member per game"
        assert ((member >= 0) & (member < len(self))).all(), "a game against no member"
        self.rank_sum *= LEAGUE_DECAY
        self.games *= LEAGUE_DECAY
        np.add.at(self.rank_sum, member, rank)
        np.add.at(self.games, member, 1.0)

    def snapshot(self, model, name: str) -> None:
        """A frozen copy of ``model`` joins; past ``size_max`` copies the oldest leaves."""
        from . import personas

        self.members.append(personas.Persona(copy.deepcopy(model).eval()))
        self.names.append(name)
        self.rank_sum = np.append(self.rank_sum, 0.0)
        self.games = np.append(self.games, 0.0)
        if len(self) - self.fixed > self.size_max:
            for field in ("members", "names"):
                getattr(self, field).pop(self.fixed)
            self.rank_sum = np.delete(self.rank_sum, self.fixed)
            self.games = np.delete(self.games, self.fixed)

    def summary(self) -> str:
        rank, weight = self.rank(), self.weights()
        return "  ".join(f"{name} x={rank[i]:.2f} w={weight[i]:.2f}" for i, name in enumerate(self.names))


def opponent_table(seeds: np.ndarray, share: float, weights: np.ndarray) -> np.ndarray:
    """Which league member fills each deal's non-learner seats, or -1 for
    the teacher, fixed per deal by its seed (uint64): a ``share`` of deals
    get a member, drawn by ``weights``. Uses other seed bits than
    ``learner_seats``, so the two choices are independent.

    The weights change between iterations, so a table still playing then
    may change member; only rows from finished games train, and those after
    the change all face the new member."""
    if len(weights) == 0:
        return np.full(len(seeds), -1)
    u = (seeds * np.uint64(2246822519) % np.uint64(2**32)) / 2**32
    edges = np.cumsum(weights) / np.sum(weights)
    member = np.minimum(len(weights) - 1, np.searchsorted(edges, u / share, side="right"))
    return np.where(u < share, member, -1)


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
    value: torch.Tensor  # [N] PPO's baseline: the value estimate when acting, or the sibling mean for forked rows (else 0)
    aux_target: torch.Tensor  # [N, AUX_OUTPUTS] final points / 50 (self, left, right), NaN until the table finishes
    policy_target: torch.Tensor  # [M] float32: the search's improved policy per action (exit --gumbel; else 0)
    potential: torch.Tensor  # [N] float32 shaping potential when acting (selfplay --shaping; else 0)
    reward: torch.Tensor  # [N] float32 reward for this step alone (selfplay --rnad's penalty; else 0)
    hands: torch.Tensor  # [N, S, HAND_CARDS] int16 card ids of other hands (VecEnv.hands; S = 0 without hand inputs)

    def __len__(self) -> int:
        return len(self.counts)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values())

    def batch(self, index: torch.Tensor, device: torch.device, width: int | None = None) -> tuple[torch.Tensor, ...]:
        """Padded model inputs for rows ``index`` on ``device``: obs, features
        [B, W, F], ids [B, W], hands [B, S, HAND_CARDS]. The padding is built
        where the rows live (see ``to``). ``width``, the widest row's count
        when the caller knows it, saves reading it back from the device."""
        counts = self.counts[index]
        slots = torch.arange(int(counts.max()) if width is None else width, device=counts.device)
        valid = slots[None, :] < counts[:, None]
        positions = (self.offsets[index][:, None] + slots[None, :]).clamp(max=len(self.action_ids) - 1)
        features = self.action_features[positions].float() * valid[..., None]
        ids = self.action_ids[positions] * valid
        hands = self.hands[index].long()
        return self.obs[index].to(device), features.to(device), ids.to(device), hands.to(device)

    def policy_targets(self, index: torch.Tensor, device: torch.device) -> torch.Tensor:
        """``policy_target`` for rows ``index``, padded with zeros like ``batch``: [B, W]."""
        counts = self.counts[index]
        slots = torch.arange(int(counts.max()), device=counts.device)
        valid = slots[None, :] < counts[:, None]
        positions = (self.offsets[index][:, None] + slots[None, :]).clamp(max=len(self.action_ids) - 1)
        return (self.policy_target[positions] * valid).to(device)

    def to(self, device: torch.device) -> Rows:
        """A copy on ``device``, so an update that visits every row several
        times gathers its minibatches there instead of on the CPU."""
        return Rows(**{name: t.to(device) for name, t in vars(self).items()})

    def select(self, index: torch.Tensor, positions: torch.Tensor | None = None) -> Rows:
        """Rows ``index``, their actions back to back. ``positions``, those
        actions' indices (``ragged_positions``), saves computing them where
        the rows live, which on a device means reading the total back."""
        counts = self.counts[index]
        offsets = torch.cumsum(counts, 0) - counts
        if positions is None:
            total = int(counts.sum())
            within = torch.arange(total, device=counts.device) - torch.repeat_interleave(offsets, counts, output_size=total)
            positions = torch.repeat_interleave(self.offsets[index], counts, output_size=total) + within
        return Rows(
            obs=self.obs[index],
            action_features=self.action_features[positions],
            action_ids=self.action_ids[positions],
            policy_target=self.policy_target[positions],
            offsets=offsets,
            counts=counts,
            target=self.target[index],
            value_target=self.value_target[index],
            logp=self.logp[index],
            value=self.value[index],
            aux_target=self.aux_target[index],
            potential=self.potential[index],
            reward=self.reward[index],
            hands=self.hands[index],
        )


def observe_rows(
    venv: py7wonders.VecEnv, encode: np.ndarray | None, half: bool, hand_slots: int = 0
) -> tuple[Rows, np.ndarray]:
    """Observe ``venv`` and return the rows of acting seats that ``encode``
    selects ([E * P] bool; ``None`` takes every seat), with their indices into
    all table seats. Rust encodes only those seats. ``hand_slots`` (see
    ``action_net.hand_slots``) also fetches the other hands."""
    mask = None if encode is None else encode.astype(np.uint8).tobytes()
    counts, obs, features, ids = venv.observe(mask)
    counts = np.frombuffer(counts, np.int32)
    acting = counts > 0
    index = np.nonzero(acting if encode is None else acting & encode)[0]
    counts_kept = torch.from_numpy(counts[index].astype(np.int64))
    # obs and features arrive as writable bytearrays, so the tensors share them.
    action_features = torch.from_numpy(np.frombuffer(features, np.float32).reshape(-1, venv.action_size))
    assert len(action_features) == int(counts_kept.sum()), "observe returned a different action count"
    action_ids = torch.from_numpy(np.frombuffer(ids, np.int32).astype(np.int64))
    assert (action_ids > 0).all(), "id 0 is padding: a network could never choose that move"
    n = len(index)
    if hand_slots:
        assert hand_slots in (action_net.HAND_SEATS, 2 * action_net.HAND_SEATS)
        raw = venv.hands(mask, oracle=hand_slots > action_net.HAND_SEATS)
        hands = torch.from_numpy(np.frombuffer(raw, np.int32).astype(np.int16).reshape(n, hand_slots, action_net.HAND_CARDS))
    else:
        hands = torch.zeros((n, 0, action_net.HAND_CARDS), dtype=torch.int16)
    rows = Rows(
        obs=torch.from_numpy(np.frombuffer(obs, np.float32).reshape(n, venv.observation_size)),
        action_features=action_features.half() if half else action_features,
        action_ids=action_ids,
        offsets=torch.cumsum(counts_kept, 0) - counts_kept,
        counts=counts_kept,
        target=torch.zeros(n, dtype=torch.int64),
        value_target=torch.full((n,), float("nan")),
        logp=torch.zeros(n),
        value=torch.zeros(n),
        aux_target=torch.full((n, action_net.AUX_OUTPUTS), float("nan")),
        policy_target=torch.zeros(len(action_features)),
        potential=torch.zeros(n),
        reward=torch.zeros(n),
        hands=hands,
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
        aux_target=cat("aux_target"),
        policy_target=cat("policy_target"),
        potential=cat("potential"),
        reward=cat("reward"),
        hands=cat("hands"),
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
    groups = width_groups(rows.counts, INFERENCE_SLOTS, None)
    if device_of(model).type != "cpu":
        # Ship the ragged rows once and pad them on the device, instead of
        # padding on the CPU and shipping the padding.
        rows = rows.to(device_of(model))
    with torch.no_grad():
        flat = flat_forward(model, rows)
        for index in groups:
            if flat is None:
                logits, v = model(*rows.batch(index, device_of(model)))
            else:
                logits, v = pad_logits(rows, flat[0], index), flat[1][index.to(flat[1].device)]
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample() if sample else logits.argmax(-1)
            choice[index] = a.cpu()
            logp[index] = dist.log_prob(a).cpu()
            value[index] = v.cpu()
    return choice, logp, value


def greedy_act(model: ActionScoringNet, rows: Rows) -> tuple[torch.Tensor, torch.Tensor]:
    """``policy_act(sample=False)`` without log-probabilities, for rollouts:
    (choice, value) per row on the CPU. Each row's argmax is taken on the
    flat logits where they were computed, first index on ties like argmax,
    so only the rows' own fields go to the device and one choice per row
    comes back."""
    with torch.no_grad():
        flat = flat_forward(model, rows)
    if flat is None:
        choice, _, value = policy_act(model, rows, sample=False)
        return choice, value
    logits, value = flat
    device = logits.device
    n = len(rows)
    if n == 0:
        return torch.zeros(0, dtype=torch.int64), torch.zeros(0)
    # output_size spares reading the total back; one copy returns both results.
    row = torch.repeat_interleave(torch.arange(n, device=device), rows.counts.to(device), output_size=len(logits))
    first = segment_argmax(logits, row, rows.offsets.to(device), n)
    choice_value = torch.stack([first.double(), value.double()]).cpu()
    choice = choice_value[0].long()
    assert bool(((choice >= 0) & (choice < rows.counts)).all()), "a row's argmax fell outside its actions"
    return choice, choice_value[1].float()


def sampled_act(model, rows: Rows, temperature: float, rng) -> np.ndarray:
    """A move per row drawn from softmax(logits / ``temperature``); the
    argmax (``greedy_act``) at 0."""
    if temperature == 0:
        return greedy_act(model, rows)[0].numpy()
    logits = root_heads(model, rows)[0]
    return sample_moves(logits, rows.counts.numpy(), rows.offsets.numpy(), temperature, rng)


def sample_moves(logits: np.ndarray, counts: np.ndarray, offsets: np.ndarray, temperature: float, rng) -> np.ndarray:
    """Per row (actions ``offsets[i] : offsets[i] + counts[i]`` of the flat
    ``logits``), a move drawn from softmax(logits / ``temperature``) by
    Gumbel-max; the argmax at 0."""
    assert len(counts) > 0, "no rows to choose for"
    assert temperature >= 0, "a temperature is not negative"
    slots = np.arange(int(counts.max()))
    legal = slots[None, :] < counts[:, None]
    scores = logits[np.minimum(offsets[:, None] + slots[None, :], len(logits) - 1)]
    if temperature > 0:
        scores = scores / temperature + rng.gumbel(size=scores.shape)
    return np.where(legal, scores, -np.inf).argmax(1)


def flat_forward(model, rows: Rows) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The policy's logits for every action [M], flattened like the rows'
    actions, and the value per row [N], with ``action_net.flat_heads``: no
    padding, so it costs what the rows hold. None for networks without that
    path (``EntityNet``); callers then pad as before. Rows run in contiguous
    chunks of at most ``INFERENCE_SLOTS`` actions to bound activation memory.
    """
    if type(model) is not ActionScoringNet:
        return None
    device = device_of(model)
    counts = rows.counts.to(device)
    assert torch.equal(rows.offsets, torch.cumsum(rows.counts, 0) - rows.counts), "flat_forward needs back-to-back rows"
    if len(rows) == 0:  # e.g. every searching seat sits this step out
        return torch.zeros(0, device=device), torch.zeros(0, device=device)
    # Every input goes up before the first chunk runs: a copy from the host
    # waits for the device, so copying per chunk would stall it each time.
    obs = rows.obs.to(device)
    features = rows.action_features.to(device)
    ids = rows.action_ids.to(device)
    hands = rows.hands.to(device)
    logits, values = [], []
    for start, stop in contiguous_chunks(rows.counts, INFERENCE_SLOTS):
        first, last = int(rows.offsets[start]), int(rows.offsets[stop - 1] + rows.counts[stop - 1])
        chunk_logits, chunk_value = action_net.flat_heads(
            model,
            obs[start:stop],
            features[first:last].float(),
            ids[first:last],
            counts[start:stop],
            hands[start:stop].long(),
        )
        logits.append(chunk_logits)
        values.append(chunk_value)
    return torch.cat(logits), torch.cat(values)


def contiguous_chunks(counts: torch.Tensor, slots_max: int) -> list[tuple[int, int]]:
    """Split rows into contiguous runs [start, stop) of at most ``slots_max`` actions."""
    sizes = counts.cpu().numpy()
    assert sizes.max(initial=0) <= slots_max, "one row exceeds the slot budget"
    ends = np.cumsum(sizes)
    chunks = []
    start = 0
    while start < len(sizes):
        base = ends[start - 1] if start > 0 else 0
        stop = int(np.searchsorted(ends, base + slots_max, side="right"))
        chunks.append((start, stop))
        start = stop
    return chunks


def pad_logits(rows: Rows, logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Flat logits [M] of rows ``index`` as [B, widest], padded with
    ``MASKED_LOGIT`` like the padded forward."""
    index = index.to(logits.device)
    counts = rows.counts.to(logits.device)[index]
    slots = torch.arange(int(counts.max()), device=logits.device)
    valid = slots[None, :] < counts[:, None]
    positions = (rows.offsets.to(logits.device)[index][:, None] + slots[None, :]).clamp(max=len(logits) - 1)
    return logits[positions].masked_fill(~valid, action_net.MASKED_LOGIT)


def device_of(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def step(venv: py7wonders.VecEnv, choices: np.ndarray, payments: list[tuple[int, int, int]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply choices; returns (done [E] bool, rank_score [E, P], final points [E, P]).
    ``payments`` splits a row's trade otherwise: (row, coins left, coins right)."""
    done, rank_score, scores = venv.step(choices.astype(np.int32).tobytes(), payments)
    shape = (venv.num_envs, venv.players)
    return (
        np.frombuffer(done, np.uint8).astype(bool),
        np.frombuffer(rank_score, np.float32).reshape(shape),
        np.frombuffer(scores, np.float32).reshape(shape),
    )


def aux_targets(scores: np.ndarray) -> np.ndarray:
    """Per seat ([P, 3], or [E, P, 3] for tables [E, P]): final points / 50
    of the seat and its left and right neighbours."""
    return np.stack([scores, np.roll(scores, -1, axis=-1), np.roll(scores, 1, axis=-1)], axis=-1) / POINTS_SCALE


def belief_loss(args, model, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Weighted belief-head loss: binary cross-entropy per (seat, card) of
    whether that seat holds it, against the oracle block of the hands."""
    obs, _, _, hands = batch
    if not args.belief_coef:
        return torch.zeros((), device=obs.device)
    logits = model.belief(obs, hands)
    held = hands[:, action_net.HAND_SEATS :]
    target = torch.zeros_like(logits)
    target.scatter_(2, held, 1.0)
    # Id 0 is an empty slot, not a card.
    target[..., 0] = 0.0
    return args.belief_coef * F.binary_cross_entropy_with_logits(logits, target)


def aux_loss(args, aux: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor:
    """Weighted aux-head loss, zero when the run trains no aux head."""
    if aux is None:
        return torch.zeros((), device=target.device)
    return args.aux_coef * F.mse_loss(aux, target)


@dataclass(frozen=True)
class Targets:
    """Numpy views of one step's ``value``, ``value_target`` and ``aux_target``.

    They share the tensors' memory, and indexing them row by row is many
    times cheaper than indexing the tensors.
    """

    value: np.ndarray
    value_target: np.ndarray
    aux_target: np.ndarray
    potential: np.ndarray
    reward: np.ndarray


class Pending:
    """Rows of tables still playing: per table, (targets, row index, seat).

    Add a step's rows only once their ``value`` is final: the views keep
    the tensors seen here.
    """

    def __init__(self, num_envs: int):
        self.tables: list[list[tuple[Targets, int, int]]] = [[] for _ in range(num_envs)]

    def add(self, rows: Rows, seat_index: np.ndarray, players: int) -> None:
        targets = Targets(
            rows.value.numpy(), rows.value_target.numpy(), rows.aux_target.numpy(), rows.potential.numpy(), rows.reward.numpy()
        )
        for i, s in enumerate(seat_index.tolist()):
            self.tables[s // players].append((targets, i, s % players))

    def take(self, table: int) -> list[tuple[Targets, int, int]]:
        out, self.tables[table] = self.tables[table], []
        return out


# ---- Imitation (DAgger) -----------------------------------------------------


class ImitationState:
    """Carried across iterations: the replay buffer, steps waiting for their
    tables to finish (value targets), and unfinished rows per VecEnv."""

    def __init__(self, venvs: list[py7wonders.VecEnv]):
        self.buffer: Rows | None = None
        # A network to distil (--teacher-ckpt); None labels with the built-in --teacher.
        self.teacher: torch.nn.Module | None = None
        self.waiting: list[Rows] = []
        self.pending = [Pending(v.num_envs) for v in venvs]


def imitate_iteration(args, progress, model, optimizer, venvs, state: ImitationState, rng, clock: Stopwatch) -> dict:
    expert_share = max(0.0, 1.0 - progress / args.expert_until)
    agree = total = 0
    for venv, pending in zip(venvs, state.pending):
        for _ in range(args.steps):
            with clock("table"):
                slots = max(action_net.hand_slots(model), acting_hand_slots(state.teacher) if state.teacher else 0)
                rows, seat_index = observe_rows(venv, None, half=True, hand_slots=slots)
            if state.teacher is None:
                with clock("table"):
                    labels = np.frombuffer(venv.agent_choices(args.teacher), np.int32)
            else:
                with clock("act"):
                    labels = np.full(venv.num_envs * venv.players, -1, np.int32)
                    labels[seat_index], rows.policy_target = teacher_policy(state.teacher, rows)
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
                done, rank_score, scores = step(venv, choices)
            with clock("book"):
                settle(pending, done, rank_score, scores)
    admit_ready(args, state)
    with clock("update"):
        soft = state.teacher is not None
        losses = train_imitation(args, model, optimizer, state.buffer, rng, soft) if state.buffer is not None else {}
    buffer_mb = state.buffer.nbytes() / 2**20 if state.buffer is not None else 0.0
    return {"expert": expert_share, "agree": agree / max(1, total), **losses, "buffer_mb": buffer_mb}


def teacher_policy(teacher, rows: Rows) -> tuple[np.ndarray, torch.Tensor]:
    """The teacher network's greedy move per row and its move distribution
    flattened like the rows' actions (the soft target for distillation)."""
    logits, _ = root_heads(teacher, rows)
    probs = np.zeros_like(logits)
    best = np.zeros(len(rows), np.int32)
    for i, (start, count) in enumerate(zip(rows.offsets.tolist(), rows.counts.tolist())):
        row = logits[start : start + count]
        row = np.exp(row - row.max())
        probs[start : start + count] = row / row.sum()
        best[i] = int(row.argmax())
    return best, torch.from_numpy(probs.astype(np.float32))


def admit_ready(args, state: ImitationState) -> None:
    """Move steps whose tables have all finished into the replay buffer."""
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


def settle(pending: Pending, done: np.ndarray, rank_score: np.ndarray, scores: np.ndarray) -> None:
    """Write each finished table's results into its rows' value and aux targets."""
    for e in np.nonzero(done)[0]:
        aux = aux_targets(scores[e])
        for targets, i, seat in pending.take(e):
            targets.value_target[i] = rank_score[e, seat]
            targets.aux_target[i] = aux[seat]


def evict_oldest(buffer: Rows, budget_bytes: int) -> Rows:
    if buffer.nbytes() <= budget_bytes:
        return buffer
    keep = int(len(buffer) * budget_bytes / buffer.nbytes())
    return buffer.select(torch.arange(len(buffer) - keep, len(buffer)))


def train_imitation(args, model, optimizer, buffer: Rows, rng, soft: bool = False) -> dict:
    """Fit the policy to ``buffer.target`` (one move per row), or with
    ``soft`` to the distribution ``buffer.policy_target``, plus value and aux."""
    device = device_of(model)
    model.train()
    policy_sum = value_sum = aux_sum = 0.0
    batches = 0
    for _ in range(args.epochs):
        for index in width_groups(buffer.counts, args.minibatch_slots, rng):
            batch = buffer.batch(index, device)
            logits, value, aux = model.heads(*batch)
            if soft:
                target = buffer.policy_targets(index, device)
                policy_loss = -(target * F.log_softmax(logits, dim=1)).sum(1).mean()
            else:
                policy_loss = F.cross_entropy(logits, buffer.target[index].to(device))
            value_loss = F.mse_loss(value, buffer.value_target[index].to(device))
            points_loss = aux_loss(args, aux, buffer.aux_target[index].to(device))
            loss = policy_loss + args.value_coef * value_loss + points_loss + belief_loss(args, model, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            policy_sum += policy_loss.item()
            value_sum += value_loss.item()
            aux_sum += points_loss.item()
            batches += 1
    model.eval()
    return {"policy_loss": policy_sum / batches, "value_loss": value_sum / batches, "aux_loss": aux_sum / batches}


# ---- Self-play (PPO) --------------------------------------------------------


def learner_seats(seeds: np.ndarray, players: int, self_play_share: float) -> np.ndarray:
    """Which seats the learner plays at each table ([E, P] bool), fixed per
    deal by its seed (uint64).

    Most tables seat one learner (rotating with the seed) among teacher
    opponents; a ``self_play_share`` of tables seat the learner everywhere.
    """
    # uint64 products wrap modulo 2**64, which keeps them exact modulo 2**32.
    everyone = (seeds * np.uint64(2654435761) % np.uint64(2**32)) / 2**32 < self_play_share
    mask = np.zeros((len(seeds), players), bool)
    mask[np.arange(len(seeds)), (seeds % np.uint64(players)).astype(np.int64)] = True
    mask[everyone] = True
    return mask


def selfplay_iteration(args, model, optimizer, venvs, rng, clock: Stopwatch, opponents: League, regulariser=None) -> dict:
    """Play ``--games`` tables against teacher and league opponents, then
    update with PPO (selfplay) or toward TD(lambda) returns (td)."""
    weights = opponents.weights()
    # Opponent rows are cut from the learner's, so fetch hands for whoever reads more.
    slots = max([action_net.hand_slots(model)] + [acting_hand_slots(o.model) for o in opponents.members])
    on_device = acts_on_device(args, model, opponents)
    # The host path's helpers (styles, the critic's cache) are not made for threads.
    assert on_device or not args.parallel_tables, "--parallel-tables needs every seat on the device path"
    games_per_venv = max(1, args.games // len(venvs))

    def play(venv, venv_rng, venv_clock) -> Generator[None, None, TablesPlayed]:
        return play_tables(args, model, venv, games_per_venv, slots, on_device, opponents.members, weights, venv_rng, venv_clock, regulariser)

    if args.parallel_tables:
        # Each player count plays in its own thread: the engine and torch both
        # release the GIL, so one count's step overlaps another's forward pass.
        # The phase clocks then add up thread time, which exceeds wall time.
        clocks = [Stopwatch() for _ in venvs]
        with ThreadPoolExecutor(len(venvs)) as pool:
            # A generator is not shared between threads: each count draws from its own.
            rngs = [np.random.default_rng(seed) for seed in rng.integers(2**63, size=len(venvs))]
            parts = list(pool.map(lambda *a: drain(play(*a)), venvs, rngs, clocks))
        for venv_clock in clocks:
            for phase, seconds in venv_clock.seconds.items():
                clock.seconds[phase] += seconds
    else:
        parts = interleave([play(venv, rng, clock) for venv in venvs])
    with clock("book"):
        # Rows of tables still playing keep NaN targets and are left out.
        data, counts = finished_data([p for part in parts for p in part.played], [f for part in parts for f in part.forked], device_of(model))
    with clock("update"):
        update = td_update if args.mode == "td" else ppo_update
        stats = update(args, model, optimizer, data, counts, rng)
    opponents.record(
        np.concatenate([m for part in parts for m in part.league_member]).astype(np.int64),
        np.concatenate([r for part in parts for r in part.league_rank]).astype(np.float64),
    )
    fork_count = sum(len(rows) for part in parts for rows in part.forked)
    fork = {"fork_rows": fork_count} if args.fork_groups else {}
    league = {"league": len(opponents), "league_rank_min": float(opponents.rank().min())} if len(opponents) else {}
    return {
        "games": sum(part.games for part in parts),
        "steps": sum(part.steps for part in parts),
        "learner_rank": float(np.concatenate([r for part in parts for r in part.learner_rank]).mean()),
        **fork,
        **league,
        **stats,
    }


@dataclass
class TablesPlayed:
    """One player count's share of a selfplay iteration (``play_tables``)."""

    played: list[Played]
    forked: list[Rows]
    games: int
    steps: int
    learner_rank: list[np.ndarray]  # per finished game, the learner seats' rank scores
    league_member: list[np.ndarray]  # per finished league game, for PFSP
    league_rank: list[np.ndarray]


def interleave(players: list[Generator[None, None, TablesPlayed]]) -> list[TablesPlayed]:
    """Run ``play_tables`` generators round-robin on this thread until each
    returns, and return their results in order. While one waits for the
    device after yielding, the next steps its tables on the host, so the
    device's work hides behind the engine's without another core."""
    results: list[TablesPlayed | None] = [None] * len(players)
    live = list(range(len(players)))
    while live:
        for i in list(live):
            try:
                next(players[i])
            except StopIteration as stop:
                results[i] = stop.value
                live.remove(i)
    assert all(r is not None for r in results), "a player count returned nothing"
    return results


def drain(player: Generator[None, None, TablesPlayed]) -> TablesPlayed:
    """Run one ``play_tables`` generator to its result."""
    return interleave([player])[0]


def play_tables(args, model, venv, games: int, slots: int, on_device: bool, members, weights, rng, clock: Stopwatch, regulariser) -> Generator[None, None, TablesPlayed]:
    """Step ``venv`` until ``games`` of its tables finish, recording the
    learner's decisions, then settle their returns. A generator: it yields
    while the device scores a step's rows, and returns what it played."""
    players = venv.players
    if args.sync_tables:
        with clock("table"):
            venv.redeal_started()
    out = TablesPlayed(played=[], forked=[], games=0, steps=0, learner_rank=[], league_member=[], league_rank=[])
    finishes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    # No table finishes before step 18, so the fork always happens.
    fork_at = rng.integers(FORK_AT_MAX + (LEADER_STEPS if args.leaders != "off" else 0)) if args.fork_groups else -1
    # A table finishes in ~20 steps; the bound only guards against a stall.
    for t in range(100 * games):
        if out.games >= games:
            break
        out.steps += 1
        if t == fork_at:
            with clock("fork"):
                out.forked.extend(fork_rows(args, model, venv, rng, slots))
        with clock("book"):
            seeds = np.array(venv.seeds(), np.uint64)
            table_learner = learner_seats(seeds, players, args.self_play_share)
            learner = table_learner.reshape(-1)
            # The checkpoint playing each non-learner seat; -1 for the teacher (or the learner).
            table_opponent = opponent_table(seeds, args.opponent_share, weights)
            seat_opponent = np.where(learner, -1, np.repeat(table_opponent, players))
            table_style = seat_styles(seeds, players, args.styles, style_bank(args.styles_from))
        with clock("table"):
            rows, seat_index = observe_rows(venv, learner | (seat_opponent >= 0), False, slots)
            teacher = ~learner & (seat_opponent < 0)
            choices = np.frombuffer(venv.agent_choices(args.teacher, teacher.astype(np.uint8).tobytes()), np.int32).copy()
        with clock("act"):
            owner = seat_opponent[seat_index]
            if on_device:
                pending = act_on_device_launch(model, members, rows, seat_index, owner)
            else:
                step_played = act_on_host(args, model, members, rows, seat_index, owner, choices, table_style, rng, regulariser)
        if on_device:
            # The device scores these rows while the caller steps another
            # player count's tables (``interleave``).
            yield
            with clock("act"):
                step_played = pending.finish(choices)
        if step_played is not None:
            if args.shaping:
                with clock("book"):
                    step_played.potential = args.shaping * margins(venv)[step_played.seat_index]
            if args.critic:
                with clock("act"):
                    # The critic predicts the rank score; the shaped return still to come is that minus the potential.
                    critic = value_net.estimate(args.critic, step_played.inputs.obs.cpu(), device_of(model))
                    step_played.value = (critic - step_played.potential).astype(np.float32)
            step_played.step = t
            out.played.append(step_played)
        with clock("table"):
            done, rank_score, scores = step(venv, choices)
        with clock("book"):
            ended = np.nonzero(done)[0]
            if len(ended) == 0:
                continue
            reward = final_reward(args, rank_score[ended], scores[ended])
            if args.styles:
                breakdowns = np.frombuffer(venv.finished_breakdowns(), np.int16).reshape(venv.num_envs, players, -1)
                reward = reward + np.stack([style_reward(table_style[e], breakdowns[e]) for e in ended])
            finishes[t] = (ended, reward, aux_targets(scores[ended]))
            won = table_learner[ended]
            out.learner_rank.append(rank_score[ended][won])
            league = (table_opponent[ended] >= 0) & ~won.all(1)
            out.league_member.append(table_opponent[ended][league])
            out.league_rank.append((rank_score[ended] * won).sum(1)[league] / won.sum(1)[league])
            out.games += len(ended)
    with clock("book"):
        settle_games(out.played, finishes, venv.num_envs * players, players, args.gae_lambda)
    return out


@dataclass
class Played:
    """One step's learner decisions. ``inputs`` holds what the update reads
    (obs, actions, the move taken and its log-probability), on the device
    that scored them; the numpy fields are what GAE reads once the games
    finish, and ``value_target``/``aux_target`` are its results (NaN for
    games still playing)."""

    inputs: Rows
    counts: np.ndarray  # [N] actions per row, int64
    seat_index: np.ndarray  # [N] table * players + seat
    value: np.ndarray  # [N] float32: PPO's baseline
    potential: np.ndarray  # [N] float32 shaping potential when acting
    reward: np.ndarray  # [N] float32 reward for this step alone
    step: int = -1
    value_target: np.ndarray | None = None
    aux_target: np.ndarray | None = None


def acts_on_device(args, model, opponents: League) -> bool:
    """Whether every seat's network can act in ``act_on_device``: plain
    PPO with no per-row inputs or rewards computed on the host, and
    opponents that sample from their own logits at a temperature."""
    if args.mode != "selfplay" or args.rnad or args.critic or args.styles:
        return False
    return type(model) is ActionScoringNet and all(samples_on_device(member) for member in opponents.members)


def samples_on_device(persona) -> bool:
    return (
        type(persona.model) is ActionScoringNet
        and persona.anchor is None
        and not persona.bias.any()
        and persona.style is None
        and persona.rating is None
        and persona.latent is None
    )


def act_on_device(model, members: list, rows: Rows, seat_index: np.ndarray, owner: np.ndarray, choices: np.ndarray) -> Played | None:
    """``act_on_device_launch`` and its ``finish`` back to back."""
    return act_on_device_launch(model, members, rows, seat_index, owner).finish(choices)


@dataclass
class PendingAct:
    """``act_on_device_launch``'s moves on their way back from the device."""

    back: torch.Tensor  # [rows] moves, then the learner's values, float32 on the host
    ready: torch.cuda.Event | None  # recorded after the copy back; None when nothing is in flight
    seat_index: np.ndarray
    learner: Played | None  # its ``value`` is filled in by ``finish``

    def finish(self, choices: np.ndarray) -> Played | None:
        """Wait for the copy back, write the moves into ``choices`` and
        return the learner's decisions (None when it had no rows)."""
        if self.ready is not None:
            self.ready.synchronize()
        back = self.back.numpy()
        n = len(self.seat_index)
        assert len(back) == n + (0 if self.learner is None else len(self.learner.seat_index)), "copy back has the wrong length"
        choices[self.seat_index] = back[:n].astype(np.int32)
        if self.learner is not None:
            self.learner.value = back[n:].astype(np.float32)
        return self.learner


def act_on_device_launch(model, members: list, rows: Rows, seat_index: np.ndarray, owner: np.ndarray) -> PendingAct:
    """Every acting row's move in one round trip to the device: the rows go
    there in one upload, each owner's network scores its own rows (``owner``
    -1 is the learner, which samples from its policy; k is league member k,
    which samples at its temperature, greedy at 0), and the moves come back
    in one copy with the learner's values. The copy back is only started:
    the host is free until ``PendingAct.finish``, so another player count's
    tables can step while the device works. The learner's rows stay on the
    device for the update.

    The same moves as ``act_on_host`` in distribution: Gumbel-max draws
    from softmax(logits / temperature) like ``sample_moves`` and
    ``Categorical``, on the device instead of the host."""
    if len(rows) == 0:
        return PendingAct(torch.zeros(0), None, seat_index, None)
    device = device_of(model)
    counts = rows.counts.numpy()
    offsets = rows.offsets.numpy()
    owners = [k for k in [-1, *range(len(members))] if (owner == k).any()]
    index = [np.nonzero(owner == k)[0] for k in owners]
    # Everything the step reads goes up before any kernel runs: a copy from
    # pageable memory waits for the device, which is idle only now.
    parts = []
    for rows_k in index:
        counts_k = counts[rows_k]
        parts += [rows_k, ragged_positions(offsets[rows_k], counts_k), counts_k, np.repeat(np.arange(len(rows_k)), counts_k)]
    packed = torch.from_numpy(np.concatenate(parts)).to(device).split([len(p) for p in parts])
    obs = rows.obs.to(device)
    features = rows.action_features.to(device)
    ids = rows.action_ids.to(device)
    hands = rows.hands.to(device)
    chosen = torch.empty(len(rows), dtype=torch.int64, device=device)
    learner = None
    with torch.no_grad():
        for g, k in enumerate(owners):
            rows_d, positions_d, counts_d, row_d = packed[4 * g : 4 * g + 4]
            net = model if k < 0 else members[k].model
            obs_k, features_k, ids_k, hands_k = obs[rows_d], features[positions_d], ids[positions_d], hands[rows_d]
            logits, value = flat_scores(net, obs_k, features_k, ids_k, counts_d, hands_k.long(), counts[index[g]])
            local_offsets = torch.cumsum(counts_d, 0) - counts_d
            temperature = 1.0 if k < 0 else members[k].temperature
            scores = logits if temperature == 0 else logits / temperature + gumbel_noise(logits)
            choice = segment_argmax(scores, row_d, local_offsets, len(index[g]))
            chosen[rows_d] = choice
            if k < 0:
                logp = logits[local_offsets + choice] - segment_logsumexp(logits, row_d, len(index[g]))
                learner = (g, obs_k, features_k, ids_k, counts_d, local_offsets, hands_k, choice, logp, value)
        # One copy back, the only wait on the device this step. Without
        # blocking, the copy lands in pinned memory, so the event says when.
        back = torch.cat([chosen.float()] + ([] if learner is None else [learner[-1].float()])).to("cpu", non_blocking=True)
    ready = None
    if device.type == "cuda":
        ready = torch.cuda.Event()
        ready.record()
    if learner is None:
        return PendingAct(back, ready, seat_index, None)
    g, obs_k, features_k, ids_k, counts_d, local_offsets, hands_k, choice, logp, _ = learner
    n = len(index[g])
    inputs = Rows(
        obs=obs_k,
        action_features=features_k,
        action_ids=ids_k,
        offsets=local_offsets,
        counts=counts_d,
        target=choice,
        value_target=obs_k.new_empty(0),
        logp=logp,
        value=obs_k.new_empty(0),
        aux_target=obs_k.new_empty(0),
        policy_target=obs_k.new_empty(0),
        potential=obs_k.new_empty(0),
        reward=obs_k.new_empty(0),
        hands=hands_k,
    )
    zeros = np.zeros(n, np.float32)
    played = Played(inputs, counts[index[g]], seat_index[index[g]], np.empty(0, np.float32), zeros, zeros.copy())
    return PendingAct(back, ready, seat_index, played)


def act_on_host(args, model, members: list, rows: Rows, seat_index, owner, choices, table_style, rng, regulariser) -> Played | None:
    """``act_on_device``'s job for what it cannot run there: league members
    with biases, anchors or styles, the critic, R-NaD, style inputs and TD
    (``acts_on_device``). Rows are cut on the host and each network's moves
    come back separately."""
    for k, member in enumerate(members):
        theirs = np.nonzero(owner == k)[0]
        if len(theirs):
            choices[seat_index[theirs]] = member.act(rows.select(torch.from_numpy(theirs)), rng)
    own = np.nonzero(owner < 0)[0]
    if len(own) == 0:
        return None
    rows, seat_index = rows.select(torch.from_numpy(own)), seat_index[own]
    if args.styles:
        rows.obs = torch.cat([rows.obs, torch.from_numpy(table_style.reshape(len(choices), -1)[seat_index])], 1)
    if args.mode == "td":
        rows.target, rows.logp, rows.value = value_act(model, rows, args.temperature)
    else:
        rows.target, rows.logp, rows.value = policy_act(model, rows, sample=True)
    if args.rnad:
        # R-NaD's regularised reward: pay for drifting from the reference policy.
        rows.reward = -args.rnad * (rows.logp - chosen_logp(regulariser, rows, rows.target))
    choices[seat_index] = rows.target.numpy()
    n = len(rows)
    return Played(rows, rows.counts.numpy(), seat_index, rows.value.numpy().astype(np.float32), np.zeros(n, np.float32), rows.reward.numpy().astype(np.float32))


def flat_scores(model, obs, features, ids, counts_d, hands, counts: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """``flat_forward`` on rows already on the device, in chunks of at most
    ``INFERENCE_SLOTS`` actions cut by the host's copy of ``counts``."""
    if len(counts) == 0:
        return obs.new_zeros(0), obs.new_zeros(0)
    ends = np.cumsum(counts)
    logits, values = [], []
    for start, stop in contiguous_chunks(torch.from_numpy(counts), INFERENCE_SLOTS):
        first, last = int(ends[start] - counts[start]), int(ends[stop - 1])
        chunk_logits, chunk_value = action_net.flat_heads(
            model, obs[start:stop], features[first:last].float(), ids[first:last], counts_d[start:stop], hands[start:stop]
        )
        logits.append(chunk_logits)
        values.append(chunk_value)
    return torch.cat(logits), torch.cat(values)


def ragged_positions(offsets: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The indices of rows' actions back to back: row ``i``'s are
    ``offsets[i] : offsets[i] + counts[i]``."""
    starts = np.cumsum(counts) - counts
    return np.arange(int(counts.sum())) + np.repeat(offsets - starts, counts)


def gumbel_noise(logits: torch.Tensor) -> torch.Tensor:
    """Standard Gumbel noise like ``logits``: -log of an Exp(1) draw, kept
    off zero so a draw is never infinite."""
    return -torch.empty_like(logits).exponential_().clamp_min_(torch.finfo(logits.dtype).tiny).log_()


def segment_argmax(scores: torch.Tensor, row: torch.Tensor, offsets: torch.Tensor, n: int) -> torch.Tensor:
    """Per row, the index among its actions of its highest score, the first
    on ties like ``argmax``; ``row`` maps each action to its row. Nothing
    is read back to the host."""
    best = torch.full((n,), -math.inf, device=scores.device).scatter_reduce(0, row, scores, "amax")
    position = torch.arange(len(scores), device=scores.device)
    candidate = torch.where(scores == best[row], position, len(scores))
    first = torch.full((n,), len(scores), device=scores.device).scatter_reduce(0, row, candidate, "amin")
    return first - offsets


def segment_logsumexp(logits: torch.Tensor, row: torch.Tensor, n: int) -> torch.Tensor:
    """Per row, the logsumexp of its actions' logits."""
    best = torch.full((n,), -math.inf, device=logits.device).scatter_reduce(0, row, logits, "amax")
    total = torch.zeros(n, device=logits.device).scatter_add_(0, row, (logits - best[row]).exp())
    return best + total.log()


def settle_games(played: list[Played], finishes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], seats: int, players: int, lam: float) -> None:
    """GAE (gamma = 1) per seat over one VecEnv's batch of steps. The reward
    is the final rank score, plus each step's own ``reward`` and the change
    in ``potential`` (zero at the end), which are both zero unless --rnad
    or --shaping set them. Shaping by a potential telescopes, so it leaves
    the return's optimum alone and only spreads credit over the game (Ng et
    al. 1999).

    ``finishes[t]`` lists the tables that finished at step ``t`` with each
    seat's final reward [n, P] and aux targets [n, P, AUX_OUTPUTS]. Walking
    the steps backwards, a finish starts its seats' trajectories, so the
    rows of step ``t`` belong to the game that ends at or after it, and
    rows after a table's last finish stay unfinished (NaN).

    Writes the return target into ``value_target``; the advantage is
    recovered as ``value_target - value``. When ``value`` holds the chosen
    action's value (td), the same recursion gives the TD(lambda) target.
    The arithmetic runs in float64 in the order a per-seat loop would.
    """
    live = np.zeros(seats, bool)
    next_value = np.zeros(seats)
    next_potential = np.zeros(seats)
    advantage = np.zeros(seats)
    aux = np.full((seats, action_net.AUX_OUTPUTS), np.nan, np.float32)
    by_step = {p.step: p for p in played}
    assert len(by_step) == len(played), "one learner step per VecEnv step"
    for t in sorted(set(finishes) | set(by_step), reverse=True):
        if t in finishes:
            tables, reward, aux_t = finishes[t]
            seat = (tables[:, None] * players + np.arange(players)).reshape(-1)
            live[seat] = True
            next_value[seat] = reward.reshape(-1)
            next_potential[seat] = 0.0
            advantage[seat] = 0.0
            aux[seat] = aux_t.reshape(-1, action_net.AUX_OUTPUTS)
        p = by_step.get(t)
        if p is None:
            continue
        s = p.seat_index
        v = p.value.astype(np.float64)
        potential = p.potential.astype(np.float64)
        delta = p.reward.astype(np.float64) + (next_potential[s] - potential) + next_value[s] - v
        advantage[s] = delta + lam * advantage[s]
        p.value_target = np.where(live[s], advantage[s] + v, np.nan).astype(np.float32)
        p.aux_target = np.where(live[s][:, None], aux[s], np.nan).astype(np.float32)
        next_value[s] = v
        next_potential[s] = potential


def finished_data(played: list[Played], forked: list[Rows], device: torch.device) -> tuple[Rows, np.ndarray]:
    """Every learner row whose game finished, and the forked rows, as one
    ``Rows`` on ``device`` with its action counts on the host. The host's
    copies of the indices go up in one piece, so nothing is read back."""
    counts = np.concatenate([p.counts for p in played] + [f.counts.numpy() for f in forked])
    value_target = np.concatenate([p.value_target for p in played] + [f.value_target.numpy() for f in forked])
    keep = np.nonzero(~np.isnan(value_target))[0]
    assert len(keep), "no finished learner games this iteration; raise --games"

    def host(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for p in played] + [getattr(f, name).numpy() for f in forked])

    def joined(name: str) -> torch.Tensor:
        return torch.cat([getattr(p.inputs, name).to(device) for p in played] + [getattr(f, name).to(device) for f in forked])

    n = len(counts)
    offsets = np.cumsum(counts) - counts
    positions = ragged_positions(offsets[keep], counts[keep])
    indices = torch.from_numpy(np.concatenate([keep, positions, offsets, counts])).to(device)
    keep_d, positions_d, offsets_d, counts_d = indices.split([len(keep), len(positions), n, n])
    side = torch.from_numpy(
        np.concatenate([host("value"), value_target, host("potential"), host("reward"), host("aux_target").reshape(-1)]).astype(np.float32)
    ).to(device)
    value, value_target_d, potential, reward, aux_target = side.split([n, n, n, n, n * action_net.AUX_OUTPUTS])
    features = joined("action_features")
    rows = Rows(
        obs=joined("obs"),
        action_features=features,
        action_ids=joined("action_ids"),
        offsets=offsets_d,
        counts=counts_d,
        target=joined("target"),
        value_target=value_target_d,
        logp=joined("logp"),
        value=value,
        aux_target=aux_target.reshape(n, action_net.AUX_OUTPUTS),
        policy_target=features.new_zeros(len(features), dtype=torch.float32),
        potential=potential,
        reward=reward,
        hands=joined("hands"),
    )
    return rows.select(keep_d, positions_d), counts[keep]


def fork_rows(args, model, venv: py7wonders.VecEnv, rng, hand_slots: int) -> list[Rows]:
    """Same-position groups (--fork-groups): fork that many live tables
    --fork-size ways, each copy with the real hands and its group's shared
    future decks, and play every copy out with the learner in every seat.

    A seat's advantage is its final rank minus the mean rank of the same
    seat in its sibling copies (leave one out). The siblings share the
    position and the deals, so the baseline removes their luck without a
    value head, and it is unbiased: no sibling sees this copy's moves.
    PPO reads the advantage as ``value_target - value``, so ``value``
    holds the baseline. The value head learns the Monte Carlo return.

    With --fork-greedy only the first step samples and every later move is
    the argmax. The copies share their deals, so a copy's result depends
    only on the first moves its seats sampled: the advantage of that first
    move is free of the noise of the rest of the game. Only the first
    step's rows train, since the greedy moves after it are off-policy.
    """
    players = venv.players
    size = args.fork_size
    tables = rng.choice(venv.num_envs, size=min(args.fork_groups, venv.num_envs), replace=False)
    seeds = rng.integers(2**62, size=len(tables))
    copies = len(tables) * size
    branch = venv.branch(np.repeat(tables, size).tolist(), [0] * copies, np.repeat(seeds, size).tolist(), oracle=True)
    played: list[tuple[Rows, np.ndarray]] = []
    rank = np.full((copies, players), np.nan, np.float32)
    aux = np.full((copies, players, action_net.AUX_OUTPUTS), np.nan, np.float32)
    for step_index in range(ROLLOUT_STEPS_MAX):
        if not np.isnan(rank[:, 0]).any():
            break
        trains = step_index == 0 or not args.fork_greedy
        rows, seat_index = observe_rows(branch, None, False, hand_slots)
        rows.target, rows.logp, _ = policy_act(model, rows, sample=trains)
        if args.shaping:
            rows.potential = torch.from_numpy(args.shaping * margins(branch)[seat_index])
        choices = np.full(copies * players, -1, np.int32)
        choices[seat_index] = rows.target.numpy()
        if trains:
            played.append((rows, seat_index))
        done, rank_score, scores = step(branch, choices)
        for e in np.nonzero(done)[0]:
            rank[e] = final_reward(args, rank_score[e], scores[e])
            aux[e] = aux_targets(scores[e])
    assert not np.isnan(rank).any(), f"forked tables did not finish in {ROLLOUT_STEPS_MAX} steps"
    grouped = rank.reshape(len(tables), size, players)
    sibling_mean = ((grouped.sum(1, keepdims=True) - grouped) / (size - 1)).reshape(-1)
    final = rank.reshape(-1)
    aux = aux.reshape(copies * players, action_net.AUX_OUTPUTS)
    for rows, seat_index in played:
        # The shaping potential telescopes to minus its value at this step,
        # the same in every copy: it leaves the advantage alone and gives
        # the shaped value head its usual target (see settle_games).
        rows.value_target = torch.from_numpy(final[seat_index]) - rows.potential
        rows.value = torch.from_numpy(sibling_mean[seat_index]) - rows.potential
        rows.aux_target = torch.from_numpy(aux[seat_index])
    return [rows for rows, _ in played]


def final_reward(args, rank_score: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Per seat [P] (or [E, P] for several tables): the rank score, plus --margin-reward times the seat's
    final points minus its opponents' mean, / POINTS_SCALE. The margin
    separates a narrow loss from a rout, so it carries more signal per game
    than the rank alone, but it also changes what the policy optimises."""
    if not args.margin_reward:
        return rank_score
    others = (scores.sum(-1, keepdims=True) - scores) / (scores.shape[-1] - 1)
    return (rank_score + args.margin_reward * (scores - others) / POINTS_SCALE).astype(np.float32)


def seat_styles(seeds: np.ndarray, players: int, share: float, bank: np.ndarray | None = None) -> np.ndarray:
    """Each seat's style ([E, P, len(STYLE_TERMS)] float32), fixed per deal
    by its seed (uint64). A ``share`` of seats weigh each term with chance
    STYLE_TERM_SHARE, by a weight uniform below STYLE_WEIGHT_MAX, or take a
    row of ``bank`` (a person's leaning, ``--styles-from``); the rest have
    the zero style, the plain objective."""
    terms = len(action_net.STYLE_TERMS)
    counter = np.arange(players * (1 + 2 * terms), dtype=np.uint64)
    u = seed_uniforms(seeds[:, None] * np.uint64(players * (1 + 2 * terms)) + counter[None, :])
    u = u.reshape(len(seeds), players, 1 + 2 * terms)
    styled = u[..., :1] < share
    if bank is not None:
        return (styled * bank[(u[..., 1] * len(bank)).astype(np.int64)]).astype(np.float32)
    weighed = u[..., 1 : 1 + terms] < STYLE_TERM_SHARE
    return (styled * weighed * u[..., 1 + terms :] * STYLE_WEIGHT_MAX).astype(np.float32)


@functools.cache
def style_bank(path: str | None) -> np.ndarray | None:
    """``--styles-from``'s bank, read once; None without one."""
    if path is None:
        return None
    bank = np.load(path).astype(np.float32)
    assert bank.ndim == 2 and bank.shape[1] == len(action_net.STYLE_TERMS), f"{path}: not [N, {len(action_net.STYLE_TERMS)}]"
    assert len(bank) > 0, f"{path}: an empty bank"
    assert np.isfinite(bank).all(), f"{path}: weights are finite"
    return bank


def seed_uniforms(keys: np.ndarray) -> np.ndarray:
    """A uniform in [0, 1) per uint64 key: the SplitMix64 finaliser, so
    neighbouring keys give unrelated draws."""
    with np.errstate(over="ignore"):
        x = keys.astype(np.uint64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / 2.0**53


def style_reward(style: np.ndarray, breakdown: np.ndarray) -> np.ndarray:
    """Per seat [P]: its style ([P, len(STYLE_TERMS)]) times its final points
    by category, then its margin over its two neighbours' mean, / POINTS_SCALE.
    ``breakdown`` is one table's VecEnv.finished_breakdowns, [P, 7]."""
    categories = len(action_net.STYLE_TERMS) - 1
    total = breakdown[:, -1].astype(np.float32)
    neighbours = (np.roll(total, 1) + np.roll(total, -1)) / 2
    terms = np.concatenate([breakdown[:, :categories], (total - neighbours)[:, None]], 1) / POINTS_SCALE
    return (style * terms).sum(1).astype(np.float32)


def margins(venv: py7wonders.VecEnv) -> np.ndarray:
    """Per seat [E * P]: its running points minus its opponents' mean, / POINTS_SCALE."""
    points = np.frombuffer(venv.points(), np.float32).reshape(venv.num_envs, venv.players)
    others = (points.sum(1, keepdims=True) - points) / (venv.players - 1)
    return ((points - others) / POINTS_SCALE).reshape(-1).astype(np.float32)


def chosen_logp(model, rows: Rows, actions: torch.Tensor) -> torch.Tensor:
    """``model``'s log-probability of ``actions`` (one per row)."""
    logp = torch.zeros(len(rows))
    with torch.no_grad():
        for index in width_groups(rows.counts, INFERENCE_SLOTS, None):
            logits, _ = model(*rows.batch(index, device_of(model)))
            row_logp = torch.log_softmax(logits.float(), dim=1)
            logp[index] = row_logp.gather(1, actions[index].to(row_logp.device)[:, None]).squeeze(1).cpu()
    return logp


def ppo_update(args, model, optimizer, data: Rows, counts: np.ndarray, rng) -> dict:
    """Clipped PPO over every finished-game row, in width-grouped minibatches.

    ``counts`` is the host's copy of ``data.counts``: the minibatches are cut
    on the host and go up in one piece, and the device is read back once
    per epoch, for the KL early stop, not once per minibatch."""
    device = device_of(model)
    on_device = data.to(device)
    advantage = on_device.value_target - on_device.value
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
    target = on_device.target
    old_logp = on_device.logp
    value_target = on_device.value_target
    points = on_device.aux_target
    model.train()
    names = ("pi_loss", "v_loss", "entropy", "aux_loss", "belief_loss")
    totals = torch.zeros(len(names), device=device)
    batches = epochs = 0
    kl = 0.0
    for groups, widths in minibatches(counts, args.minibatch_slots, args.ppo_epochs, rng, device):
        epochs += 1
        kl_sum = torch.zeros((), device=device)
        for index, width in zip(groups, widths):
            # bf16 autocast for the network only; the losses stay in float32.
            batch = on_device.batch(index, device, width)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                logits, value, aux = model.heads(*batch)
            logits, value = logits.float(), value.float()
            aux = None if aux is None else aux.float()
            # Validation reads the device back twice per minibatch; the targets are legal by construction.
            dist = torch.distributions.Categorical(logits=logits, validate_args=False)
            logp = dist.log_prob(target[index])
            ratio = torch.exp(logp - old_logp[index])
            adv = advantage[index]
            pi_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
            v_loss = F.mse_loss(value, value_target[index])
            entropy = dist.entropy().mean()
            points_loss = aux_loss(args, aux, points[index])
            loss = pi_loss + args.value_coef * v_loss - args.entropy_coef * entropy + points_loss
            beliefs = belief_loss(args, model, batch)
            loss = loss + beliefs
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            kl_sum += (old_logp[index] - logp).mean().detach()
            totals += torch.stack([pi_loss, v_loss, entropy, points_loss, beliefs]).detach()
            batches += 1
        kl = float(kl_sum) / len(groups)
        if kl > args.kl_max:
            break
    model.eval()
    means = (totals / batches).tolist()
    return {"rows": len(data), **dict(zip(names, means)), "kl": kl, "epochs": epochs}


def minibatches(counts: np.ndarray, slots_max: int, epochs: int, rng, device: torch.device) -> Iterator[tuple[list[torch.Tensor], list[int]]]:
    """Per epoch, ``width_groups``' minibatches as index tensors on
    ``device`` and each one's widest row. Every epoch's indices go up in one
    copy before the first runs: a copy from the host waits for the device,
    so copying between minibatches would stall it."""
    plans = [width_groups(torch.from_numpy(counts), slots_max, rng) for _ in range(epochs)]
    sizes = [len(index) for plan in plans for index in plan]
    flat = torch.cat([index for plan in plans for index in plan]).to(device).split(sizes)
    at = 0
    for plan in plans:
        yield list(flat[at : at + len(plan)]), [int(counts[index.numpy()].max()) for index in plan]
        at += len(plan)


def value_act(model, rows: Rows, temperature: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(choice, log-probability, value of the chosen action) per row, drawn
    from a softmax over action values (sigmoid of the logits) at ``temperature``."""
    n = len(rows)
    choice = torch.zeros(n, dtype=torch.int64)
    logp = torch.zeros(n)
    value = torch.zeros(n)
    groups = width_groups(rows.counts, INFERENCE_SLOTS, None)
    if device_of(model).type != "cpu":
        # Ship the ragged rows once and pad them on the device, instead of
        # padding on the CPU and shipping the padding.
        rows = rows.to(device_of(model))
    with torch.no_grad():
        for index in groups:
            obs, features, ids, hands = rows.batch(index, device_of(model))
            q = torch.sigmoid(model(obs, features, ids, hands)[0])
            dist = torch.distributions.Categorical(logits=(q / temperature).masked_fill(ids == 0, action_net.MASKED_LOGIT))
            a = dist.sample()
            choice[index] = a.cpu()
            logp[index] = dist.log_prob(a).cpu()
            value[index] = q.gather(1, a[:, None]).squeeze(1).cpu()
    return choice, logp, value


def td_update(args, model, optimizer, data: Rows, counts: np.ndarray, rng) -> dict:
    """Regress each chosen action's value toward its TD(lambda) return; the
    state value head learns the same target as a baseline and for search."""
    device = device_of(model)
    on_device = data.to(device)
    target = on_device.target
    value_target = on_device.value_target
    points = on_device.aux_target
    model.train()
    totals = {"q_loss": 0.0, "v_loss": 0.0, "aux_loss": 0.0}
    batches = 0
    for groups, widths in minibatches(counts, args.minibatch_slots, args.epochs, rng, device):
        for index, width in zip(groups, widths):
            logits, value, aux = model.heads(*on_device.batch(index, device, width))
            q = torch.sigmoid(logits.gather(1, target[index][:, None]).squeeze(1))
            q_loss = F.mse_loss(q, value_target[index])
            v_loss = F.mse_loss(value, value_target[index])
            points_loss = aux_loss(args, aux, points[index])
            loss = q_loss + args.value_coef * v_loss + points_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals["q_loss"] += q_loss.item()
            totals["v_loss"] += v_loss.item()
            totals["aux_loss"] += points_loss.item()
            batches += 1
    model.eval()
    return {"rows": len(data), **{k: v / batches for k, v in totals.items()}}


# ---- Expert iteration ---------------------------------------------------------


def exit_iteration(args, model, optimizer, venvs, state: ImitationState, rng, clock: Stopwatch) -> dict:
    """Self-play in which ``--search-rows`` decisions per step are searched.
    Searched seats play the search's move, and the network imitates it."""
    gains: list[np.ndarray] = []
    agree = searched = 0
    for venv, pending in zip(venvs, state.pending):
        for _ in range(args.steps):
            with clock("table"):
                rows, seat_index = observe_rows(venv, None, half=False, hand_slots=action_net.hand_slots(model))
            with clock("act"):
                choices = np.full(venv.num_envs * venv.players, -1, np.int32)
                choices[seat_index] = policy_act(model, rows, sample=True)[0].numpy()
            # Only decisions with a real choice are worth searching.
            open_rows = np.nonzero(rows.counts.numpy() > 1)[0]
            pick = rng.choice(open_rows, min(args.search_rows, len(open_rows)), replace=False)
            if len(pick):
                labeled = rows.select(torch.from_numpy(pick))
                with clock("search"):
                    if args.mcts:
                        best, gain, top, policy = mcts_search(model, venv, labeled, seat_index[pick], args, rng)
                        labeled.policy_target = torch.from_numpy(policy)
                    elif args.gumbel:
                        best, gain, top, policy = gumbel_search(model, venv, labeled, seat_index[pick], args, rng)
                        labeled.policy_target = torch.from_numpy(policy)
                    else:
                        best, gain, top = search(model, venv, labeled, seat_index[pick], args, rng)
                with clock("book"):
                    labeled.target = torch.from_numpy(best)
                    labeled.action_features = labeled.action_features.half()
                    choices[seat_index[pick]] = best
                    pending.add(labeled, seat_index[pick], venv.players)
                    state.waiting.append(labeled)
                    gains.append(gain)
                    agree += int((best == top).sum())
                    searched += len(pick)
            with clock("table"):
                done, rank_score, scores = step(venv, choices)
            with clock("book"):
                settle(pending, done, rank_score, scores)
    admit_ready(args, state)
    with clock("update"):
        losses = train_imitation(args, model, optimizer, state.buffer, rng, soft=args.gumbel or args.mcts > 0) if state.buffer is not None else {}
    buffer_mb = state.buffer.nbytes() / 2**20 if state.buffer is not None else 0.0
    gain = float(np.concatenate(gains).mean()) if gains else 0.0
    return {"searched": searched, "search_agree": agree / max(1, searched), "search_gain": gain, **losses, "buffer_mb": buffer_mb}


def search(
    model,
    venv: py7wonders.VecEnv,
    rows: Rows,
    seat_index: np.ndarray,
    args,
    rng,
    personas: list | None = None,
    robust: float = 0.0,
    target: np.ndarray | None = None,
    rival: bool = False,
    spite: float = 1.0,
) -> tuple[np.ndarray, ...]:
    """Pick each row's move among its top ``--candidates`` policy moves by
    playing each to the end in ``--worlds`` determinized worlds, the network
    greedy in every seat. A row's candidates share worlds (common random
    numbers), so their differences are not drowned by deal luck.

    With ``--search-worlds-max``, rows still undecided after a round play
    another ``--worlds`` worlds (see ``SEARCH_STOP_Z``), so the budget goes
    to close calls; each round forks at most as many worlds as the first.

    ``personas`` (``personas.Persona``s), when given, play the other seats
    in the rollouts, as Pluribus's continuation strategies stand in for the
    ways opponents may play on. Each (world, seat) draws one, the same for
    every candidate. With ``robust`` > 0 every opponent in world ``w``
    plays persona ``w % len(personas)`` instead, and a candidate scores the
    soft minimum of its mean under each persona (``robust_means``, with
    ``robust`` its sharpness): a move that is good against every kind of
    table, not only on average.

    ``target``, when given, is per row a seat of the row's table, and the
    search scores moves by that seat's negated rank score instead of the
    root's: a spoiler that plays only to sink one player (search_arena's
    ``spoil:``). The returned gain is then in the target's rank score, lost.
    With ``spite`` below 1 a move scores (1 - spite) x the root's rank
    score minus spite x the target's: a player that weighs winning against
    sinking the target (``spoil@SPITE:``). With ``rival`` it scores moves
    by finishing ahead of the target (1, a tie 1/2, behind 0), whatever the
    other seats do (``rival:``).

    Returns per row: the best move, its mean rank score minus that of the
    policy's top move, and the policy's top move.
    """
    assert robust >= 0, "a soft minimum's sharpness is not negative"
    assert robust == 0 or personas, "a robust search scores candidates per persona"
    candidates, valid, per_world = search_worlds(
        model, venv, rows, seat_index, args, rng, personas=personas, per_table=robust > 0, target=target, rival=rival, spite=spite
    )
    n = len(candidates)
    mean = robust_means(per_world, valid, len(personas), robust) if robust > 0 else candidate_means(per_world, valid)
    best = mean.argmax(1)
    at = np.arange(n)
    if args.search_z > 0 and args.worlds > 1:
        # Paired over the shared worlds: best candidate minus the top move.
        sure = paired_z(per_world, best) > args.search_z
        best = np.where(sure, best, 0)
    return candidates[at, best], mean[at, best] - mean[:, 0], candidates[:, 0]


def search_worlds(
    model,
    venv: py7wonders.VecEnv,
    rows: Rows,
    seat_index: np.ndarray,
    args,
    rng,
    personas: list | None = None,
    per_table: bool = False,
    target: np.ndarray | None = None,
    rival: bool = False,
    spite: float = 1.0,
    chosen: tuple[np.ndarray, np.ndarray] | None = None,
    world_base: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``search``'s rollouts: per row its candidates (the policy's top
    ``--candidates`` moves, best first, or ``chosen``: candidates and which
    exist, from another prior) [N, K], which exist [N, K], and the
    root's rank score in each world for each candidate [N, worlds_max, K],
    NaN where not played. With ``target`` (a seat per row), the target
    seat's rank score negated (blended with the root's by ``spite``), or
    with ``rival`` whether the root finished ahead of it, in place of the
    root's rank score. Row ``i``'s worlds are seeded from ``world_base +
    i * worlds_max``, a fresh draw from ``rng`` unless given."""
    players = venv.players
    candidates, valid = top_moves(model, rows, args.candidates) if chosen is None else chosen
    n, k = candidates.shape
    assert n == len(rows), "one row of candidates per row"
    assert k >= 2, "search needs an alternative to the policy's top move"
    counts = rows.counts.numpy()
    worlds_max = max(args.worlds, args.search_worlds_max)
    assert worlds_max == args.worlds or args.worlds >= 2, "deciding to stop needs two worlds per round"
    assert not per_table or args.worlds % len(personas) == 0, "every persona plays as many worlds per round"
    assert target is None or target.shape == (len(rows),), "one target seat per row"
    # NaN marks worlds a row did not play (it stopped early) and invalid candidates.
    per_world = np.full((n, worlds_max, k), np.nan)
    if world_base is None:
        world_base = int(rng.integers(2**62))
    active = np.arange(n)
    for played in range(0, worlds_max - args.worlds + 1, args.worlds):
        # One world per (row, world, candidate) that exists, seeded per (row, world).
        local_r, w, c = np.nonzero(np.broadcast_to(valid[active, None, :], (len(active), args.worlds, k)))
        r = active[local_r]
        seats = seat_index[r] % players
        seeds = world_base + r * worlds_max + played + w
        branch = fork_worlds(venv, seat_index[r] // players, seats, seeds, args)
        continuation = None if personas is None else continuation_of(seeds, played + w, players, len(personas), per_table)
        per_world[r, played + w, c] = rollout_values(
            model,
            branch,
            seats,
            candidates[r, c],
            counts[r],
            args,
            rng=rng,
            personas=personas,
            continuation=continuation,
            target=None if target is None else target[r],
            rival=rival,
            spite=spite,
        )
        if played + args.worlds >= worlds_max:
            break
        # Rows whose best alternative is still within SEARCH_STOP_Z of the top move play more worlds.
        alternative = 1 + candidate_means(per_world[active, :, 1:], valid[active, 1:]).argmax(1)
        z = paired_z(per_world[active], alternative)
        active = active[np.abs(z) < SEARCH_STOP_Z]
        if len(active) == 0:
            break
    return candidates, valid, per_world


def search_tables_max(args) -> int:
    """Worlds one search round may fork: one branch for VecEnv rollouts,
    several played as one batch for ``--rollout-device gpu``."""
    return GPU_SEARCH_TABLES_MAX if getattr(args, "rollout_device", "cpu") == "gpu" else BRANCH_TABLES_MAX


def fork_worlds(venv: py7wonders.VecEnv, tables: np.ndarray, seats: np.ndarray, seeds: np.ndarray, args) -> py7wonders.VecEnv | list[py7wonders.VecEnv]:
    """``search_worlds``' branch of ``venv``: one world per (table, seat,
    seed), as one branch, or as several of at most ``BRANCH_TABLES_MAX``
    (VecEnv's limit) that GPU rollouts play together."""
    count = len(tables)
    assert count <= search_tables_max(args), "a search round forks too many worlds"
    tables, seats, seeds = tables.tolist(), seats.tolist(), seeds.tolist()
    branches = [
        venv.branch(tables[first : first + BRANCH_TABLES_MAX], seats[first : first + BRANCH_TABLES_MAX], seeds[first : first + BRANCH_TABLES_MAX], oracle=args.search_oracle, future=getattr(args, "search_future", False))
        for first in range(0, count, BRANCH_TABLES_MAX)
    ]
    return branches[0] if len(branches) == 1 else branches


# A row's search stops adding worlds once its best alternative and the top
# move differ at |z| >= 2, the tie probe's (x6a) bar for a decided call.
SEARCH_STOP_Z = 2.0


def continuation_of(seeds: np.ndarray, world: np.ndarray, players: int, count: int, per_table: bool) -> np.ndarray:
    """Which of ``count`` personas plays each seat [tables, players] of the
    worlds forked from ``seeds``: world ``w`` % ``count`` at every seat when
    ``per_table``, else a hash of (seed, seat), so a row's candidates meet
    the same opponents in a world (common random numbers)."""
    if per_table:
        return np.repeat((world % count)[:, None], players, 1)
    mixed = (seeds.astype(np.uint64)[:, None] * np.uint64(players) + np.arange(players, dtype=np.uint64)[None, :]) * np.uint64(0x9E3779B97F4A7C15)
    return ((mixed >> np.uint64(33)) % np.uint64(count)).astype(np.int64)


def robust_means(per_world: np.ndarray, valid: np.ndarray, count: int, sharpness: float) -> np.ndarray:
    """Per (row, candidate): the soft minimum, -log(mean(exp(-sharpness *
    m))) / sharpness, of its means ``m`` under each of ``count`` personas
    (world ``w`` plays persona ``w % count``); the plain mean as sharpness
    goes to 0, the worst persona's as it grows. -inf where invalid."""
    worlds = per_world.shape[1]
    # Invalid candidates' -inf would poison the exponentials; they are masked again below.
    means = np.stack([np.where(valid, candidate_means(per_world[:, j:worlds:count], valid), 0.0) for j in range(count)], 0)
    worst = means.min(0)  # shifts the exponent to at most 0
    soft = worst - np.log(np.mean(np.exp(-sharpness * (means - worst)), 0)) / sharpness
    return np.where(valid, soft, -np.inf)


def candidate_means(per_world: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per (row, candidate): the mean value over the worlds played; -inf for
    a candidate that does not exist."""
    played = np.sum(~np.isnan(per_world), axis=1)
    mean = np.nansum(per_world, axis=1) / np.maximum(played, 1)
    return np.where(valid, mean, -np.inf)


def paired_z(per_world: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Per row: the paired z-score of ``candidate`` minus the top move (column
    0) over the worlds the row played (the rest are NaN). The top move
    against itself scores 0; a constant nonzero difference is certain."""
    at = np.arange(len(per_world))
    diff = per_world[at, :, candidate] - per_world[:, :, 0]
    seen = np.sum(~np.isnan(diff), axis=1)
    assert (seen >= 2).all(), "a z-score needs at least two worlds"
    mean = np.nansum(diff, axis=1) / seen
    spread = np.sqrt(np.nansum((diff - mean[:, None]) ** 2, axis=1) / (seen - 1))
    return mean / np.maximum(spread / np.sqrt(seen), 1e-9)


def gumbel_search(model, venv: py7wonders.VecEnv, rows: Rows, seat_index: np.ndarray, args, rng) -> tuple[np.ndarray, ...]:
    """Gumbel AlphaZero's root search (Danihelka et al. 2022) over sampled worlds.

    Candidates are ``--candidates`` moves drawn without replacement by Gumbel
    top-k on the policy logits, each played on in ``--worlds`` shared worlds
    like ``search``. The row plays the candidate with the highest Gumbel +
    logit + sigma(q), and the network learns the improved policy
    softmax(logits + sigma(q)) over every legal move, where a move the search
    did not try takes the value head's estimate as its q. sigma(q) is
    ``--gumbel-scale`` * q; q is a rank score in [0, 1].

    Returns per row: the played move, its q minus the policy top move's
    (completed) q, the policy's top move, and the improved policy flattened
    like the row's actions.
    """
    players = venv.players
    logits, value = root_heads(model, rows)
    value = unshaped_value(model, venv, seat_index, value)
    counts = rows.counts.numpy()
    n, width = len(rows), int(counts.max())
    slots = np.arange(width)
    legal = slots[None, :] < counts[:, None]
    positions = np.minimum(rows.offsets.numpy()[:, None] + slots[None, :], len(logits) - 1)
    padded = np.where(legal, logits[positions], -np.inf)
    perturbed = padded + rng.gumbel(size=padded.shape)
    k = min(args.candidates, width)
    candidates = np.argsort(-perturbed, axis=1)[:, :k]
    valid = np.take_along_axis(legal, candidates, 1)

    total = np.zeros((n, k))
    visits = np.zeros((n, k))
    alive = valid.copy()
    rounds = max(1, math.ceil(math.log2(k))) if args.halving else 1
    worlds = max(1, args.worlds // rounds)
    for round_index in range(rounds):
        r, w, c = np.nonzero(np.broadcast_to(alive[:, None, :], (n, worlds, k)))
        # Candidates of a row share each round's worlds; rounds draw new ones.
        world_base = int(rng.integers(2**62))
        seats = seat_index[r] % players
        branch = venv.branch((seat_index[r] // players).tolist(), seats.tolist(), (world_base + r * worlds + w).tolist(), oracle=args.search_oracle)
        values = rollout_values(model, branch, seats, candidates[r, c], counts[r], args, rng=rng)
        np.add.at(total, (r, c), values)
        np.add.at(visits, (r, c), 1)
        if round_index + 1 < rounds:
            # Keep the better half of each row's survivors by Gumbel + logit + sigma(q).
            score = np.take_along_axis(perturbed, candidates, 1) + args.gumbel_scale * total / np.maximum(visits, 1)
            score = np.where(alive, score, -np.inf)
            keep = np.ceil(alive.sum(1) / 2).astype(int)
            rank = np.argsort(np.argsort(-score, axis=1), axis=1)
            alive = alive & (rank < keep[:, None])

    # Completed q: searched moves their mean rank score, the rest the value head's.
    q = np.repeat(value[:, None], width, axis=1)
    at = np.arange(n)[:, None]
    q_searched = total / np.maximum(visits, 1)
    q[at, candidates] = np.where(visits > 0, q_searched, q[at, candidates])
    improved = padded + args.gumbel_scale * q
    choice = np.where(alive, np.take_along_axis(perturbed + args.gumbel_scale * q, candidates, 1), -np.inf)
    best = candidates[np.arange(n), choice.argmax(1)]
    top = padded.argmax(1)
    gain = q[np.arange(n), best] - q[np.arange(n), top]

    improved = improved - improved.max(1, keepdims=True)
    policy = np.where(legal, np.exp(improved), 0.0)
    policy /= policy.sum(1, keepdims=True)
    flat = policy[legal].astype(np.float32)
    assert len(flat) == len(logits), "improved policy must cover every action exactly once"
    return best, gain, top, flat


class MctsTree:
    """Information sets of the searching seats, one tree per root row.

    Nodes are integers; roots are 0..n-1. An edge is the integer
    ``node * KEY_SPAN + action key``, so every world that reaches a node
    shares its statistics. Edges are kept sorted in numpy arrays, so a whole
    step's lookups are one ``searchsorted`` and a simulation's backup is one
    merge.
    """

    KEY_SPAN = 1 << 20  # above every action key (card id * 64 + ...)

    def __init__(self, root_values: np.ndarray):
        self.value = np.asarray(root_values, np.float64)  # value head's estimate where each node was expanded
        self.edges = np.zeros(0, np.int64)  # sorted, unique
        self.visits = np.zeros(0)
        self.total = np.zeros(0)  # summed value
        self.child = np.zeros(0, np.int64)  # node an edge leads to, -1 until expanded

    def find(self, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Index of each of ``edges`` in the arrays, and whether it is there."""
        at = np.minimum(np.searchsorted(self.edges, edges), max(len(self.edges) - 1, 0))
        if len(self.edges) == 0:
            return at, np.zeros(np.shape(edges), bool)
        return at, self.edges[at] == edges

    def children(self, edges: np.ndarray) -> np.ndarray:
        """The node each edge leads to, -1 where it leads out of the tree."""
        at, found = self.find(edges)
        return np.where(found, self.child[at] if len(self.child) else -1, -1)

    def backup(self, edges: np.ndarray, results: np.ndarray, leaf_edges: np.ndarray, leaf_values: np.ndarray) -> None:
        """Add one simulation: each of ``edges`` (unique) gains a visit and
        its row's result; each of ``leaf_edges`` gets a new child node valued
        ``leaf_values``. Leaf edges are among ``edges``."""
        merged = np.union1d(self.edges, edges)
        old = np.searchsorted(merged, self.edges)
        visits, total = np.zeros(len(merged)), np.zeros(len(merged))
        child = np.full(len(merged), -1, np.int64)
        visits[old], total[old], child[old] = self.visits, self.total, self.child
        at = np.searchsorted(merged, edges)
        assert len(np.unique(at)) == len(at), "an edge was backed up twice in one simulation"
        visits[at] += 1
        total[at] += results
        leaf_at = np.searchsorted(merged, leaf_edges)
        assert (child[leaf_at] < 0).all(), "a leaf edge was already expanded"
        child[leaf_at] = len(self.value) + np.arange(len(leaf_edges))
        self.value = np.concatenate([self.value, leaf_values])
        self.edges, self.visits, self.total, self.child = merged, visits, total, child

    def stats(self, nodes: np.ndarray, keys: np.ndarray, legal: np.ndarray) -> tuple[np.ndarray, ...]:
        """Edges [R, W], visits and q (the node's value where unvisited) for
        ``keys`` [R, W] of ``nodes`` [R]; zero visits where not ``legal``."""
        assert keys.max(initial=0) < self.KEY_SPAN, "an action key overflows the edge encoding"
        edges = nodes[:, None] * self.KEY_SPAN + keys
        visits = np.zeros(edges.shape)
        total = np.zeros(edges.shape)
        if len(self.edges):
            at, found = self.find(edges)
            found &= legal
            visits[found] = self.visits[at[found]]
            total[found] = self.total[at[found]]
        node_value = self.value[nodes][:, None]
        q = np.where(visits > 0, total / np.maximum(visits, 1), node_value)
        return edges, visits, q


def action_keys(rows: Rows) -> np.ndarray:
    """An integer per action that names the play across sampled worlds:
    card id, action type and Wonder stage. With canonical payments it is
    unique within a row."""
    features = rows.action_features
    kind = features[:, :4].float().argmax(1).numpy()
    stage = np.rint(features[:, 14].float().numpy() * 4).astype(np.int64)
    return rows.action_ids.numpy() * 64 + kind * 8 + stage


def mcts_search(model, venv: py7wonders.VecEnv, rows: Rows, seat_index: np.ndarray, args, rng) -> tuple[np.ndarray, ...]:
    """Information-set MCTS (Cowling et al. 2012) over the searching seat's
    own decisions, one tree per row.

    Each of ``--mcts`` simulations deals every row a fresh determinized
    world, then plays it on: the searching seat descends its tree by PUCT
    (priors from the policy in that world, keyed by ``action_keys`` so
    worlds share statistics), the other seats sample from the policy, and
    the first decision outside the tree is expanded and scored by the value
    head, or the game's result if it ends first. ``--mcts-opponents tuned``
    plays the other seats with the built-in agent instead, so only the
    searching seat is scored by the network. A simulation thus costs a
    couple of table steps instead of a rollout's ~18.

    Returns per row: the most visited move, its mean value minus the policy
    top move's, the policy's top move, and the visit share of every legal
    move flattened like the row's actions (the soft target).
    """
    assert not args.value_model, "--value-model scores cut rollouts, not IS-MCTS leaves"
    players = venv.players
    n = len(rows)
    tables, seats = seat_index // players, seat_index % players
    logits, value = root_heads(model, rows)
    value = unshaped_value(model, venv, seat_index, value)
    keys = action_keys(rows)
    counts = rows.counts.numpy()
    tree = MctsTree(value)
    hand_slots = acting_hand_slots(model)
    # With a built-in opponent model only the searching seats need the network.
    searcher_mask = None
    if args.mcts_opponents != "network":
        searcher_mask = np.zeros(n * players, bool)
        searcher_mask[np.arange(n) * players + seats] = True
    for _ in range(args.mcts):
        world_base = int(rng.integers(2**62))
        branch = venv.branch(tables.tolist(), seats.tolist(), (world_base + np.arange(n)).tolist(), oracle=args.search_oracle)
        node = np.arange(n)  # each row's node; -1 once it left the tree
        last_edge = np.full(n, -1, np.int64)  # the edge that brought each row to its node
        trail_rows: list[np.ndarray] = []
        trail_edges: list[np.ndarray] = []
        leaf_rows: list[np.ndarray] = []
        leaf_values: list[np.ndarray] = []
        result = np.full(n, np.nan)
        retired = np.zeros(n, bool)
        for t in range(ROLLOUT_STEPS_MAX):
            if not np.isnan(result).any():
                break
            step_rows, step_index = observe_rows(branch, searcher_mask, half=False, hand_slots=hand_slots)
            step_logits, step_value = root_heads(model, step_rows)
            choices = sample_segments(step_logits, step_rows, rng)
            row_of_seat = np.full(n * players, -1)
            row_of_seat[step_index] = np.arange(len(step_index))
            searcher_rows = row_of_seat[np.arange(n) * players + seats]
            if t == 0:
                assert (step_rows.counts.numpy()[searcher_rows] == counts).all(), "a determinized world changed the root's moves"
            active = np.nonzero(np.isnan(result) & (searcher_rows >= 0))[0]
            # The first decision outside the tree: expand it under the move
            # that led here, and score it by the value head.
            leaf = active[node[active] < 0]
            leaf_value = unshaped_value(model, branch, leaf * players + seats[leaf], step_value[searcher_rows[leaf]])
            leaf_rows.append(leaf)
            leaf_values.append(leaf_value)
            result[leaf] = leaf_value
            descend = active[node[active] >= 0]
            if len(descend):
                r = searcher_rows[descend]
                choice, edges = puct_choices(tree, node[descend], step_rows, r, action_keys(step_rows), step_logits, args.mcts_c)
                choices[r] = choice
                trail_rows.append(descend)
                trail_edges.append(edges)
                last_edge[descend] = edges
                node[descend] = tree.children(edges)
            if searcher_mask is None:
                full = np.full(n * players, -1, np.int32)
            else:
                full = np.frombuffer(branch.agent_choices(args.mcts_opponents), np.int32).copy()
            full[step_index] = choices
            done, rank_score, _ = step(branch, full)
            finished = done & np.isnan(result)
            result[finished] = rank_score[finished, seats[finished]]
            # Rows whose leaf was scored this step stop costing anything.
            branch.retire(np.nonzero(~np.isnan(result) & ~retired)[0].tolist())
            retired = ~np.isnan(result)
        assert not np.isnan(result).any(), f"simulations did not finish in {ROLLOUT_STEPS_MAX} steps"
        backed = np.concatenate(trail_rows) if trail_rows else np.zeros(0, np.int64)
        leaves = np.concatenate(leaf_rows)
        tree.backup(
            np.concatenate(trail_edges) if trail_edges else np.zeros(0, np.int64),
            result[backed],
            last_edge[leaves],
            np.concatenate(leaf_values),
        )
    return mcts_root_results(tree, rows, keys, logits)


def segment_slots(rows: Rows, index: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions [R, W] of rows ``index``'s actions in arrays of ``size``
    actions, clamped in range, and which of them are legal."""
    counts, offsets = rows.counts.numpy()[index], rows.offsets.numpy()[index]
    slots = np.arange(int(counts.max()))
    legal = slots[None, :] < counts[:, None]
    return np.minimum(offsets[:, None] + slots[None, :], size - 1), legal


def puct_choices(tree: MctsTree, nodes: np.ndarray, rows: Rows, index: np.ndarray, keys: np.ndarray, logits: np.ndarray, c: float):
    """The move PUCT picks for each of rows ``index`` at ``nodes``, as an
    index among the row's legal moves, and the edge it takes. An unvisited
    move takes the node's own value as its q."""
    positions, legal = segment_slots(rows, index, len(keys))
    edges, visits, q = tree.stats(nodes, keys[positions], legal)
    row_logits = np.where(legal, logits[positions], -np.inf)
    prior = np.exp(row_logits - row_logits.max(1, keepdims=True))
    prior /= prior.sum(1, keepdims=True)
    score = np.where(legal, q + c * prior * np.sqrt(visits.sum(1, keepdims=True) + 1) / (1 + visits), -np.inf)
    choice = score.argmax(1)
    return choice.astype(np.int32), edges[np.arange(len(nodes)), choice]


def sample_segments(logits: np.ndarray, rows: Rows, rng) -> np.ndarray:
    """One move per row sampled from the softmax of its logits (Gumbel-max)."""
    if len(rows) == 0:
        return np.zeros(0, np.int32)
    counts, offsets = rows.counts.numpy(), rows.offsets.numpy()
    slots = np.arange(int(counts.max()))
    legal = slots[None, :] < counts[:, None]
    positions = np.minimum(offsets[:, None] + slots[None, :], len(logits) - 1)
    padded = np.where(legal, logits[positions] + rng.gumbel(size=positions.shape), -np.inf)
    return padded.argmax(1).astype(np.int32)


def mcts_root_results(tree: MctsTree, rows: Rows, keys: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, ...]:
    """``mcts_search``'s returns from the root statistics."""
    n = len(rows)
    positions, legal = segment_slots(rows, np.arange(n), len(keys))
    _, visits, q = tree.stats(np.arange(n), keys[positions], legal)
    row_logits = np.where(legal, logits[positions], -np.inf)
    top = row_logits.argmax(1)
    # Ties in visits go to the policy's preference; illegal slots sort last.
    best = np.lexsort((-row_logits, -np.where(legal, visits, -1)), axis=1)[:, 0]
    at = np.arange(n)
    gain = q[at, best] - q[at, top]
    policy = np.zeros(len(keys), np.float32)
    policy[positions[legal]] = (visits / np.maximum(visits.sum(1, keepdims=True), 1))[legal]
    return best, gain, top, policy


def unshaped_value(model, venv: py7wonders.VecEnv, seat_index: np.ndarray, value: np.ndarray) -> np.ndarray:
    """The value head's estimate as a rank score, for search. A network
    trained with ``--shaping S`` learns the return rank - S * margin (the
    potential telescopes, see ``settle_games``), so its estimate at
    seats ``seat_index`` of ``venv`` gets that potential back. Without it, a
    search prefers moves that lose points now, since those raise the shaped
    value."""
    shaping = getattr(model, "value_shaping", 0.0)
    if shaping == 0.0:
        return value
    return value + shaping * margins(venv)[seat_index]


def root_heads(model, rows: Rows) -> tuple[np.ndarray, np.ndarray]:
    """The policy's logit for every action, flattened like the rows' actions
    [M], and the value head's estimate per row [N]."""
    with torch.no_grad():
        flat = flat_forward(model, rows)
        if flat is not None:
            return flat[0].double().cpu().numpy(), flat[1].double().cpu().numpy()
        logits = np.zeros(len(rows.action_ids), np.float64)
        value = np.zeros(len(rows), np.float64)
        counts, offsets = rows.counts.numpy(), rows.offsets.numpy()
        for index in width_groups(rows.counts, INFERENCE_SLOTS, None):
            row_logits, row_value, _ = model.heads(*rows.batch(index, device_of(model)))
            row_logits, row_value = row_logits.double().cpu().numpy(), row_value.double().cpu().numpy()
            at = index.numpy()
            slots = np.arange(row_logits.shape[1])
            valid = slots[None, :] < counts[at][:, None]
            logits[(offsets[at][:, None] + slots[None, :])[valid]] = row_logits[valid]
            value[at] = row_value
    return logits, value


def top_moves(model, rows: Rows, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The policy's ``k`` highest-scored moves per row, best first, and which exist."""
    candidates = np.zeros((len(rows), k), np.int64)
    valid = np.zeros((len(rows), k), bool)
    with torch.no_grad():
        for index in width_groups(rows.counts, INFERENCE_SLOTS, None):
            logits = model(*rows.batch(index, device_of(model)))[0]
            top = logits.topk(min(k, logits.shape[1]), dim=1)
            width = top.indices.shape[1]
            candidates[index.numpy(), :width] = top.indices.cpu().numpy()
            valid[index.numpy(), :width] = (top.values > action_net.MASKED_LOGIT / 2).cpu().numpy()
    return candidates, valid


def add_rollout_args(ap: argparse.ArgumentParser) -> None:
    """Rollout flags shared by the trainer's ``exit``, ``offline_exit`` and ``tie_probe``."""
    ap.add_argument(
        "--rollout",
        choices=["network", "tuned", "heuristic"],
        default="network",
        help="who plays the rollouts: the network greedy, or a built-in agent (all Rust, no encoding)",
    )
    ap.add_argument(
        "--rollout-depth",
        type=int,
        default=0,
        help="cut rollouts after this many steps and score them with the value head (0: play to the end)",
    )
    ap.add_argument(
        "--rollout-device",
        choices=["cpu", "gpu"],
        default="cpu",
        help="gpu: network rollouts to the end run on gpu_engine, on the network's device (cpu: VecEnv)",
    )
    ap.add_argument(
        "--value-model",
        help="value net (trainer value) that scores cut rollouts in place of the rollout network's value head",
    )
    ap.add_argument(
        "--rollout-sample",
        action="store_true",
        help="network rollouts sample each move from the policy instead of playing its top move",
    )
    # Greedy opponents play one future per world once the hands are dealt,
    # so a search can be sure of a game it then loses to people who play
    # otherwise: sampling them spreads each world over what they might do.
    ap.add_argument(
        "--rollout-opponent-temperature",
        type=float,
        default=0.0,
        help="network rollouts sample the other seats' moves at this softmax temperature; the searching seat stays greedy (0: greedy)",
    )
    ap.add_argument(
        "--mcts",
        type=int,
        default=0,
        help="search with IS-MCTS and this many simulations instead of candidate rollouts (0: off)",
    )
    # The policy is sharp (entropy ~0.24) and values are rank scores in
    # [0, 1], so AlphaZero's 1.25 lets the prior decide alone: the search
    # agreed with the policy on 99% of moves, against 94% at 0.1.
    ap.add_argument("--mcts-c", type=float, default=0.1, help="--mcts: PUCT exploration constant")
    ap.add_argument(
        "--mcts-opponents",
        choices=["network", "tuned", "heuristic"],
        default="network",
        help="--mcts: who plays the other seats in simulations: the policy, sampled, or a built-in agent (much cheaper)",
    )
    # The tie probe (x6a) found the policy's top two moves differ at |z| > 2
    # in 39% of its close calls but its pick right only half the time: a
    # gated search changes the move only where its worlds agree.
    ap.add_argument(
        "--search-z",
        type=float,
        default=0.0,
        help="rollout search keeps the policy's top move unless the best candidate beats it by this paired z-score (0: plain argmax)",
    )
    # The tie probe resolved calls with 256 worlds, a fixed 16 leaves most
    # undecided: spend extra worlds only on rows still close after each round.
    ap.add_argument(
        "--search-worlds-max",
        type=int,
        default=0,
        help="rollout search adds --worlds more worlds to each row whose best alternative is within |z| < 2 of the top move, up to this many (0: fixed --worlds)",
    )
    # A measurement, not a player: the search cheats by seeing hidden hands.
    ap.add_argument(
        "--search-oracle",
        action="store_true",
        help="search worlds keep the real hidden hands (only later deals are resampled)",
    )


def rollout_values(
    model,
    branch: py7wonders.VecEnv | list[py7wonders.VecEnv],
    seats: np.ndarray,
    forced: np.ndarray,
    counts: np.ndarray,
    args,
    successor: np.ndarray | None = None,
    rng=None,
    personas: list | None = None,
    continuation: np.ndarray | None = None,
    target: np.ndarray | None = None,
    rival: bool = False,
    spite: float = 1.0,
) -> np.ndarray:
    """Play every branch table on from its root: table ``i``'s root seat
    ``seats[i]`` first plays move ``forced[i]`` (it had ``counts[i]`` moves),
    then ``--rollout`` plays every seat. Returns the root's rank score.
    ``branch`` may be a list of branches, played as one batch of tables in
    order, only with ``--rollout-device gpu``.

    With ``--rollout-opponent-temperature`` the other seats sample
    ``model``'s moves with ``rng`` while the roots stay greedy.
    ``personas`` instead play the other seats, seat ``s`` of table ``i``
    persona ``continuation[i, s]`` (``search``'s continuation strategies).
    ``target`` [tables], when given, names the seat whose negated rank
    score is returned in place of the root's (``search``'s spoiler), less
    ``1 - spite`` x the root's own, or with ``rival``, 1 / 1/2 / 0 as the
    root finished ahead of, level with or behind it.

    With ``--rollout-depth D``, a table still playing after ``D`` steps is
    instead scored by the network's value head (or ``--value-model``) for
    the root seat, at the first step from then on where the root acts. Both
    predict the same rank score, so both kinds of value average together.

    ``successor`` [tables, D], NaN on entry, receives the root's observation
    at the first step after its move where it acts (where a depth-1 search
    cuts); rows stay NaN where the game ended first.
    """
    if getattr(args, "rollout_device", "cpu") == "gpu":
        # Callers that build their own namespaces (bench, value net) have no flag: CPU.
        assert args.rollout == "network", "GPU rollouts are network rollouts"
        assert args.rollout_depth == 0 and not args.value_model, "GPU rollouts play to the end"
        assert not args.rollout_sample, "GPU rollouts keep the roots greedy"
        assert successor is None and target is None, "GPU rollouts value the root"
        from . import gpu_rollout

        branches = branch if isinstance(branch, list) else [branch]
        temperature = args.rollout_opponent_temperature
        own = getattr(args, "rollout_self", None)
        # search_arena's --rollout-bury and --soft-margin, set on the searcher's own args only.
        bury, soft = getattr(args, "rollout_bury_model", None), getattr(args, "soft_margin", 0.0)
        if getattr(args, "inner_candidates", 0) > 0:
            assert own is None, "a nested search plays the searcher's own network"
            assert bury is None and soft == 0, "a nested search scores plain rollouts"
            return nested_rollout_values(model, branches, seats, forced, counts, args, rng, personas, continuation)
        return gpu_rollout.rollout_values(model, branches, seats, forced, counts, personas, continuation, temperature, rng, own, bury=bury, soft=soft)
    assert not isinstance(branch, list), "only GPU rollouts play several branches as one"
    assert getattr(args, "rollout_self", None) is None, "only GPU rollouts play another network at the root"
    assert args.rollout_depth > 0 or not args.value_model, "--value-model scores cut rollouts: pass --rollout-depth"
    assert successor is None or args.rollout == "network", "successors are observed by network rollouts"
    temperature = args.rollout_opponent_temperature
    assert temperature >= 0, "a temperature is not negative"
    if temperature > 0:
        assert args.rollout == "network", "sampled opponents are network rollouts"
        assert not args.rollout_sample, "--rollout-sample already samples every seat"
        assert rng is not None, "sampled opponents need a generator"
    players = branch.players
    tables = branch.num_envs
    if personas is not None:
        assert temperature == 0, "personas carry their own temperatures"
        assert args.rollout == "network", "rollouts with personas are network rollouts"
        assert args.rollout_depth == 0, "rollouts with personas play to the end"
        assert not args.rollout_sample, "rollouts with personas keep the roots greedy"
        assert successor is None, "rollouts with personas record no successors"
        assert rng is not None, "personas sample with a generator"
        assert continuation is not None and continuation.shape == (tables, players), "one persona per seat of each table"
    assert not rival or target is not None, "a rival plays against a target seat"
    assert 0 <= spite <= 1, "spite weighs the target's rank against the root's"
    assert spite == 1 or (target is not None and not rival), "spite blends a spoiler's two aims"
    if target is not None:
        assert target.shape == (tables,), "one target seat per table"
        assert ((0 <= target) & (target < players)).all(), "a target is a seat"
        assert (target != seats).all(), "a spoiler does not target itself"
        # A cut rollout is valued by the root's head, which predicts the root's rank, not the target's.
        assert args.rollout_depth == 0, "a spoiler's rollouts play to the end"
    roots = np.arange(tables) * players + seats
    on_roots = np.zeros(tables * players, bool)
    on_roots[roots] = True
    nothing = np.zeros(tables * players, bool)
    value = np.full(tables, np.nan, np.float32)
    for t in range(ROLLOUT_STEPS_MAX):
        if not np.isnan(value).any():
            break
        cut = 0 < args.rollout_depth <= t
        if temperature > 0 or personas is not None:
            networks = [model] if personas is None else [model, *(network for p in personas for network in p.networks())]
            slots = max(acting_hand_slots(network) for network in networks)
            rows, seat_index = observe_rows(branch, None, half=False, hand_slots=slots)
            choices = np.full(tables * players, -1, np.int32)
            row_value = torch.zeros(len(seat_index))  # read only at root rows
            mine = np.nonzero(on_roots[seat_index])[0]
            theirs = np.nonzero(~on_roots[seat_index])[0]
            if len(mine) > 0:
                choice, row_value[mine] = greedy_act(model, rows.select(torch.from_numpy(mine)))
                choices[seat_index[mine]] = choice.numpy()
            if len(theirs) > 0 and personas is not None:
                which = continuation.reshape(-1)[seat_index[theirs]]
                choices[seat_index[theirs]] = persona_moves(personas, which, rows.select(torch.from_numpy(theirs)), rng)
            elif len(theirs) > 0:
                choices[seat_index[theirs]] = sampled_act(model, rows.select(torch.from_numpy(theirs)), temperature, rng)
        elif args.rollout == "network":
            rows, seat_index = observe_rows(branch, None, half=False, hand_slots=acting_hand_slots(model))
            choices = np.full(tables * players, -1, np.int32)
            if args.rollout_sample:
                choice, _, row_value = policy_act(model, rows, sample=True)
            else:
                choice, row_value = greedy_act(model, rows)
            choices[seat_index] = choice.numpy()
        else:
            # A built-in agent needs no encoding: only the roots, to check them
            # on the first step and to value them once the rollout is cut.
            encode = on_roots if t == 0 or cut else nothing
            rows, seat_index = observe_rows(branch, encode, half=False, hand_slots=acting_hand_slots(model))
            choices = np.frombuffer(branch.agent_choices(args.rollout), np.int32).copy()
            row_value = policy_act(model, rows, sample=False)[2] if cut else None
        row_of_seat = np.full(tables * players, -1)
        row_of_seat[seat_index] = np.arange(len(seat_index))
        root_row = row_of_seat[roots]
        if t == 0:
            assert (root_row >= 0).all(), "a root seat does not act in its own world"
            assert (rows.counts.numpy()[root_row] == counts).all(), "a determinized world changed the root's moves"
            choices[roots] = forced
        elif successor is not None:
            take = np.isnan(successor[:, 0]) & np.isnan(value) & (root_row >= 0)
            successor[take] = rows.obs.numpy()[root_row[take]]
        if cut:
            valued = np.isnan(value) & (root_row >= 0)
            if args.value_model:
                value[valued] = value_net.estimate(args.value_model, rows.obs[root_row[valued]], device_of(model))
            else:
                value[valued] = unshaped_value(model, branch, roots[valued], row_value.numpy()[root_row[valued]])
        done, rank_score, _ = step(branch, choices)
        finished = done & np.isnan(value)
        if target is None:
            value[finished] = rank_score[finished, seats[finished]]
        elif rival:
            ahead = rank_score[finished, seats[finished]] - rank_score[finished, target[finished]]
            value[finished] = 0.5 * (1 + np.sign(ahead))
        else:
            own = rank_score[finished, seats[finished]]
            value[finished] = (1 - spite) * own - spite * rank_score[finished, target[finished]]
    assert not np.isnan(value).any(), f"rollouts did not finish in {ROLLOUT_STEPS_MAX} steps"
    return value


def nested_rollout_values(
    model, branches: list, seats: np.ndarray, forced: np.ndarray, counts: np.ndarray, args, rng, personas: list, continuation: np.ndarray
) -> np.ndarray:
    """``rollout_values`` for a two-ply search (``--inner-candidates``):
    in each world the root plays ``forced``, then its next move is itself
    searched (top ``--inner-candidates`` moves x ``--inner-worlds`` worlds,
    gated by ``--search-z``), from the root's own view of that world, and
    the network plays the root's moves after it. ``personas`` play the
    other seats throughout. Returns the roots' rank scores [tables]."""
    assert personas is not None, "a nested search plays persona opponents"
    assert continuation is not None and len(continuation) == len(seats), "one persona per seat of each table"
    values = []
    first = 0
    for branch in branches:
        part = slice(first, first + branch.num_envs)
        values.append(nested_branch_values(model, branch, seats[part], forced[part], counts[part], args, rng, personas, continuation[part]))
        first += branch.num_envs
    assert first == len(seats), "one root seat per table"
    return np.concatenate(values)


def nested_branch_values(
    model, branch: py7wonders.VecEnv, seats: np.ndarray, forced: np.ndarray, counts: np.ndarray, args, rng, personas: list, continuation: np.ndarray
) -> np.ndarray:
    """``nested_rollout_values`` on one branch. The branch steps on the CPU
    until each table's root acts again (a seat may sit a step out); those
    tables are searched, copied exactly for the rest of the game on the
    GPU, and retired here."""
    players = branch.players
    tables = branch.num_envs
    roots = np.arange(tables) * players + seats
    networks = [model, *(network for persona in personas for network in persona.networks())]
    slots = max(acting_hand_slots(network) for network in networks)
    inner = argparse.Namespace(**{**vars(args), "candidates": args.inner_candidates, "worlds": args.inner_worlds, "search_worlds_max": 0, "inner_candidates": 0})
    value = np.full(tables, np.nan, np.float32)
    for t in range(ROLLOUT_STEPS_MAX):
        if not np.isnan(value).any():
            break
        rows, seat_index = observe_rows(branch, None, half=False, hand_slots=slots)
        row_of_seat = np.full(tables * players, -1)
        row_of_seat[seat_index] = np.arange(len(seat_index))
        root_row = row_of_seat[roots]
        if t == 0:
            assert (root_row >= 0).all(), "a root seat does not act in its own world"
            assert (rows.counts.numpy()[root_row] == counts).all(), "a determinized world changed the root's moves"
        else:
            ready = np.nonzero(np.isnan(value) & (root_row >= 0))[0]
            if len(ready) > 0:
                value[ready] = searched_values(model, branch, ready, seats, rows.select(torch.from_numpy(root_row[ready])), inner, rng, personas, continuation)
                branch.retire(ready.tolist())
                continue  # observe again: the retired tables no longer act
        choices = np.full(tables * players, -1, np.int32)
        theirs = np.nonzero(~np.isin(seat_index, roots))[0]
        if len(theirs) > 0:
            which = continuation.reshape(-1)[seat_index[theirs]]
            choices[seat_index[theirs]] = persona_moves(personas, which, rows.select(torch.from_numpy(theirs)), rng)
        if t == 0:
            choices[roots] = forced
        done, rank_score, _ = step(branch, choices)
        finished = done & np.isnan(value)
        value[finished] = rank_score[finished, seats[finished]]
    assert not np.isnan(value).any(), f"nested rollouts did not finish in {ROLLOUT_STEPS_MAX} steps"
    return value


def searched_values(model, branch: py7wonders.VecEnv, ready: np.ndarray, seats: np.ndarray, rows: Rows, inner, rng, personas: list, continuation: np.ndarray) -> np.ndarray:
    """The root's rank score at tables ``ready`` of ``branch`` (rows: their
    roots' rows), its move searched with ``inner``, then played out on the
    GPU by the network, the personas in the other seats."""
    from . import gpu_rollout

    players = branch.players
    choice = np.empty(len(ready), np.int64)
    chunk = GPU_SEARCH_TABLES_MAX // (inner.candidates * inner.worlds)
    for first in range(0, len(ready), chunk):
        part = np.arange(first, min(first + chunk, len(ready)))
        seat_index = ready[part] * players + seats[ready[part]]
        choice[part] = search(model, branch, rows.select(torch.from_numpy(part)), seat_index, inner, rng, personas=personas)[0]
    # An exact copy of each world: its real hands and later deals.
    copies = branch.branch(ready.tolist(), seats[ready].tolist(), [0] * len(ready), oracle=True, future=True)
    counts = rows.counts.numpy()
    return gpu_rollout.rollout_values(model, [copies], seats[ready], choice, counts, personas, continuation[ready], 0.0, rng)


def persona_moves(personas: list, which: np.ndarray, rows: Rows, rng) -> np.ndarray:
    """A move per row, row ``i`` played by ``personas[which[i]]``."""
    moves = np.empty(len(which), np.int64)
    for index in np.unique(which):
        at = np.nonzero(which == index)[0]
        moves[at] = personas[index].act(rows.select(torch.from_numpy(at)), rng)
    return moves


def acting_hand_slots(model) -> int:
    """Hand rows to fetch where ``model`` only acts: never the oracle block."""
    return min(action_net.hand_slots(model), action_net.HAND_SEATS)


# ---- Evaluation ---------------------------------------------------------------


def run_strength(args, model: ActionScoringNet) -> float:
    """The quick arena strength that picks a run's ``best.pt``."""
    if args.leaders != "off" or args.additional_wonders or args.edifice:
        return expansion_strength(model, args.eval_opponent, args.leaders, args.additional_wonders, args.edifice)
    return arena_strength(model, "quick" if args.wonder_sides == "day" else "quick-random")


# Tables per player count of the check below: 3p and 7p, as the quick suites.
EXPANSION_EVAL_TABLES = 1024


def expansion_strength(model: ActionScoringNet, opponent: str, leaders: str, additional_wonders: bool, edifice: bool = False) -> float:
    """Greedy strength at tables dealt with an expansion or the additional
    wonders, where the suites have none: the arena's held-out deals, with the
    network ``opponent`` in every other seat (50 = parity)."""
    from . import personas, search_arena  # they import this module

    candidate = copy.deepcopy(model).eval()
    other = copy.deepcopy(champion(opponent)).to(device_of(model))
    field = search_arena.Field([personas.Persona(other)], [0], [opponent])
    greedy = argparse.Namespace(candidates=1, wonder_sides="random", leaders=leaders, additional_wonders=additional_wonders, edifice=edifice, seat_additional=False, tables=EXPANSION_EVAL_TABLES, quiet=True)
    rng = np.random.default_rng(0)
    ranks = [search_arena.play(greedy, candidate, field, players, rng).rank.mean() for players in (3, 7)]
    return 100 * float(np.mean(ranks))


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
