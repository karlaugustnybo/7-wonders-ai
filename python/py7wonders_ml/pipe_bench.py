"""A/B throughput of the training pipeline in one molab run (trainer ``pipe-bench``).

molab's GPU and cores are shared with other runs, so absolute rates drift
from run to run. ``pipe-bench`` alternates legs at a base commit and at this
checkout inside one run and reports each leg's rate, so the ratios compare
like with like:

    trainer pipe-bench --out DIR --base SHA --seconds 300 --rounds 2 \\
        --leg base --leg new --leg new:--threads,4 -- selfplay ARGS...

A leg is ``SOURCE[:EXTRA]``: SOURCE is ``base`` or ``new`` and EXTRA are
trainer arguments appended to the shared ones, comma-separated because a
queue line splits on spaces. Each round runs every leg once, in order.

``selfplay`` legs report trained rows (and games) per second over the
iterations after the first ``WARMUP_ITERATIONS``, read from the trainer's
own per-iteration lines, and are stopped before the final arena eval.
``label`` legs run for ``--seconds`` and report labelled positions per
second from their closing line. Every child line is copied to the log, and
the rates go to ``bench.json``. With ``--profile`` each leg runs under
cProfile and its most expensive functions follow its output.
"""

from __future__ import annotations

import argparse
import json
import os
import pstats
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2]
WARMUP_ITERATIONS = 2  # the first iterations load models and warm the GPU
STARTUP_SECONDS_MAX = 900  # model downloads and the base engine's install
ITERATION_LINE = re.compile(r"^\[\s*(\d+)\]\s+(\d+)s\s+games=(\d+).*?\brows=(\d+)")
LABEL_DONE_LINE = re.compile(r"^done; (\d+) labelled, (\d+) games")
LEGS_MAX = 8
PROFILE_LINES = 30
# Runs the trainer under cProfile and writes the profile however the leg
# ends: SIGTERM (how a selfplay leg is stopped) becomes SystemExit, so the
# finally block runs. argv: PROFILE_PATH MODE ARGS...
PROFILE_SNIPPET = """
import cProfile, signal, sys
from py7wonders_ml import trainer
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
profiler = cProfile.Profile()
try:
    profiler.runcall(trainer.main, sys.argv[2:])
finally:
    profiler.dump_stats(sys.argv[1])
"""
ROUNDS_MAX = 6


@dataclass(frozen=True)
class Leg:
    source: str  # "base" or "new"
    extra: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.source + ("" if not self.extra else " " + " ".join(self.extra))


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    # hub_sync stops a run with SIGTERM; exiting through Python runs the
    # finally blocks that stop the running leg and remove the base worktree.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="pipe-bench-"))
    base = (
        checkout_base(args.base, scratch / "base")
        if any(leg.source == "base" for leg in args.legs)
        else None
    )
    results: list[dict] = []
    try:
        measure(args, base, scratch, out, results)
    finally:
        if base is not None:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(base)],
                cwd=SOURCE,
                check=False,
            )
    print("pipe-bench summary (mean over rounds):", flush=True)
    for leg in args.legs:
        mine = [r for r in results if r["leg"] == leg.name]
        rate = {
            key: sum(r[key] for r in mine) / len(mine)
            for key in mine[0]
            if key not in ("round", "leg")
        }
        print(f"  {leg.name}: {format_rate(rate)}", flush=True)


def measure(
    args: argparse.Namespace,
    base: Path | None,
    scratch: Path,
    out: Path,
    results: list[dict],
) -> None:
    for round_index in range(args.rounds):
        for leg_index, leg in enumerate(args.legs):
            root = base if leg.source == "base" else SOURCE
            leg_out = scratch / f"leg-{round_index}-{leg_index}"
            rate = run_leg(root, leg, args.trainer, leg_out, args.seconds, args.profile)
            results.append({"round": round_index, "leg": leg.name, **rate})
            print(
                f"pipe-bench: round {round_index} {leg.name}: {format_rate(rate)}",
                flush=True,
            )
            (out / "bench.json").write_text(
                json.dumps(
                    {"base": args.base, "trainer": args.trainer, "results": results},
                    indent=1,
                )
            )


def parse_args(argv: list[str]) -> argparse.Namespace:
    assert "--" in argv, "pipe-bench: the trainer's mode and arguments follow --"
    split = argv.index("--")
    parser = argparse.ArgumentParser(prog="trainer pipe-bench")
    parser.add_argument("--out", required=True)
    parser.add_argument("--base", required=True, help="commit the base legs run at")
    parser.add_argument(
        "--seconds", type=float, default=300.0, help="measured seconds per leg"
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--profile", action="store_true", help="run each leg under cProfile"
    )
    parser.add_argument(
        "--leg",
        action="append",
        required=True,
        help="SOURCE[:EXTRA,ARGS], SOURCE base or new",
    )
    args = parser.parse_args(argv[:split])
    args.trainer = argv[split + 1 :]
    assert args.trainer[:1] in (["selfplay"], ["label"]), (
        "pipe-bench measures selfplay or label"
    )
    assert "--minutes" not in args.trainer, "pipe-bench sets each leg's --minutes"
    assert 0 < args.seconds <= 1800, "a leg runs at most 30 minutes"
    assert 1 <= args.rounds <= ROUNDS_MAX, f"1 to {ROUNDS_MAX} rounds"
    assert len(args.leg) <= LEGS_MAX, f"at most {LEGS_MAX} legs"
    args.legs = [parse_leg(text) for text in args.leg]
    return args


def parse_leg(text: str) -> Leg:
    source, _, extra = text.partition(":")
    assert source in ("base", "new"), f"leg {text}: the source is base or new"
    return Leg(source, tuple(a for a in extra.split(",") if a))


def checkout_base(commit: str, root: Path) -> Path:
    """A worktree at ``commit`` with its own engine in ``.engine``, as the queue builds a run's."""
    subprocess.run(
        ["git", "worktree", "add", "--detach", "--force", str(root), commit],
        cwd=SOURCE,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "py7wonders_ml.molab_build",
            "--repo",
            "Hourglass4566/7-wonders-checkpoints",
            "--target",
            str(root / ".engine"),
        ],
        cwd=root / "python",
        env={**os.environ, "PYTHONPATH": str(root / "python")},
        check=True,
    )
    return root


def run_leg(
    root: Path, leg: Leg, trainer: list[str], out: Path, seconds: float, profile: bool
) -> dict:
    mode = trainer[0]
    # A selfplay leg is stopped from here once it has run long enough, so
    # its own budget only has to outlast that; a label leg ends itself.
    minutes = seconds / 60 if mode == "label" else 10 * seconds / 60
    profile_path = out.with_suffix(".prof")
    entry = (
        ["-c", PROFILE_SNIPPET, str(profile_path)]
        if profile
        else ["-m", "py7wonders_ml.trainer"]
    )
    command = [
        sys.executable,
        *entry,
        mode,
        "--out",
        str(out),
        *trainer[1:],
        *leg.extra,
        "--minutes",
        f"{minutes:.2f}",
    ]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root / ".engine"), str(root / "python")]),
    }
    if root == SOURCE:
        env["PYTHONPATH"] = os.environ.get("PYTHONPATH", str(root / "python"))
    profiled = " (profiled)" if profile else ""
    print(
        f"pipe-bench: {leg.name}{profiled}: {' '.join(command[1 + len(entry) :])}",
        flush=True,
    )
    process = subprocess.Popen(
        command,
        cwd=root / "python",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    lines: queue.Queue[str | None] = queue.Queue()
    threading.Thread(target=pump, args=(process, lines), daemon=True).start()
    iterations: list[
        tuple[int, int, int, int]
    ] = []  # (iteration, seconds, games, rows)
    try:
        labelled = read_leg(process, lines, leg, seconds, iterations)
    finally:
        # A leg in its own session outlives this process unless stopped here.
        if process.poll() is None:
            stop(process)
    returncode = process.wait(timeout=60)
    if profile:
        print(f"pipe-bench: {leg.name}: profile by own time", flush=True)
        pstats.Stats(str(profile_path)).sort_stats("tottime").print_stats(PROFILE_LINES)
        sys.stdout.flush()
    if mode == "label":
        assert labelled is not None, (
            f"leg {leg.name} exited ({returncode}) without its done line"
        )
        return {"labelled_per_s": labelled / seconds}
    return iteration_rates(leg, iterations)


def read_leg(
    process: subprocess.Popen,
    lines: queue.Queue,
    leg: Leg,
    seconds: float,
    iterations: list[tuple[int, int, int, int]],
) -> int | None:
    """Echo a leg's output until it ends or has run ``seconds`` of
    iterations, collecting its iteration lines; returns label's count."""
    deadline = time.monotonic() + seconds + STARTUP_SECONDS_MAX
    labelled = None
    while True:
        try:
            line = lines.get(timeout=max(1.0, deadline - time.monotonic()))
        except queue.Empty:
            line = ""
        if line is None:
            break
        if time.monotonic() > deadline:
            stop(process)
            raise RuntimeError(f"leg {leg.name} ran past its deadline")
        print(f"  | {line}", end="", flush=True)
        match = ITERATION_LINE.match(line)
        if match:
            iterations.append(tuple(int(g) for g in match.groups()))
            if iterations[-1][1] - iterations[0][1] >= seconds:
                stop(process)
                break
        match = LABEL_DONE_LINE.match(line)
        if match:
            labelled = int(match.group(1))
    return labelled


def pump(process: subprocess.Popen, lines: queue.Queue) -> None:
    for line in process.stdout:
        lines.put(line)
    lines.put(None)


def stop(process: subprocess.Popen) -> None:
    os.killpg(process.pid, signal.SIGTERM)


def iteration_rates(leg: Leg, iterations: list[tuple[int, int, int, int]]) -> dict:
    timed = iterations[WARMUP_ITERATIONS:]
    assert len(timed) >= 2, (
        f"leg {leg.name}: too few iterations to time ({len(iterations)})"
    )
    seconds = timed[-1][1] - timed[0][1]
    assert seconds > 0, f"leg {leg.name}: iterations took no measurable time"
    # Each line's time is when it ended, so the first timed line only starts the clock.
    rows = sum(rows for _, _, _, rows in timed[1:])
    games = sum(games for _, _, games, _ in timed[1:])
    return {
        "rows_per_s": rows / seconds,
        "games_per_s": games / seconds,
        "iterations": len(timed) - 1,
        "seconds": seconds,
    }


def format_rate(rate: dict) -> str:
    return "  ".join(f"{key}={value:.1f}" for key, value in rate.items())
