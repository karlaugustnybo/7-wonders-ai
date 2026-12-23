"""Start and stop molab training runs from a queue file in the Hugging Face repo.

Driving the notebook through a browser is slow and error-prone, so the notebook
starts this worker once and then gets out of the way. Every ``--poll-s``
seconds it downloads ``queue.txt`` from the HF repo and acts on it:

    # comment
    NAME REF MODE ARGS...     start run NAME: trainer MODE at git REF with ARGS
    stop NAME                 stop run NAME (SIGTERM; hub_sync uploads once more)

An argument ``hf:PATH`` is downloaded from the repo and replaced by its local
path, e.g. ``--init hf:champion-2e1/best.pt``. Each run gets its own git
worktree at REF, so later commits never change a running trainer's code, and
its own ``hub_sync`` mirror to ``<repo>/NAME/``. A run starts once: a name that
already has a run directory here, or a folder in the repo from an earlier
server, is skipped. At most ``--slots`` runs train at once; the rest wait in
queue order. An entry with an argument ``hf:RUN/...`` naming another queued
run waits until RUN has exited cleanly, so a recipe's stages can be queued
together; if RUN fails, its dependents are never started. Events go to
``queue/worker.log`` in the repo, with a health line (sandbox memory, load,
each run's resident memory) every ``HEALTH_S`` seconds. No run starts while
the sandbox uses more than ``START_MEMORY_SHARE_MAX`` of its memory: molab
reclaims the whole sandbox, every run with it, when memory runs out.

    python -m py7wonders_ml.molab_queue --repo USER/7-wonders-checkpoints
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

REPO = Path(__file__).resolve().parents[2]
QUEUE_FILE = "queue.txt"
WORKER_LOG = "queue/worker.log"


@dataclass(frozen=True)
class Entry:
    name: str
    ref: str
    mode: str
    args: tuple[str, ...]


SLOTS_DEFAULT = 4  # molab's CPU allotment; one trainer per core
HEALTH_S = 300  # seconds between memory and load lines in the worker log
START_MEMORY_SHARE_MAX = 0.6  # no new run while the sandbox uses more of its memory
# molab's sandbox ("4 CPU · 32 GiB"). Its cgroup shows no limit and
# /proc/meminfo shows the host's 160 GB, so the real limit is this constant.
SANDBOX_MEMORY_BYTES_MAX = 32 * 2**30


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    assert os.environ.get("HF_TOKEN"), "HF_TOKEN is required: runs must leave the machine"
    assert args.slots >= 1
    api = HfApi()
    args.runs.mkdir(parents=True, exist_ok=True)
    log_path = args.runs / "worker.log"
    live: dict[str, subprocess.Popen] = {}
    stopped: set[str] = set()
    failed: set[str] = set()
    refused: set[str] = set()  # entries never started because a dependency failed
    last_error: str | None = None
    health_next = 0.0
    memory_held = False
    deadline = time.monotonic() + args.hours * 3600
    log(api, args, log_path, f"worker up at {git('log', '-1', '--format=%h %s')}, slots={args.slots}")
    # Bounded on purpose: molab ends every session after 12 hours anyway.
    while time.monotonic() < deadline:
        for name in [n for n, p in live.items() if p.poll() is not None]:
            status = live.pop(name).returncode
            log(api, args, log_path, f"{name} exited with {status}")
            if status != 0:
                failed.add(name)
                # hub_sync uploads the log itself, unless it is what failed.
                upload_log(api, args, name)
        try:
            starts, stops = parse_queue(fetch_queue(args.repo))
            hub_runs = {f.split("/", 1)[0] for f in api.list_repo_files(args.repo) if "/" in f}
        except Exception as error:  # noqa: BLE001 - a network failure or bad line is retried next poll
            if repr(error) != last_error:
                log(api, args, log_path, f"queue read failed, retrying every poll: {error!r}")
                last_error = repr(error)
            time.sleep(args.poll_s)
            continue
        last_error = None
        for name in stops - stopped:
            if name in live:
                # hub_sync leads its own session: the trainer stops, the final upload runs.
                os.killpg(live[name].pid, signal.SIGTERM)
                log(api, args, log_path, f"{name} stopping")
            stopped.add(name)
        pending = [e for e in starts if not (args.runs / e.name).exists() and e.name not in hub_runs]
        ready, blocked = schedule(pending, set(live), failed)
        for entry in blocked:
            if entry.name not in refused:
                refused.add(entry.name)
                log(api, args, log_path, f"{entry.name} not started: it reads a run that failed ({', '.join(sorted(dependencies(entry) & failed))})")
        if time.monotonic() >= health_next:
            health_next = time.monotonic() + HEALTH_S
            log(api, args, log_path, health(live))
        free = max(0, args.slots - len(live))
        if ready[:free] and memory_share() > START_MEMORY_SHARE_MAX:
            # Two sessions died within minutes of a run starting beside label
            # runs; a start waits for room rather than risking every run.
            if not memory_held:
                log(api, args, log_path, f"start held: memory {memory_share():.0%} used; {health(live)}")
            memory_held = True
            free = 0
        else:
            memory_held = False
        for entry in ready[:free]:
            try:
                live[entry.name] = start(api, args, entry)
                log(api, args, log_path, f"{entry.name} started: {entry.ref} {entry.mode} {' '.join(entry.args)}")
            except Exception as error:  # noqa: BLE001 - a bad entry must not stop the queue
                fail(api, args, entry, error)
                log(api, args, log_path, f"{entry.name} failed to start: {error}")
        time.sleep(args.poll_s)
    log(api, args, log_path, f"worker stopping after {args.hours} h; {len(live)} runs keep going")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="py7wonders_ml.molab_queue")
    parser.add_argument("--repo", required=True, help="Hugging Face repo holding queue.txt and the runs")
    parser.add_argument("--runs", type=Path, default=Path.home() / "runs", help="local run directories")
    parser.add_argument("--worktrees", type=Path, default=Path.home() / "worktrees", help="one checkout per run")
    # molab allots 4 cores but os.cpu_count() reports the host's 20, and 15
    # runs at once each trained ~14x slower; so the default is fixed.
    parser.add_argument("--slots", type=int, default=SLOTS_DEFAULT, help="runs training at once")
    parser.add_argument("--poll-s", type=float, default=60.0, help="seconds between queue reads")
    parser.add_argument("--hours", type=float, default=12.0, help="worker lifetime")
    return parser.parse_args(argv)


def fetch_queue(repo: str) -> str:
    with tempfile.TemporaryDirectory() as scratch:
        try:
            path = hf_hub_download(repo, QUEUE_FILE, local_dir=scratch, force_download=True)
        except EntryNotFoundError:
            return ""
        return Path(path).read_text()


def parse_queue(text: str) -> tuple[list[Entry], set[str]]:
    """Start entries in file order, and the names to stop. Malformed lines raise."""
    starts: list[Entry] = []
    stops: set[str] = set()
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if words[0] == "stop":
            assert len(words) == 2, f"queue line {number}: stop takes one run name"
            stops.add(words[1])
            continue
        assert len(words) >= 3, f"queue line {number}: expected NAME REF MODE ARGS..."
        name, ref, mode, *rest = words
        assert "/" not in name and name != "stop", f"queue line {number}: bad run name {name!r}"
        # The mode is not checked here: it belongs to the trainer at REF, which
        # may be newer than this worker, and rejects a bad one into train.log.
        starts.append(Entry(name, ref, mode, tuple(rest)))
    return starts, stops


def dependencies(entry: Entry) -> set[str]:
    """The runs whose files an entry reads: the folder of each ``hf:`` path,
    also inside an argument that names several (``mix:``)."""
    return set(re.findall(r"hf:([^/\s]+)/", " ".join(entry.args)))


def schedule(pending: list[Entry], live: set[str], failed: set[str]) -> tuple[list[Entry], list[Entry]]:
    """Pending entries that may start now, in queue order, and those that
    never will because a run they read failed. An entry waits while a run
    it reads is still training here or still waiting in the queue."""
    waiting = live | {e.name for e in pending}
    ready, blocked = [], []
    for entry in pending:
        needs = dependencies(entry)
        if needs & failed:
            blocked.append(entry)
        elif not needs & waiting:
            ready.append(entry)
    return ready, blocked


def start(api: HfApi, args: argparse.Namespace, entry: Entry) -> subprocess.Popen:
    run_dir = args.runs / entry.name
    run_dir.mkdir(parents=True)
    source = args.worktrees / entry.name
    git("fetch", "origin", entry.ref)
    git("worktree", "add", "--detach", "--force", str(source), "FETCH_HEAD")
    commit = git("log", "-1", "--format=%h %s", cwd=source)
    # Installs this ref's engine into the run's own directory, first on its
    # PYTHONPATH, so runs at other refs never swap it out from under this one.
    # A cache hit takes seconds (see molab_build).
    engine = source / ".engine"
    subprocess.run(
        [sys.executable, "-m", "py7wonders_ml.molab_build", "--repo", args.repo, "--target", str(engine)],
        cwd=source / "python",
        check=True,
        capture_output=True,
        text=True,
    )
    downloads = args.runs.parent / "init"
    trainer_args = [
        hf_hub_download(args.repo, a.removeprefix("hf:"), local_dir=downloads) if a.startswith("hf:") else a
        for a in entry.args
    ]
    trainer = [sys.executable, "-m", "py7wonders_ml.trainer", entry.mode, "--out", str(run_dir), *trainer_args]
    (run_dir / "command.txt").write_text(f"commit: {commit}\n{' '.join(trainer[1:])}\n")
    command = [sys.executable, "-m", "py7wonders_ml.hub_sync", "--repo", args.repo, "--dir", str(run_dir), "--", *trainer]
    with open(run_dir / "train.log", "w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=source / "python",
            # One CPU thread per run so parallel runs do not oversubscribe the
            # cores; the network's work happens on the GPU.
            env={
                **os.environ,
                # The engine alone is not enough: py7wonders_ml must also come
                # from this ref, and on molab the cwd is not on sys.path.
                "PYTHONPATH": os.pathsep.join([str(engine), str(source / "python")]),
                "PY7W_RESOURCE_LIMITS": "off",
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "1",
            },
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    # The notebook's logs cell marks a run "running" by this file, as for runs it starts itself.
    (run_dir / "trainer.pid").write_text(str(process.pid))
    return process


def fail(api: HfApi, args: argparse.Namespace, entry: Entry, error: Exception) -> None:
    """Leave the failure in the run's folder so it is visible from HF and never retried."""
    run_dir = args.runs / entry.name
    run_dir.mkdir(parents=True, exist_ok=True)
    detail = getattr(error, "stderr", None) or ""
    (run_dir / "train.log").write_text(f"failed to start: {error!r}\n{detail}\n")
    upload_log(api, args, entry.name)


def upload_log(api: HfApi, args: argparse.Namespace, name: str) -> None:
    try:
        api.upload_file(path_or_fileobj=str(args.runs / name / "train.log"), path_in_repo=f"{name}/train.log", repo_id=args.repo)
    except Exception as upload_error:  # noqa: BLE001 - the worker log still records it
        print(f"log upload failed: {upload_error!r}", file=sys.stderr, flush=True)


def log(api: HfApi, args: argparse.Namespace, log_path: Path, message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} {message}"
    print(line, flush=True)
    with open(log_path, "a") as f:
        f.write(line + "\n")
    try:
        api.upload_file(path_or_fileobj=str(log_path), path_in_repo=WORKER_LOG, repo_id=args.repo)
    except Exception as error:  # noqa: BLE001 - the local log keeps the line
        print(f"worker log upload failed: {error!r}", file=sys.stderr, flush=True)


def memory_bytes() -> tuple[int, int] | None:
    """(used, limit) of the sandbox: its cgroup when it has a limit, else the
    machine, with the limit capped at ``SANDBOX_MEMORY_BYTES_MAX``. None where
    neither is readable (not Linux)."""
    cgroup = Path("/sys/fs/cgroup")
    # cgroup v2 names, then v1's; a v1 "no limit" is a huge number, not "max".
    for used_file, limit_file in (("memory.current", "memory.max"), ("memory/memory.usage_in_bytes", "memory/memory.limit_in_bytes")):
        try:
            limit = (cgroup / limit_file).read_text().strip()
            if limit != "max" and int(limit) < 2**50:
                return int((cgroup / used_file).read_text()), min(int(limit), SANDBOX_MEMORY_BYTES_MAX)
        except (OSError, ValueError):
            continue
    try:
        fields = {
            line.split(":")[0]: int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
        }
    except OSError:
        return None
    return fields["MemTotal"] - fields["MemAvailable"], min(fields["MemTotal"], SANDBOX_MEMORY_BYTES_MAX)


def memory_share() -> float:
    usage = memory_bytes()
    return 0.0 if usage is None else usage[0] / usage[1]


def health(live: dict[str, subprocess.Popen]) -> str:
    """One line: sandbox memory, load, and each run's resident memory (its
    process group, since every run leads its own session)."""
    usage = memory_bytes()
    memory = "memory ?" if usage is None else f"memory {usage[0] / 2**30:.1f}/{usage[1] / 2**30:.1f} GB"
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    groups = {p.pid: name for name, p in live.items()}
    rss: dict[str, int] = dict.fromkeys(live, 0)
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            # Fields after the parenthesised command: state ppid pgrp ...; rss is field 24 (pages).
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue  # the process ended while we read
        name = groups.get(int(fields[2]))
        if name is not None:
            rss[name] += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
    runs = " ".join(f"{name}={size / 2**30:.1f}G" for name, size in rss.items())
    return f"health: {memory}, load {load:.1f}; {runs}"


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
