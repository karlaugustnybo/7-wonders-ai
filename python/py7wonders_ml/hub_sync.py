"""Run a trainer and mirror its run directory to a Hugging Face model repo.

molab deletes every file a program writes when its server stops, so a run's
checkpoints only survive if they leave the machine while training goes on.
This wrapper starts the trainer as its child and, every ``--interval-s``
seconds, uploads the run directory to ``<repo>/<run name>/`` if a file changed.
It uploads once more after the trainer exits, including after a SIGTERM from
the notebook's Stop button, then exits with the trainer's status.

    python -m py7wonders_ml.hub_sync --repo USER/7-wonders-checkpoints \
        --dir ~/runs/NAME -- python -m py7wonders_ml.trainer imitate --out ~/runs/NAME

The token comes from ``HF_TOKEN``, which ``huggingface_hub`` reads itself.
A failed upload is logged and retried on the next tick; the trainer is never
stopped because the network failed. The last upload has no next tick, so it is
tried up to ``FINAL_UPLOADS_MAX`` times: what it carries exists nowhere else.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

# Only finished files: action_net.save writes "*.pt.partial" and renames it.
# "*.npz" are search-arena results per table, for paired comparisons.
# JSON: persona_archive saves archive.json and personas/*.json.
# "*.json.gz" carries the games a judge writes beside its results (synthetic_val);
# without them val_rating cannot read the run.
SYNCED_PATTERNS = ["*.pt", "*.npz", "*.json", "*/*.json", "*.json.gz", "train.log", "command.txt"]

FINAL_UPLOADS_MAX = 10
FINAL_RETRY_S = 60.0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    assert args.command, "pass the trainer command after --"
    assert args.interval_s > 0
    api = HfApi()
    # The Stop button sends SIGTERM to the whole process group. The trainer takes
    # it and exits; this process survives it so the final upload happens. A no-op
    # handler, not SIG_IGN: an ignored signal stays ignored in the child.
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
    trainer = subprocess.Popen(args.command)
    synced: dict[str, float] = {}
    while True:
        try:
            status = trainer.wait(timeout=args.interval_s)
        except subprocess.TimeoutExpired:
            synced = upload_changed(api, args, synced)
            continue
        upload_last(api, args, synced)
        return status


def upload_last(api: HfApi, args: argparse.Namespace, synced: dict[str, float]) -> None:
    for attempt in range(FINAL_UPLOADS_MAX):
        if attempt > 0:
            time.sleep(FINAL_RETRY_S)
        # Taken first: this process's own messages go to train.log.
        last = snapshot(args.dir)
        if upload_changed(api, args, synced) == last:
            return
    print(f"[hub_sync] gave up: the last files of {args.dir} are only on this machine", file=sys.stderr, flush=True)


def upload_changed(
    api: HfApi, args: argparse.Namespace, synced: dict[str, float]
) -> dict[str, float]:
    """Upload the run directory if any synced file changed; return what is now synced."""
    current = snapshot(args.dir)
    if current == synced:
        return synced
    try:
        api.upload_folder(
            repo_id=args.repo,
            repo_type="model",
            folder_path=args.dir,
            path_in_repo=args.dir.name,
            allow_patterns=SYNCED_PATTERNS,
            commit_message=f"{args.dir.name}: sync",
        )
    except Exception as error:  # noqa: BLE001 - any network/hub failure is retried
        print(
            f"[hub_sync] upload failed, will retry: {error!r}",
            file=sys.stderr,
            flush=True,
        )
        return synced
    print(
        f"[hub_sync] uploaded {sorted(current)} to {args.repo}/{args.dir.name}",
        flush=True,
    )
    return current


def snapshot(directory: Path) -> dict[str, float]:
    return {
        path.name: path.stat().st_mtime
        for pattern in SYNCED_PATTERNS
        for path in directory.glob(pattern)
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.hub_sync")
    ap.add_argument(
        "--repo",
        required=True,
        help="Hugging Face model repo, e.g. USER/7-wonders-checkpoints",
    )
    ap.add_argument(
        "--dir",
        required=True,
        type=Path,
        help="run directory; its name is the folder in the repo",
    )
    # Every upload is a commit, and HF rate-limits commits per repo (HTTP 429,
    # then an hour's wait inside the client). Four runs at 2 minutes plus the
    # queue worker's log hit it; 10 minutes keeps 8 runs at ~50 commits an hour.
    ap.add_argument(
        "--interval-s", type=float, default=600.0, help="seconds between change checks"
    )
    ap.add_argument(
        "command", nargs=argparse.REMAINDER, help="-- then the trainer command"
    )
    args = ap.parse_args(argv)
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    return args


if __name__ == "__main__":
    sys.exit(main())
