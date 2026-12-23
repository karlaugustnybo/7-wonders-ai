"""BGA datasets: which split a table belongs to, forever, and which tables a
dataset version holds.

    cd python && uv run python -m py7wonders_ml.split build \\
        --snapshot ../data/bga-snapshots/2026-12-18 --name base-v1

The bucket depends only on the table id (docs/roadmap.md, "The test set is
sealed"), so converter fixes and new games never move a table between
splits. A dataset version takes, within each split, the first eligible
tables in hash order up to an exact count, and freezes that list with the
converter commit. Eligible tables past the count stay in their split as a
reserve.

The guard: ``tables`` refuses the test split unless the caller passes
``final_test=True``, which only a phase's final evaluation does (and logs
in ``docs/test-ledger.md``). Building a dataset converts test tables to
decide eligibility, but reports only their count, never why one fails:
converter debugging happens on train.

Snapshot folders, manifests and datasets stay local (``/data/bga-*/`` is
gitignored), because they hold table ids.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
from pathlib import Path

SALT = "7w-split-v1:"
BUCKETS = 100
TRAIN_BUCKET_END = 80  # buckets [0, 80) are train
VAL_BUCKET_END = 90  # [80, 90) are validation, [90, 100) test
SPLITS = ("train", "val", "test")
# Games per split for each variant's first dataset (docs/roadmap.md,
# "Each dataset has a round size after filtering").
COUNTS = {"base": {"train": 10_000, "val": 1_000, "test": 1_000}, "leaders": {"train": 1_400, "val": 180, "test": 160},
    "additional-wonders": {"train": 1_150, "val": 130, "test": 120}, "leaders-all": {"train": 3_450, "val": 420, "test": 380},
    "edifice": {"train": 3_600, "val": 420, "test": 0}}  # 0: that split stays unread, for a later version to freeze
# The tables a dataset's variant takes, by their own (`variant`): those the
# engine can replay, so can check. Leaders has too few to split by deck.
# "additional-wonders" is the base game with BGA's additional boards dealt.
REPLAYABLE = {
    "base": ("base",),
    "leaders": ("leaders", "leaders-expert"),
    # Leaders with any boards but Edifice's: a superset of "leaders".
    "leaders-all": tuple(f"{boards}{deck}" for boards in ("", "force-new-wonders+", "additional-wonders+", "additional-wonders+force-new-wonders+") for deck in ("leaders", "leaders-expert")),
    "additional-wonders": ("additional-wonders", "additional-wonders+force-new-wonders"),
    # Edifice deals the additional boards too, and Ur.
    "edifice": ("edifice", "edifice+force-new-wonders"),
}
# Files whose changes can change which tables convert; a dataset records
# the commit and refuses to build from uncommitted changes to them.
CONVERTER_PATHS = ("python/py7wonders_ml/bga_games.py", "python/py7wonders_ml/bga_leaders.py", "python/py7wonders_ml/bga_own.py", "crates")
REPO = Path(__file__).resolve().parents[2]


class SealedSplit(Exception):
    """Raised when code outside a final evaluation asks for test tables."""


def bucket(table_id: int | str) -> int:
    return int(digest(table_id), 16) % BUCKETS


def split_of(table_id: int | str) -> str:
    index = bucket(table_id)
    if index < TRAIN_BUCKET_END:
        return "train"
    if index < VAL_BUCKET_END:
        return "val"
    return "test"


def digest(table_id: int | str) -> str:
    """The table's hash. Its bucket picks the split; the whole hash orders
    the tables within one."""
    return hashlib.sha256(f"{SALT}{table_id}".encode()).hexdigest()


def select(eligible: list[str], count: int) -> tuple[list[str], list[str]]:
    """The first ``count`` of one split's eligible table ids in hash order,
    and the reserve after them. Raises ValueError when there are too few."""
    ordered = sorted(set(eligible), key=digest)
    if len(ordered) < count:
        raise ValueError(f"{len(ordered)} eligible tables, {count} needed")
    chosen, reserve = ordered[:count], ordered[count:]
    assert len(chosen) == count
    return chosen, reserve


def tables(dataset: dict, split: str, final_test: bool = False) -> list[str]:
    """A dataset's table ids for one split. Test only for a final evaluation."""
    if split not in SPLITS:
        raise ValueError(f"no split {split!r}")
    if split == "test" and not final_test:
        raise SealedSplit("the test split is sealed: only a phase's final evaluation reads it (--final-test)")
    return list(dataset["splits"][split])


def load(path: str | Path) -> dict:
    dataset = json.loads(Path(path).read_text())
    for split in SPLITS:
        assert len(dataset["splits"][split]) == dataset["counts"][split], f"{path}: {split} does not hold its count"
    return dataset


def variant(record: dict) -> str:
    """``base`` or the table's expansions joined by ``+`` (BGA's options)."""
    from . import bga_watch

    labels = record.get("labels") or bga_watch.labels(record["table"]["options"])
    return "+".join(sorted(labels["expansions"])) or "base"


def eligibility(record: dict, own) -> str:
    """``eligible``, or why a complete table of a replayable variant is not.
    A table is eligible when it is complete, is not the user's own, is not
    hotseat, and replays in the engine to BGA's final scores."""
    from . import bga_games

    games = converter(variant(record))
    if own.holds(record):
        return "the user's own"
    try:
        games.replay(games.convert(record))
    except bga_games.Skip as error:
        return f"skipped: {error}"
    except ValueError:
        return "no game fits"
    return "eligible"


def converter(kind: str):
    """The module that converts and replays tables of variant ``kind``."""
    from . import bga_games, bga_leaders

    return bga_leaders if "leaders" in kind else bga_games


def replayer(game: dict):
    """The module that replays ``game``, a converted one: a Leaders game
    says which deck it dealt."""
    return converter("leaders" if "expert" in game else "base")


def converter_commit() -> str:
    """HEAD, refusing uncommitted changes to the converter or the engine."""
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *CONVERTER_PATHS], cwd=REPO, capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        raise SystemExit(f"commit the converter first; uncommitted:\n{dirty}")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def assert_converter_matches(dataset: dict) -> None:
    """Refuse to read a dataset when the converter has changed since it was
    frozen: the same tables might then convert differently. A converter fix
    makes a new dataset version instead."""
    head = converter_commit()
    changed = subprocess.run(["git", "diff", "--name-only", dataset["converter_commit"], head, "--", *CONVERTER_PATHS], cwd=REPO, capture_output=True, text=True, check=True).stdout
    if changed.strip():
        raise SystemExit(f"the converter changed since {dataset['name']} was frozen; build a new version:\n{changed}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Freeze a BGA dataset version from a snapshot.")
    sub = ap.add_subparsers(dest="command", required=True)
    build_ap = sub.add_parser("build", help="write the snapshot's manifest and a dataset version")
    build_ap.add_argument("--snapshot", required=True, help="a snapshot folder holding tables/")
    build_ap.add_argument("--name", required=True, help="the dataset version, e.g. base-v1")
    build_ap.add_argument("--variant", default="base", choices=list(REPLAYABLE))
    build_ap.add_argument("--out", help="the folder to write the dataset to (default: the snapshot)")
    args = ap.parse_args(argv)
    build(Path(args.snapshot), args.name, args.variant, Path(args.out or args.snapshot))


def build(snapshot: Path, name: str, chosen_variant: str, folder: Path) -> None:
    from . import bga_own, bga_watch
    from .resources import apply_limits

    apply_limits()
    commit = converter_commit()
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: a dataset version is frozen once")
    own = bga_own.load()
    files: dict[str, str] = {}
    complete = collections.Counter()  # (variant, split) -> complete tables
    reasons = collections.Counter()  # train-only failure reasons
    eligible: dict[str, list[str]] = {split: [] for split in SPLITS}
    counts = COUNTS[chosen_variant]
    paths = bga_watch.record_paths(snapshot / "tables")
    for number, path in enumerate(paths):
        raw = path.read_bytes()
        files[path.name] = hashlib.sha256(raw).hexdigest()
        record = bga_watch.read_record(path)
        if not record.get("complete"):
            continue
        table = str(record["table"]["id"])
        split = split_of(table)
        kind = variant(record)
        complete[(kind, split)] += 1
        if kind not in REPLAYABLE[chosen_variant] or counts[split] == 0:
            continue
        reason = eligibility(record, own)
        if reason == "eligible":
            eligible[split].append(table)
        elif split == "train":
            reasons[reason] += 1
        if number % 2000 == 0:
            print(f"split: {number} of {len(paths)} records", flush=True)
    dataset = {"name": name, "variant": chosen_variant, "snapshot": snapshot.name, "converter_commit": commit, "counts": counts, "splits": {}, "reserve": {}}
    for split in SPLITS:
        dataset["splits"][split], dataset["reserve"][split] = select(eligible[split], counts[split])
    manifest = {
        "snapshot": snapshot.name,
        "converter_commit": commit,
        "records": len(paths),
        "complete": {f"{kind}/{split}": n for (kind, split), n in sorted(complete.items())},
        "eligible": {chosen_variant: {split: len(eligible[split]) for split in SPLITS}},
        "train_failures": dict(reasons.most_common()),
        "files_sha256": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    out.write_text(json.dumps(dataset) + "\n")
    print(f"split: {len(paths)} records; eligible {chosen_variant} " + " / ".join(f"{split} {len(eligible[split])}" for split in SPLITS), flush=True)
    for split in (split for split in SPLITS if counts[split] > 0):
        replayable = sum(n for (kind, s), n in complete.items() if kind in REPLAYABLE[chosen_variant] and s == split)
        print(f"split: {split} replays {len(eligible[split])} of {replayable} complete ({len(eligible[split]) / max(replayable, 1):.1%})", flush=True)
    for reason, n in reasons.most_common():
        print(f"split: train {n:5d}  {reason}", flush=True)
    print(f"split: wrote {out} ({' / '.join(str(counts[s]) for s in SPLITS)}) and {folder / 'manifest.json'} at {commit[:10]}", flush=True)


if __name__ == "__main__":
    main()
