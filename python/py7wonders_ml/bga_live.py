"""Per-seat outcomes of finished live Board Game Arena tables.

``bga_watch`` (run by the user, never from here) saves every live table it
follows as ``tables/<id>.json.gz`` and rewrites the file after each fetch, so
the folder changes while it is read. This reader only reads: it keeps
finished base-game tables (``complete``, no expansions), skips a file that
does not parse or lacks its final scores, and reports how many it kept, so
two reads of a growing folder say which games each saw.

Per seat it gives ``persona_archive.BGA_COLUMNS``: the final score
breakdown, wonder stages (``wonderBuild`` notifications) and discards.
Discards are hidden at a real table, so they are counted as the 18 turns
less the cards built and the stages: Babylon's seventh card and
Halikarnassos' build from the discard pile each shift that by one.

    cd python && uv run python -m py7wonders_ml.bga_live summary ../data/bga-live --players 3

``styles`` turns BGA seats into style weights for ``trainer --styles-from``
(``style_bank``), so the style network's seats lean the way people do.

    cd python && uv run python -m py7wonders_ml.bga_live styles --bga ../data/bga-top-players \
        --live ../data/bga-live --players 3,4,5,6,7 --out ../runs/bga-styles.npy

Player names never leave this module: seats are numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import bga_own, bga_watch

TURNS = 18  # six turns in each of three ages
# Final score breakdown keys per BGA_COLUMNS measure (conflict holds victories and defeats).
BREAKDOWN_KEYS = {
    "civilian": ("civilian",),
    "military": ("conflict",),
    "treasury": ("treasure",),
    "science": ("science",),
    "commercial": ("commerce", "guild"),
    "wonder": ("wonder",),
}


# A seat this many standard deviations above its player count's mean in a
# category gets the full style weight on it (trainer.STYLE_WEIGHT_MAX).
STYLE_FULL_SD = 2.0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.bga_live")
    commands = ap.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary", help="mean measures of the finished live tables")
    summary.add_argument("folder", help="bga_watch's output folder, holding tables/")
    summary.add_argument("--players", type=int, required=True)
    summary.add_argument("--elo-min", type=int, default=0, help="keep tables whose every player is rated at least this")
    styles = commands.add_parser("styles", help="style weights from BGA seats, for trainer --styles-from")
    styles.add_argument("--bga", help="folder holding <date>/7wonders_<players>.csv")
    styles.add_argument("--live", help="bga_watch's output folder, holding tables/")
    styles.add_argument("--players", default="3,4,5,6,7", help="comma-separated player counts")
    styles.add_argument("--elo-min", type=int, default=0, help="live tables whose every player is rated at least this")
    styles.add_argument("--out", required=True, help="the bank, a .npy of float32 [seats, len(STYLE_TERMS)]")
    args = ap.parse_args(argv)
    from .persona_archive import BGA_COLUMNS, load_bga

    if args.command == "summary":
        seats, report = load_seats(Path(args.folder), args.players, args.elo_min)
        print(report)
        if len(seats):
            print("  " + "  ".join(f"{name} {seats[:, j].mean():.1f}" for j, name in enumerate(BGA_COLUMNS)))
        return
    assert args.bga or args.live, "styles needs --bga, --live or both"
    banks = []
    for players in [int(p) for p in args.players.split(",")]:
        parts = [load_bga(Path(args.bga), players)] if args.bga else []
        if args.live:
            live, report = load_seats(Path(args.live), players, args.elo_min)
            print(report)
            parts.append(live)
        seats = np.concatenate(parts)
        banks.append(style_bank(seats, list(BGA_COLUMNS)))
        print(f"{players}p: {len(seats)} seats", flush=True)
    bank = np.concatenate(banks)
    np.save(args.out, bank)
    from .action_net import STYLE_TERMS

    weighed = (bank > 0).mean(0)
    print(f"{len(bank)} styles -> {args.out}; share weighing each term: " + "  ".join(f"{t} {w:.2f}" for t, w in zip(STYLE_TERMS, weighed)))


def style_bank(seats: np.ndarray, columns: list[str]) -> np.ndarray:
    """Per seat [N, len(STYLE_TERMS)] float32: a weight on each category the
    seat scored above its player count's mean, rising to STYLE_WEIGHT_MAX at
    STYLE_FULL_SD standard deviations, and 0 on the rest and on the margin.
    ``seats`` is one player count's measures in ``columns`` order."""
    from .action_net import STYLE_TERMS
    from .trainer import STYLE_WEIGHT_MAX

    assert len(seats) >= 2, "a spread needs at least two seats"
    categories = list(STYLE_TERMS[:-1])
    points = seats[:, [columns.index(name) for name in categories]]
    lean = (points - points.mean(0)) / np.maximum(points.std(0), 1e-9)
    weight = np.clip(lean / STYLE_FULL_SD, 0.0, 1.0) * STYLE_WEIGHT_MAX
    bank = np.concatenate([weight, np.zeros((len(seats), 1))], 1).astype(np.float32)
    assert bank.shape == (len(seats), len(STYLE_TERMS)), "one weight per style term"
    return bank


def load_seats(folder: Path, players: int, elo_min: int = 0) -> tuple[np.ndarray, str]:
    """Every seat of every finished base-game table at ``players`` [N,
    len(BGA_COLUMNS)], and a line saying what was read and skipped."""
    from .persona_archive import BGA_COLUMNS  # it imports this module

    assert set(BREAKDOWN_KEYS) | {"stages", "discards"} == set(BGA_COLUMNS), "a BGA measure has no live source"
    paths = bga_watch.record_paths(folder / "tables")
    assert paths, f"no tables/*{bga_watch.RECORD_SUFFIX} under {folder}"
    rows: list[list[float]] = []
    counts = {"read": 0, "unreadable": 0, "own": 0, "unfinished": 0, "other": 0, "kept": 0}
    own = bga_own.load()
    for path in paths:
        counts["read"] += 1
        try:
            record = bga_watch.read_record(path)
        except (OSError, EOFError, ValueError):
            counts["unreadable"] += 1  # mid-rewrite or removed since the listing
            continue
        if own.holds(record):
            counts["own"] += 1  # the user's own play is partly the AI's
            continue
        if not base_game(record) or len(record["table"]["players"]) != players:
            counts["other"] += 1
            continue
        if not all(rated(player, elo_min) for player in player_list(record)):
            counts["other"] += 1
            continue
        table = table_rows(record, BGA_COLUMNS)
        if table is None:
            counts["unfinished"] += 1
            continue
        rows.extend(table)
        counts["kept"] += 1
    report = f"BGA live {players}p: {len(rows)} seats from " + ", ".join(f"{value} {key}" for key, value in counts.items())
    return np.array(rows, dtype=np.float64).reshape(-1, len(BGA_COLUMNS)), report


def base_game(record: dict) -> bool:
    labels = record.get("labels") or {}
    return bool(record.get("complete")) and bool(labels.get("base_game")) and not labels.get("expansions")


def player_list(record: dict) -> list[dict]:
    players = record["table"]["players"]
    return list(players.values()) if isinstance(players, dict) else list(players)


def rated(player: dict, elo_min: int) -> bool:
    elo = player.get("elo")
    return isinstance(elo, int) and elo >= elo_min


def table_rows(record: dict, columns: dict) -> list[list[float]] | None:
    """Each seat's measures in ``columns`` order, or None without final scores."""
    notes = [note for packet in record["packets"] for note in packet["data"]]
    scores = [note["args"] for note in notes if note["type"] == "updateScore" and note["args"].get("showTable")]
    if not scores:
        return None
    final = scores[-1]["playerScores"]
    ids = [str(player["id"]) for player in player_list(record)]
    if set(final) != set(ids):
        return None
    built = dict.fromkeys(ids, 0)
    stages = dict.fromkeys(ids, 0)
    for note in notes:
        if note["type"] == "cardsPlayed":
            cards = note["args"]["cards"]
            for card in cards.values() if isinstance(cards, dict) else cards:
                owner = str(card.get("locationArg"))
                if card.get("location") == "tableau" and owner in built:
                    built[owner] += 1
        elif note["type"] == "wonderBuild" and str(note["args"].get("player_id")) in stages:
            stages[str(note["args"]["player_id"])] += 1
    rows = []
    for seat in ids:
        breakdown = final[seat]["scoreBreakdown"]
        measured = {name: float(sum(breakdown.get(key, 0) for key in keys)) for name, keys in BREAKDOWN_KEYS.items()}
        measured["stages"] = float(stages[seat])
        measured["discards"] = float(max(0, TURNS - built[seat] - stages[seat]))
        rows.append([measured[name] for name in columns])
    return rows


if __name__ == "__main__":
    main()
