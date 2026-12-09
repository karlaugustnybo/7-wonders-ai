"""Per-seat outcomes of finished live Board Game Arena tables.

``bga_watch`` (run by the user, never from here) saves every live table it
follows as ``tables/<id>.json`` and rewrites the file after each fetch, so
the folder changes while it is read. This reader only reads: it keeps
finished base-game tables (``complete``, no expansions), skips a file that
does not parse or lacks its final scores, and reports how many it kept, so
two reads of a growing folder say which games each saw.

Per seat it gives ``persona_archive.BGA_COLUMNS``: the final score
breakdown, wonder stages (``wonderBuild`` notifications) and discards.
Discards are hidden at a real table, so they are counted as the 18 turns
less the cards built and the stages: Babylon's seventh card and
Halikarnassos' build from the discard pile each shift that by one.

    cd python && uv run python -m py7wonders_ml.bga_live ../data/bga-live --players 3

Player names never leave this module: seats are numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.bga_live")
    ap.add_argument("folder", help="bga_watch's output folder, holding tables/")
    ap.add_argument("--players", type=int, required=True)
    ap.add_argument("--elo-min", type=int, default=0, help="keep tables whose every player is rated at least this")
    args = ap.parse_args(argv)
    seats, report = load_seats(Path(args.folder), args.players, args.elo_min)
    print(report)
    if len(seats):
        from .persona_archive import BGA_COLUMNS

        print("  " + "  ".join(f"{name} {seats[:, j].mean():.1f}" for j, name in enumerate(BGA_COLUMNS)))


def load_seats(folder: Path, players: int, elo_min: int = 0) -> tuple[np.ndarray, str]:
    """Every seat of every finished base-game table at ``players`` [N,
    len(BGA_COLUMNS)], and a line saying what was read and skipped."""
    from .persona_archive import BGA_COLUMNS  # it imports this module

    assert set(BREAKDOWN_KEYS) | {"stages", "discards"} == set(BGA_COLUMNS), "a BGA measure has no live source"
    paths = sorted((folder / "tables").glob("*.json"))
    assert paths, f"no tables/*.json under {folder}"
    rows: list[list[float]] = []
    counts = {"read": 0, "unreadable": 0, "unfinished": 0, "other": 0, "kept": 0}
    for path in paths:
        counts["read"] += 1
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            counts["unreadable"] += 1  # mid-rewrite or removed since the listing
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
