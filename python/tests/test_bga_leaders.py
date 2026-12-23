"""BGA Leaders tables in the engine (``bga_leaders``).

    cd python && uv run python -m pytest tests/test_bga_leaders.py
"""

import collections
from pathlib import Path

import pytest

from py7wonders_ml import bga_leaders, bga_own, bga_watch, split
from py7wonders_ml.bga_leaders import BOARDS, LEADERS, engine_order

TABLES = Path(__file__).parents[2] / "data" / "bga-snapshots" / "2026-12-18" / "tables"
BABYLON_NIGHT = BOARDS[bga_leaders.bga_games.BGA_BABYLON_NIGHT]
SOLOMON = bga_leaders.SOLOMON


def turn(*seats):
    return {"type": "turn", "plays": [{"seat": seat, "kind": "discard"} for seat in seats]}


def power(seat, kind="entomb", leader=0):
    return {"type": "leader_power", "plays": [{"seat": seat, "kind": kind, "leader": leader}]}


def pile(seat):
    return {"type": "discard_build", "seat": seat, "card": 0}


def test_every_bga_leader_and_board_is_one_of_the_engines():
    assert sorted(LEADERS) == list(range(1, 50)) and len(set(LEADERS.values())) == 49
    assert len(set(BOARDS.values())) == len(BOARDS) == 22


def test_an_ages_end_resolves_in_the_engines_order():
    wonders = [BABYLON_NIGHT, 0, 1, 2]
    whole, lone, following = turn(0, 1, 2, 3), turn(0), {"type": "recruit", "plays": []}
    assert engine_order([whole, lone, pile(1), power(2), following], wonders) == [whole, power(2), pile(1), lone, following]
    # A lone turn of a seat without Babylon is no extra turn: it stays put.
    other = turn(1)
    assert engine_order([whole, other, pile(1)], wonders) == [whole, other, pile(1)]


def test_powers_of_two_seats_are_one_step_and_of_one_seat_two():
    both = engine_order([turn(0, 1, 2), power(2), power(1)], [0, 1, 2])
    assert [play["seat"] for play in both[1]["plays"]] == [1, 2]
    assert len(engine_order([turn(0, 1, 2), power(1), power(1)], [0, 1, 2])) == 3


def test_solomon_builds_from_the_pile_before_halikarnassos():
    recruit = {"type": "recruit", "plays": [{"seat": 2, "kind": "recruit", "leader": SOLOMON}]}
    assert engine_order([recruit, pile(1), pile(2)], [0, 1, 2]) == [recruit, pile(2), pile(1)]
    assert engine_order([recruit, pile(2), pile(1)], [0, 1, 2]) == [recruit, pile(2), pile(1)]


@pytest.mark.skipif(not TABLES.is_dir(), reason="no recorded tables here")
def test_real_tables_replay_to_bgas_final_scores():
    own, outcomes, recruited = bga_own.load(), collections.Counter(), set()
    for path in bga_watch.record_paths(TABLES):
        record = bga_watch.read_record(path)
        if not record.get("complete") or split.variant(record) not in bga_leaders.VARIANTS or split.split_of(record["table"]["id"]) != "train":
            continue
        outcomes[bga_leaders.outcome(record, own) == "replays"] += 1
        if outcomes[True]:
            for note in (note for packet in record["packets"] for note in packet["data"] if note["type"] == "cardsPlayed"):
                if note["args"].get("isLeaders"):
                    recruited |= {int(card["type"]) for card in bga_leaders.bga_games.played_cards(note["args"])}
        if sum(outcomes.values()) == 150:
            break
    assert outcomes[True] >= 0.88 * 150, outcomes
    assert recruited == set(LEADERS), "every leader was in play"
