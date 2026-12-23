"""Edifice tables from BGA's log: who joins, what an unfinished Edifice takes,
and Ur's pawns."""

import collections
from pathlib import Path

import pytest

from py7wonders_ml import bga_games, bga_own, bga_watch, people_label, split

SEATS = {"10": 0, "11": 1, "12": 2}
STOCKADE = 7  # any BGA card type


def cards_played(*cards: tuple[int, int, str]) -> dict:
    """The end of a turn; each card is (BGA instance id, BGA type, builder)."""
    return {"type": "cardsPlayed", "args": {"cards": [{"id": i, "type": t, "location": "tableau", "locationArg": player} for i, t, player in cards]}}


def stage_notes(player: str, side: int | None = None, joins: bool = False) -> list[dict]:
    notes = [
        {"type": "coinDelta", "args": {"player_id": player, "player_name": "x"}, "log": "${player_name} build a Wonder step"},
        {"type": "wonderBuild", "args": {"player_id": player, "step": 1, "side": side}},
    ]
    return notes + [{"type": "edificeParticipation", "args": {"player_id": player, "age": 1, "edifice_name": "Outpost"}}] * joins


def test_a_stage_that_joins_the_edifice_is_a_play_of_its_own():
    notes = [*stage_notes("10"), *stage_notes("11", joins=True), *stage_notes("12", side=2, joins=True), cards_played()]
    (step,) = bga_games.turns(notes, SEATS)
    assert [play["kind"] for play in step["plays"]] == ["wonder", "wonder_join", "wonder_second_join"]


def test_joining_without_a_stage_is_refused():
    with pytest.raises(bga_games.Skip):
        bga_games.stage_kind({"kind": "discard", "joins": True})


def test_an_unfinished_edifice_takes_from_every_seat_in_one_step():
    notes = [
        cards_played((901, STOCKADE, "12")),
        {"type": "edificeDiscard", "args": {"player_id": "12", "card_id": 901}},
        {"type": "victoryTokenLoose", "args": {"player_id": "10", "tokensDiv": "<i class='sicon_victory1'></i><i class='sicon_victory5'></i>"}},
        # Telesilla names the leader: her loss is the engine's own.
        {"type": "victoryTokenLoose", "args": {"player_id": "11", "name": "Telesilla", "tokensDiv": "sicon_victory1"}},
    ]
    *_, step = bga_games.turns(notes, SEATS)
    assert step == {
        "type": "choose",
        "picks": [
            {"seat": 0, "kind": "tokens", "picked": [1, 0, 1]},
            {"seat": 2, "kind": "card", "picked": [bga_games.BGA_CARD_TYPES[STOCKADE]]},
        ],
    }


def test_only_ur_by_day_chooses_its_pawns_age():
    notes = [{"type": "wonderParticipation", "args": {"player_id": player, "age": age}} for player, age in (("10", 1), ("11", 2))]
    steps = list(bga_games.turns(notes, SEATS))
    wonders = [bga_games.BOARDS[bga_games.BGA_UR_NIGHT], bga_games.BOARDS[bga_games.BGA_UR_DAY], 0]
    assert bga_games.chosen_pawns(steps, wonders) == [{"type": "choose", "picks": [{"seat": 1, "kind": "age", "picked": [2]}]}]


TABLES = Path(__file__).parents[2] / "data" / "bga-snapshots" / "2026-12-18" / "tables"


@pytest.mark.skipif(not TABLES.is_dir(), reason="no recorded tables here")
def test_real_edifice_tables_replay_and_every_move_is_found():
    own, outcomes, labels, kinds = bga_own.load(), collections.Counter(), collections.Counter(), collections.Counter()
    for path in bga_watch.record_paths(TABLES):
        record = bga_watch.read_record(path)
        if not record.get("complete") or split.variant(record) not in split.REPLAYABLE["edifice"]:
            continue
        if split.split_of(record["table"]["id"]) != "train" or own.holds(record):
            continue
        try:
            game = bga_games.convert(record)
            bga_games.replay(game)
        except bga_games.Skip as error:  # mostly records without a whole game
            outcomes["scores differ" if "scores differ" in str(error) else "skipped"] += 1
            continue
        except ValueError:
            outcomes["no game fits"] += 1
            continue
        outcomes["replays"] += 1
        list(people_label.game_rows(bga_games, game, {"canonical": True, "pass_gain": False, "hand_slots": 0}, labels))
        kinds.update(move["kind"] for step in game["steps"] for move in step.get("picks", step.get("plays", [])))
        if sum(outcomes.values()) == 60:
            break
    assert outcomes["replays"] >= 50, outcomes
    assert outcomes["no game fits"] + outcomes["scores differ"] <= 2, outcomes
    assert labels["unplayable"] == 0, labels
    assert min(kinds[kind] for kind in ("wonder_join", "age", "card", "tokens")) > 0, kinds
