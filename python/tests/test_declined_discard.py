"""Halikarnassos passing up its pick from the discard pile, and the late hand
BGA deals after such a pick (invented ids)."""

import pytest

import py7wonders
from py7wonders_ml import bga_games, bga_table

SEAT = {"1": 0, "2": 1, "3": 2}


def note(kind: str, log: str = "", **args) -> dict:
    return {"type": kind, "args": args, "log": log}


def state(number: int, active: str = "1") -> dict:
    return note("gameStateChange", id=number, active_player=active)


def hand(*cards: tuple[int, int]) -> dict:
    return note("newHand", cards=[{"id": str(id_), "type": str(kind)} for id_, kind in cards])


DECLINED = note("message", "${player_name} don't want to pick any card from the discard", player_name="Bo")


def test_a_declined_pick_is_a_step_without_a_card():
    notes = [state(36, "2"), DECLINED, state(30)]
    assert list(bga_games.turns(notes, SEAT, declines=True)) == [{"type": "discard_build", "seat": 1, "card": None}]
    assert list(bga_games.turns(notes, SEAT)) == []  # the datasets do not see it


def test_nothing_to_decline_is_an_error():
    with pytest.raises(ValueError, match="a turn comes next"):
        py7wonders.track([0, 8, 4], 0, [("discard_build", 1, None)], None)


def played(*cards: tuple[int, int]) -> dict:
    return note("cardsPlayed", cards=[{"id": "0", "type": str(kind), "location": "tableau", "locationArg": seat} for seat, kind in cards])


def plays(player: str) -> dict:
    return note("coinDelta", "${player_name} plays ${card_name} ${with}", player_id=player, player_name="A")


def test_a_hand_dealt_after_the_pick_replaces_what_was_left():
    """The viewer plays one of three, a neighbour is asked to pick from the
    pile, and only then comes the next hand: two copies of one card."""
    first, second, third, twin = list(bga_games.BGA_CARD_TYPES)[:4]
    engine = bga_games.BGA_CARD_TYPES
    notes = [
        hand((1, first), (2, second), (3, third)), note("cardChosen", card_id=1), state(30), plays("1"), played(("1", first)),
        state(36, "2"), hand((4, twin), (5, twin)), DECLINED, state(30),
        note("cardChosen", card_id=5), plays("1"), played(("1", twin)),
    ]  # fmt: skip
    steps, left = bga_table.turns_with_hands(notes, SEAT, 0)
    assert [step["type"] for step in steps] == ["turn", "discard_build", "turn"]
    assert steps[0]["hand"] == sorted(engine[card] for card in (first, second, third))
    assert steps[2]["hand"] == [engine[twin]] * 2
    assert left == [engine[twin]]


def test_a_decline_shows_before_the_next_turn_is_played():
    steps, _ = bga_table.turns_with_hands([state(36, "2"), DECLINED, state(30)], SEAT, 0)
    assert steps == [{"type": "discard_build", "seat": 1, "card": None}]
