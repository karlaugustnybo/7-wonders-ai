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


def test_an_empty_pile_can_be_declined():
    """BGA asks even then; the engine has already moved on."""
    state = py7wonders.track([0, 8, 4], 0, [("discard_build", 1, None)], None)
    assert py7wonders.table_view(state, 0)["next"] == "turn"
    with pytest.raises(ValueError):  # building from it is still impossible
        py7wonders.track([0, 8, 4], 0, [("discard_build", 1, 3)], None)


def test_what_a_play_left_is_not_the_next_hand():
    cards = [(id_, kind) for id_, kind in enumerate(list(bga_games.BGA_CARD_TYPES)[:3], 1)]
    notes = [hand(*cards), note("cardChosen", card_id=1), state(30), plays("1"), played(("1", cards[0][1])), state(36, "2")]
    assert bga_table.turns_with_hands(notes, SEAT, 0)[1] is None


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


def test_anothers_extra_turn_leaves_the_new_hand_alone():
    """Babylon plays its last card after BGA has dealt the next age."""
    old, new = list(bga_games.BGA_CARD_TYPES)[:2], list(bga_games.BGA_CARD_TYPES)[2:5]
    notes = [
        hand((1, old[0]), (2, old[1])), note("cardChosen", card_id=1), state(30), plays("1"), played(("1", old[0])),
        hand((3, new[0]), (4, new[1]), (5, new[2])), state(30), plays("2"), played(("2", old[1])),
    ]  # fmt: skip
    dealt = sorted(bga_games.BGA_CARD_TYPES[card] for card in new)
    assert bga_table.turns_with_hands(notes, SEAT, 0)[1] == dealt
    notes += [note("cardChosen", card_id=4), state(30), plays("1"), played(("1", new[1]))]
    assert bga_table.turns_with_hands(notes, SEAT, 0)[0][-1]["hand"] == dealt


def test_a_decline_shows_before_the_next_turn_is_played():
    steps, _ = bga_table.turns_with_hands([state(36, "2"), DECLINED, state(30)], SEAT, 0)
    assert steps == [{"type": "discard_build", "seat": 1, "card": None}]
