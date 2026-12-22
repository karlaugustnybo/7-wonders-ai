"""An age's end on BGA with Babylon (Night) and Halikarnassos at the table:
Babylon plays its last card first, and what it discards can be picked."""

import py7wonders
from py7wonders_ml import tracker_api
from py7wonders_ml.bga_games import BOARDS, babylon_last

BABYLON_NIGHT, OTHER = BOARDS[9], BOARDS[1]
WONDERS = [OTHER, BABYLON_NIGHT, OTHER]


def turn(*seats: int) -> dict:
    return {"type": "turn", "plays": [{"seat": seat, "kind": "discard"} for seat in seats]}


def test_the_datasets_keep_the_rules_order():
    whole, extra = turn(0, 1, 2), turn(1)
    build = {"type": "discard_build", "seat": 0, "card": 3}
    assert babylon_last([whole, extra, build], WONDERS) == [whole, build, extra]
    assert babylon_last([whole, turn(2), build], WONDERS) == [whole, turn(2), build]


def test_only_a_followed_table_uses_bgas_order(monkeypatch):
    asked = []
    monkeypatch.setattr(tracker_api.py7wonders, "track", lambda *args, **options: asked.append(options["last_card_first"]))
    game = {"players": [{"name": "Ada", "wonder": 0}, {"name": "Bo", "wonder": 2}, {"name": "Cleo", "wonder": 4}], "viewer": 0, "steps": []}
    tracker_api.track(game)
    tracker_api.track({**game, "lastCardFirst": True})
    assert asked == [False, True]


def test_the_binding_takes_the_order():
    state = py7wonders.track([0, 2, 4], 0, [], None, last_card_first=True)
    assert py7wonders.table_view(state, 0)["next"] == "turn"
