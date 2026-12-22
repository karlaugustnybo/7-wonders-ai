"""A followed table's log while Halikarnassos picks from the discard pile."""

from py7wonders_ml.bga_games import BOARDS, babylon_last, without_early_babylon

BABYLON_NIGHT, OTHER = BOARDS[9], BOARDS[1]
WONDERS = [OTHER, BABYLON_NIGHT, OTHER]


def turn(*seats: int) -> dict:
    return {"type": "turn", "plays": [{"seat": seat, "kind": "discard"} for seat in seats]}


def test_babylons_extra_turn_waits_for_a_pending_discard_build():
    whole, extra = turn(0, 1, 2), turn(1)
    assert without_early_babylon([whole, extra], WONDERS) == [whole]
    build = {"type": "discard_build", "seat": 0, "card": 3}
    assert babylon_last([whole, extra, build], WONDERS) == [whole, build, extra]


def test_other_turns_stay():
    for steps in ([], [turn(0, 1, 2)], [turn(0, 1, 2), turn(2)]):
        assert without_early_babylon(steps, WONDERS) == steps
