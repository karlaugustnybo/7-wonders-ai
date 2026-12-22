"""Two ages have a Press. With both in the discard pile, a build of either replays."""

import json
from pathlib import Path

from py7wonders_ml import bga_games

GAME = Path(__file__).parent / "data" / "two_presses_in_the_pile.json"  # a simulated game, no real players


def test_the_second_press_of_a_pile_can_be_built():
    game = json.loads(GAME.read_text())
    builds = [step["card"] for step in game["steps"] if step["type"] == "discard_build"]
    assert 33 in builds, "the game builds the Age II Press from the pile"
    bga_games.replay(game)  # raises if the build is refused or the scores differ
