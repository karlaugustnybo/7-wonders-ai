"""A stage that offers two effects, in the app: two moves with their effects
named, and a log that keeps which one was taken.

    cd python && uv run python -m pytest tests/test_tracker_carthage.py
"""

import numpy as np
import py7wonders

from py7wonders_ml import bga_games, bga_page
from py7wonders_ml.tracker_api import STAGE_CHOICES, catalog, describe_actions, other_split, play_options, track

PLAYERS = 4
BOARDS = {board["id"]: (board["name"], board["side"]) for board in catalog()["wonders"]}


def played_games(count: int):
    """Random games at tables with Carthage, as the app logs them for seat 0:
    before each turn the game so far, the engine's state and each seat's moves."""
    for seed in range(count):
        env = py7wonders.SevenWondersEnv(players=PLAYERS, seed=seed, wonder_sides="random", additional_wonders=True)
        env.reset()
        rng = np.random.default_rng(seed)
        players = [{"name": f"p{s}", "wonder": int(env.observation(s)["self"]["wonder"])} for s in range(PLAYERS)]
        if not any(BOARDS[player["wonder"]] in STAGE_CHOICES for player in players):
            continue
        steps = []
        while not env.is_done():
            state = env.snapshot()
            hand = list(env.observation(0)["hand"])
            moves = [describe_actions(state, PLAYERS, seat, True) for seat in range(PLAYERS)]
            yield {"players": players, "viewer": 0, "steps": list(steps), "hand": hand or None}, state, moves
            joint, plays, picked = [None] * PLAYERS, [], None
            for seat, listed in enumerate(moves):
                if not listed:
                    continue
                stages = [i for i, move in enumerate(listed) if move["kind"] in bga_games.STAGE_KINDS]
                pick = int(rng.choice(stages or np.arange(len(listed))))
                joint[seat] = env.legal_actions(seat, canonical=True)[pick]
                move = listed[pick]
                if move["free"] == "discard":
                    picked = {"type": "discard_build", "seat": seat, "card": move["card"]}
                seen = seat == 0 or move["kind"] == "build"
                plays.append({"seat": seat, "kind": move["kind"], "card": move["card"] if seen else None, "left": move["left"], "right": move["right"], "olympia": move["free"] == "wonder"})
            steps.append(picked or {"type": "turn", "hand": hand or None, "plays": plays})
            env.step(joint)


def test_every_choice_is_named_and_the_log_keeps_it():
    seen, taken = set(), 0
    for game, state, moves in played_games(40):
        tracked = py7wonders.table_view(track(game), 0)
        real = py7wonders.table_view(state, 0)
        for mine, theirs in zip(tracked["seats"], real["seats"], strict=True):
            for key in ("coins", "stages_built", "second_effects", "shields"):
                assert mine[key] == theirs[key]
            taken += theirs["second_effects"] > 0
        for seat, listed in enumerate(moves):
            board = BOARDS[game["players"][seat]["wonder"]]
            effects = {(move["kind"], move["stage"], move.get("effect")) for move in listed if move["kind"] in bga_games.STAGE_KINDS}
            if not effects:
                continue
            (stage,) = {stage for _, stage, _ in effects}
            choice = STAGE_CHOICES.get(board, {}).get(stage)
            assert effects == ({("wonder", stage, None)} if choice is None else {(kind, stage, effect) for kind, effect in zip(bga_games.STAGE_KINDS, choice)})
            if choice is not None:
                seen.add((board, stage))
                options = play_options({"game": game, "seat": seat, "card": None})["options"]
                assert {option.get("effect") for option in options} == {None, *choice}
                for move in listed:
                    other_split(state, PLAYERS, seat, move)  # finds the move among the engine's, of either effect
    assert seen == {(board, stage) for board, stages in STAGE_CHOICES.items() for stage in stages}
    assert taken > 0


def test_a_stages_second_effect_reads_off_bgas_page():
    ring = ["10", "11", "12"]
    player = {"coin": 3, "victory": 0, "defeat": 0}
    page = {
        "players": {"10": {**player, "wonder": bga_games.BGA_CARTHAGE_NIGHT, "wonderStep": 1}, "11": {**player, "wonder": 1, "wonderStep": 1}, "12": {**player, "wonder": 2, "wonderStep": 0}},
        "tableau": [],
        "hand": [{"id": "1", "type": next(iter(bga_games.BGA_CARD_TYPES))}],
        "age": 1,
        "discardCount": 0,
        "gamestate": {"id": bga_page.STATE_PLAY},
        # BGA lists every choice from the start; only a built stage has made it.
        "chosenEffectsSides": {str(bga_games.BGA_CARTHAGE_NIGHT): {"1": 2, "2": 2}},
    }
    assert [seat["secondEffects"] for seat in bga_page.snapshot(page, ring, 0, [])["seats"]] == [0b01, 0, 0]
