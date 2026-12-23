"""A stage that offers two effects, in the app: two moves with their effects
named, and a log that keeps which one was taken.

    cd python && uv run python -m pytest tests/test_tracker_carthage.py
"""

import numpy as np
import py7wonders
import pytest

from py7wonders_ml import bga_games, bga_page
from py7wonders_ml.tracker_api import (
    ADDITIONAL_BOARDS,
    ADDITIONAL_MODEL,
    ADDITIONAL_SEARCH_SETTINGS,
    LEADERS_ADDITIONAL_MODEL,
    LEADERS_ADDITIONAL_SEARCH_SETTINGS,
    LEADERS_MODEL,
    LEADERS_SEARCH_SETTINGS,
    MODEL_DEFAULT,
    REPO,
    SEARCH_SETTINGS,
    STAGE_CHOICES,
    Advisor,
    catalog,
    describe_actions,
    other_split,
    parse_rollouts,
    play_options,
    rollouts_files,
    search_settings,
    track,
)

PLAYERS = 4
CARTHAGE_ROLLOUTS = [path for table in (ADDITIONAL_SEARCH_SETTINGS, LEADERS_ADDITIONAL_SEARCH_SETTINGS) for path in rollouts_files(parse_rollouts(table[3].rollouts))]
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


def test_carthage_has_an_advisor_of_its_own_in_the_viewers_seat_only():
    advisor = Advisor("default.pt")
    carthage = min(ADDITIONAL_BOARDS)
    game = {"players": [{"wonder": 0}, {"wonder": carthage}, {"wonder": 4}], "viewer": 1}
    assert advisor.model_path({"game": game}) == ADDITIONAL_MODEL
    assert search_settings({"game": game}) == ADDITIONAL_SEARCH_SETTINGS[3]
    assert advisor.model_path({"game": game, "model": "named.pt"}) == "named.pt"
    assert advisor.model_path({"game": {**game, "leaders": True}}) == LEADERS_ADDITIONAL_MODEL
    assert search_settings({"game": {**game, "leaders": True}}) == LEADERS_ADDITIONAL_SEARCH_SETTINGS[3]
    assert advisor.model_path({"game": {**game, "leaders": True, "viewer": 0}}) == LEADERS_MODEL
    assert search_settings({"game": {**game, "leaders": True, "viewer": 0}}) == LEADERS_SEARCH_SETTINGS[3]
    assert advisor.model_path({"game": {**game, "viewer": 0}}) == "default.pt"
    assert search_settings({"game": {**game, "viewer": 0}}) == SEARCH_SETTINGS[3]


@pytest.mark.skipif(not all((REPO / path).is_file() for path in (ADDITIONAL_MODEL, LEADERS_ADDITIONAL_MODEL, *CARTHAGE_ROLLOUTS)), reason="fetch the app's checkpoints first (AGENTS.md)")
def test_the_search_and_the_sides_advise_at_carthage():
    advisor = Advisor(str(MODEL_DEFAULT))
    game = {"players": [{"wonder": min(ADDITIONAL_BOARDS)}, {"wonder": 0}, {"wonder": 4}], "viewer": 0, "steps": [], "hand": None}
    for leaders in (False, True):
        events = list(advisor.sides({"game": {**game, "leaders": leaders}, "worlds": 16}))
        assert events[0]["board"] == "Carthage" and len(events[-1]["results"]) == 2
    assert LEADERS_ADDITIONAL_MODEL in advisor.loaded
    advisor = Advisor(str(MODEL_DEFAULT))
    logged = next(g for g, _, _ in played_games(40) if g["hand"] and g["players"][0]["wonder"] in ADDITIONAL_BOARDS)
    events = list(advisor.search({"game": logged, "worlds": 8}))
    assert [event for event in events if event["type"] == "progress"][-1]["worlds"] == 8
    assert next(iter(advisor.loaded)) == ADDITIONAL_MODEL
