"""Advice at Edifice tables: joining, Ur's pawn and the penalties, from a log
like the app's.

    cd python && uv run python -m pytest tests/test_tracker_edifice.py
"""

import numpy as np
import pytest

import py7wonders
from py7wonders_ml import action_net, bga_games
from py7wonders_ml.tracker_api import (
    EDIFICE,
    EDIFICE_MODEL,
    EDIFICE_SEARCH_SETTINGS,
    MODEL_DEFAULT,
    PAWN_STAGE,
    STAGE_CHOICES,
    STAGE_PLAYS,
    Advisor,
    BadGame,
    all_boards,
    catalog,
    describe_actions,
    network_moves,
    next_stage,
    night_share,
    other_split,
    parse_rollouts,
    play_options,
    rollouts_files,
    search_settings,
    track,
)

PLAYERS = 4
UR_DAY = next(index for index, name, side in all_boards() if (name, side) == PAWN_STAGE[:2])
needs_model = pytest.mark.skipif(not MODEL_DEFAULT.is_file(), reason="fetch the app's checkpoints first (AGENTS.md)")


def play_logged(seed: int):
    """An Edifice game played at random but for stages, taken when they can
    be, as seat 0 logs it: yields the game before every step, the engine's
    state there, the kind of step and every seat's moves."""
    env = py7wonders.SevenWondersEnv(players=PLAYERS, seed=seed, wonder_sides="random", edifice=True)
    env.reset()
    rng = np.random.default_rng(seed)
    players = [{"name": f"p{s}", "wonder": int(env.observation(s)["self"]["wonder"])} for s in range(PLAYERS)]
    edifices = [index for index, _, _ in py7wonders.table_view(env.snapshot(), 0)["edifices"]]
    steps: list[dict] = []
    while not env.is_done():
        state = env.snapshot()
        phase = py7wonders.table_view(state, 0)["next"]
        moves = [describe_actions(state, PLAYERS, seat, True) for seat in range(PLAYERS)]
        hand = list(env.observation(0)["hand"]) if phase == "turn" else None
        yield {"players": players, "viewer": 0, "edifices": edifices, "steps": list(steps), "hand": hand or None}, state, phase, moves
        joint, plays = [None] * PLAYERS, []
        for seat, listed in enumerate(moves):
            if not listed:
                continue
            stages = [i for i, move in enumerate(listed) if move["kind"] in STAGE_PLAYS]
            pick = int(rng.choice(stages if stages and rng.random() < 0.5 else np.arange(len(listed))))
            joint[seat] = env.legal_actions(seat, canonical=True)[pick]
            plays.append({"seat": seat, **listed[pick]})
        env.step(joint)
        if phase == "choose":
            steps.append({"type": "choose", "picks": [{key: play[key] for key in ("seat", "kind", "picked")} for play in plays]})
        elif phase == "discard_build":
            steps.append({"type": "discard_build", "seat": plays[0]["seat"], "card": plays[0]["card"]})
        else:
            for play in plays:
                play["olympia"] = play["free"] == "wonder"
                if play["seat"] != 0 and play["kind"] != "build":
                    play["card"] = None
            steps.append({"type": "turn", "hand": hand or None, "plays": plays})


def unordered(moves: list[dict]) -> list[tuple]:
    return sorted((move["kind"], move["card"] or -1, tuple(move.get("picked", ())), move["left"], move["right"], move["free"]) for move in moves)


def test_the_log_lists_the_moves_the_table_had():
    kinds, forms = set(), set()
    for seed in range(30):  # enough for Ur's pawn to be asked for
        for game, state, phase, moves in play_logged(seed):
            tracked = track(game)
            if phase != "discard_build":  # The pile holds others' face-down discards, which the log only guesses.
                assert unordered(describe_actions(tracked, PLAYERS, 0, True)) == unordered(moves[0]), (seed, phase)
            assert py7wonders.table_view(tracked, 0)["edifices"] == py7wonders.table_view(state, 0)["edifices"]
            kinds |= {move["kind"] for listed in moves for move in listed}
            forms |= {move["kind"] for move in moves[0] if "picked" in move}
    assert {"wonder", "wonder_second", "wonder_join", "wonder_second_join", "age", "card", "tokens"} <= kinds
    assert forms, "seat 0 never had to pick"


def test_joining_keeps_a_stages_effect_and_its_payments():
    named = 0
    for seed in range(12):
        for game, state, phase, moves in play_logged(seed):
            if phase != "turn":
                continue
            for seat, listed in enumerate(moves):
                *board, stage = next_stage(state, seat)
                choice = STAGE_CHOICES.get(tuple(board), {}).get(stage)
                for move in listed:
                    if move["kind"] in STAGE_PLAYS:
                        second = move["kind"].startswith("wonder_second")
                        assert move.get("effect") == (None if choice is None else choice[second])
                        named += choice is not None and move["kind"] in bga_games.JOIN_KINDS.values()
                        other_split(state, PLAYERS, seat, move)  # finds the move among the engine's
                options = {option["kind"] for option in play_options({"game": game, "seat": seat, "card": None})["options"]}
                assert options & set(STAGE_PLAYS) == {move["kind"] for move in listed if move["kind"] in STAGE_PLAYS}
    assert named > 0


def test_a_broken_choice_or_edifice_list_is_refused():
    game = {"players": [{"wonder": 0}, {"wonder": 2}, {"wonder": 4}], "viewer": 0, "steps": [], "hand": None}
    first = [next(e["id"] for e in catalog()["edifices"] if e["age"] == age) for age in (1, 2, 3)]
    track({**game, "edifices": first})
    for wrong in ([], first[:2], [first[1], first[0], first[2]], [True, *first[1:]], "all"):
        with pytest.raises(BadGame):
            track({**game, "edifices": wrong})
    for step in ({"type": "choose"}, {"type": "choose", "picks": [3]}, {"type": "choose", "picks": [{"seat": 0, "kind": "age", "picked": 1}]}):
        with pytest.raises(BadGame) as error:
            track({**game, "edifices": first, "steps": [step]})
        assert error.value.step == 0
    with pytest.raises(BadGame, match="Leaders and Edifice"):
        Advisor("default.pt").model_path({"game": {**game, "edifices": first, "leaders": True}})


def test_an_edifice_game_has_networks_of_its_own():
    body = {"game": {"players": [{"wonder": UR_DAY}, {"wonder": 0}, {"wonder": 4}], "viewer": 0, "edifices": [0, 5, 10]}}
    assert Advisor("default.pt").model_path(body) == EDIFICE_MODEL
    assert search_settings(body) == EDIFICE_SEARCH_SETTINGS[3]


def test_every_edifice_board_has_a_night_share():
    boards = {name for _, name, _ in [*py7wonders.catalog()[1], *py7wonders.additional_boards(), *py7wonders.edifice_catalog()[1]]}
    for players in range(3, 8):
        assert all(0 < night_share(board, players, EDIFICE) < 1 for board in boards)


@pytest.fixture
def advisor():
    """The app's advisor with the base network, widened to Edifice tables,
    as every Edifice network: it needs no trained one."""
    model = action_net.load(str(MODEL_DEFAULT))
    action_net.fit_to_tables(model, py7wonders.VecEnv(1, players=PLAYERS, edifice=True))
    advisor = Advisor(str(MODEL_DEFAULT))
    for path in (EDIFICE_MODEL, *rollouts_files(parse_rollouts(EDIFICE_SEARCH_SETTINGS[PLAYERS].rollouts))):
        advisor.loaded[path] = model
    return advisor


@needs_model
def test_the_search_advises_on_turns_and_choices(advisor):
    """Joining moves, a card or tokens given back, and Ur's pawn."""
    wanted = {"wonder_join", "card", "tokens"}
    for seed in range(60):
        for game, _, phase, moves in play_logged(seed):
            kinds = {move["kind"] for move in moves[0]} & wanted
            if not kinds or len(moves[0]) < 2:
                continue
            events = list(advisor.search({"game": game, "worlds": 8}))
            assert unordered(events[0]["actions"]) == unordered(moves[0])
            assert sum(action["probability"] for action in events[0]["actions"]) == pytest.approx(1, abs=1e-4)
            assert [event for event in events if event["type"] == "progress"][-1]["worlds"] == 8
            wanted -= kinds
        if not wanted:
            return
    raise AssertionError(f"no position with {wanted}")


@needs_model
def test_a_stage_that_takes_a_pawn_says_of_which_age(advisor):
    """The Age named is one the engine offers once the stage is played."""
    named = 0
    for seed in range(40):
        for game, state, phase, moves in play_logged(seed):
            stages = [move for move in moves[0] if move["kind"] in STAGE_PLAYS]
            if phase != "turn" or not stages or next_stage(state, 0) != PAWN_STAGE:
                continue
            for move in advisor.advise({"game": game})["actions"]:
                assert ("pawnAge" in move) == (move["kind"] in STAGE_PLAYS)
                assert move.get("pawnAge") in (None, 1, 2, 3)
                named += "pawnAge" in move
    assert named > 0


@needs_model
def test_sides_reviews_and_odds_cover_an_edifice_game(advisor):
    later = next(game for game, _, phase, _ in play_logged(3) if phase == "turn" and sum(step["type"] == "turn" for step in game["steps"]) == 2)
    start = {**later, "steps": [], "hand": None}
    events = list(advisor.sides({"game": start, "worlds": 16}))
    assert events[-1]["worlds"] == 16 and len(events[-1]["results"]) == 2
    odds = [event for event in advisor.odds({"game": later, "worlds": 8}) if event["type"] == "position"]
    assert len(odds) == 3 and all(sum(event["win"]) == pytest.approx(1) for event in odds)
    assert [seat["seat"] for seat in advisor.review({"game": later})["seats"]] == [1, 2, 3]


@needs_model
def test_the_moves_are_the_ones_a_network_scores(advisor):
    """``network_moves`` holds the ids of every move, picks included, to the network's."""
    seen = set()
    for seed in range(4):
        for _, state, phase, moves in play_logged(seed):
            seats = [seat for seat in range(PLAYERS) if moves[seat]]
            network_moves(advisor.loaded[EDIFICE_MODEL], state, PLAYERS, seats)
            seen.add(phase)
    assert {"turn", "choose"} <= seen
