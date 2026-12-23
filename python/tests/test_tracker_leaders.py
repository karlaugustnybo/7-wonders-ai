"""Advice at Leaders tables: every kind of step, the side comparison and the
win chances, from a log like the app's.

    cd python && uv run python -m pytest tests/test_tracker_leaders.py
"""

import numpy as np
import pytest

import py7wonders
from py7wonders_ml.tracker_api import (
    LEADERS,
    LEADERS_MODEL,
    LEADERS_SEARCH_SETTINGS,
    MODEL_DEFAULT,
    REPO,
    Advisor,
    BadGame,
    describe_actions,
    night_share,
    parse_rollouts,
    rollouts_files,
    track,
)

PLAYERS = 4
needs_models = pytest.mark.skipif(
    not (MODEL_DEFAULT.is_file() and all((REPO / path).is_file() for path in (LEADERS_MODEL, *rollouts_files(parse_rollouts(LEADERS_SEARCH_SETTINGS[PLAYERS].rollouts))))),
    reason="fetch the app's checkpoints first (AGENTS.md)",
)


def play_logged(seed: int):
    """A Leaders game played at random, as seat 0 logs it: yields the game
    before every step, and the engine's state there. Seat 0 never sits at a
    Roma board, whose Night side draws leaders the log would have to name."""
    env = py7wonders.SevenWondersEnv(players=PLAYERS, seed=seed, wonder_sides="random", leaders=True)
    env.reset()
    rng = np.random.default_rng(seed)
    players = [{"name": f"p{s}", "wonder": int(env.observation(s)["self"]["wonder"])} for s in range(PLAYERS)]
    roma = {index for index, name, _ in py7wonders.leader_catalog()[1] if name == "Roma"}
    if players[0]["wonder"] in roma:
        return
    steps: list[dict] = []
    while not env.is_done():
        state = env.snapshot()
        phase = py7wonders.table_view(state, 0)["next"]
        moves = [describe_actions(state, PLAYERS, seat, True) for seat in range(PLAYERS)]
        held = list(dict.fromkeys(move["leader"] for move in moves[0] if "leader" in move)) or None
        hand = list(env.observation(0)["hand"]) if phase == "turn" else None
        leader_hand = held if phase in ("draft", "recruit") else None
        yield {"players": players, "viewer": 0, "leaders": True, "steps": list(steps), "hand": hand, "leaderHand": leader_hand}, state, phase, moves
        joint, plays = [None] * PLAYERS, []
        for seat in range(PLAYERS):
            if moves[seat]:
                pick = int(rng.integers(len(moves[seat])))
                joint[seat] = env.legal_actions(seat, canonical=True)[pick]
                plays.append({"seat": seat, **moves[seat][pick]})
        env.step(joint)
        if phase == "draft":
            steps.append({"type": "draft", "hand": leader_hand, "keep": plays[0]["leader"]})
        elif phase == "discard_build":
            steps.append({"type": "discard_build", "seat": plays[0]["seat"], "card": plays[0]["card"]})
        else:
            shown = "recruit" if phase != "turn" else "build"
            item = "leader" if phase != "turn" else "card"
            for play in plays:
                play["olympia"] = play["free"] == "wonder"
                if play["seat"] != 0 and play["kind"] != shown:
                    play[item] = None
            step = {"type": phase, "plays": plays}
            steps.append(step if phase == "leader_power" else {**step, "hand": hand if phase == "turn" else leader_hand or []})


def positions(seeds: int = 12) -> dict[str, tuple]:
    """The first position of each kind of step where seat 0 has a choice."""
    found: dict[str, tuple] = {}
    for seed in range(seeds):
        for game, state, phase, moves in play_logged(seed):
            if len(moves[0]) > 1 and phase not in found:
                found[phase] = (game, state, moves[0])
    return found


def unordered(moves: list[dict]) -> list[tuple]:
    """The moves without their order: the tracker lays a hand out its own way."""
    return sorted((move["kind"], move["card"] or -1, move.get("leader", -1), move["left"], move["right"], move["free"]) for move in moves)


def test_the_log_lists_the_moves_the_table_had():
    for phase, (game, _, moves) in positions().items():
        assert unordered(describe_actions(track(game), PLAYERS, 0, True)) == unordered(moves), phase


def test_the_moves_are_the_ones_a_network_scores():
    """Position by position: a leader under a stage with a choice of whom to pay is one move."""
    split = 0
    for seed in range(12):
        for _, state, phase, moves in play_logged(seed):
            venv = py7wonders.VecEnv(1, players=PLAYERS, canonical_payments=True, leaders="random")
            venv.load(0, state)
            counts = np.frombuffer(venv.observe(None)[0], np.int32)
            assert counts.tolist() == [len(moves[seat]) for seat in range(PLAYERS)], phase
            split += phase == "recruit" and len(describe_actions(state, PLAYERS, 0, False)) > len(moves[0])
    assert split > 0


@needs_models
@pytest.mark.parametrize("phase", ["draft", "recruit", "turn"])
def test_the_search_advises_on(phase):
    game, _, moves = positions()[phase]
    events = list(Advisor(str(MODEL_DEFAULT)).search({"game": game, "worlds": 8}))
    actions = events[0]["actions"]
    assert unordered(actions) == unordered(moves)
    assert sum(a["probability"] for a in actions) == pytest.approx(1, abs=1e-4)
    progress = [event for event in events if event["type"] == "progress"][-1]
    assert progress["worlds"] == 8
    assert sum(result is not None for result in progress["results"]) == min(8, len(actions))


@needs_models
def test_sides_reviews_and_odds_cover_a_leaders_game():
    advisor = Advisor(str(MODEL_DEFAULT))
    game, *_ = positions()["turn"]
    start = {**game, "steps": [], "hand": None}
    events = list(advisor.sides({"game": start, "worlds": 16}))
    assert events[-1]["worlds"] == 16 and len(events[-1]["results"]) == 2
    for later, _, phase, _ in play_logged(next(s for s in range(9) if any(True for _ in play_logged(s)))):
        if phase == "turn" and sum(step["type"] == "turn" for step in later["steps"]) == 2:
            break
    odds = [event for event in advisor.odds({"game": later, "worlds": 8}) if event["type"] == "position"]
    assert len(odds) == 3 and all(sum(event["win"]) == pytest.approx(1) for event in odds)
    assert [seat["seat"] for seat in advisor.review({"game": later})["seats"]] == [1, 2, 3]


@needs_models
def test_a_network_for_the_other_kind_of_table_is_refused():
    advisor = Advisor(str(MODEL_DEFAULT))
    game, *_ = positions()["turn"]
    with pytest.raises(BadGame, match="plays base games, not Leaders ones"):
        advisor.advise({"game": game, "model": str(MODEL_DEFAULT.relative_to(REPO))})
    base = {"players": [{"wonder": 0}, {"wonder": 2}, {"wonder": 4}], "viewer": 0, "steps": [], "hand": None}
    with pytest.raises(BadGame, match="plays Leaders games, not base ones"):
        advisor.advise({"game": base, "model": LEADERS_MODEL})


def test_every_leaders_board_has_a_night_share():
    boards = {name for _, name, _ in [*py7wonders.catalog()[1], *py7wonders.leader_catalog()[1]]}
    for players in range(3, 8):
        assert all(0 < night_share(board, players, LEADERS) < 1 for board in boards)
