"""The judge and its control on Leaders, Carthage and Edifice tables."""

import numpy as np
import py7wonders
import pytest

from py7wonders_ml import action_net, personas, real_regret, split, synthetic_val, val_rating
from py7wonders_ml.tracker_api import ADDITIONAL_BOARDS


@pytest.fixture(scope="module")
def network():
    tables = py7wonders.VecEnv(1, players=3, seed=0, leaders="standard")
    return action_net.ActionScoringNet(tables.observation_size, tables.action_size, tables.card_vocab_size, 32, 8, 2, True, 3).eval()


@pytest.mark.parametrize("number", range(1, 4))
def test_a_simulated_leaders_game_rebuilds_from_what_a_spectator_sees(network, number):
    game, states = synthetic_val.play_game(network, np.random.default_rng(number), number, leaders=True)
    kinds = [step["type"] for step in game["steps"]]
    assert kinds.count("draft") == 4 and kinds.count("recruit") == 3 and kinds.count("turn") >= 18
    for index in states:
        step = game["steps"][index]
        assert step["type"] in ("turn", *real_regret.LEADER_STEPS)
        split.replayer(game).replay(game, before=index)
        for play in step["plays"]:
            if step["type"] != "turn":
                assert (play["leader"] is not None) == (play["kind"] in synthetic_val.SEEN_LEADERS)
            else:
                assert (play["card"] is not None) == (play["kind"] == "build")


def test_a_simulated_edifice_game_rebuilds_and_its_picks_are_judged():
    tables = py7wonders.VecEnv(1, players=3, seed=0, edifice=True)
    network = action_net.ActionScoringNet(tables.observation_size, tables.action_size, tables.card_vocab_size, 32, 8, 2, True, 3).eval()
    args = type("Args", (), {"fill_seed": None, "pick_candidates": 4, "pick_worlds": 32, "worlds": 2, "continuation": "people", "ruler_rollouts": None})
    advisor = real_regret.Advisor(network, personas.Persona(network, 1.0))
    for number in range(1, 12):
        game, states = synthetic_val.play_game(network, np.random.default_rng(number), number, edifice=True)
        assert len(game["edifices"]) == 3
        picks = [index for index in states if game["steps"][index]["type"] == "choose"]
        if picks:
            break
    records = [r for k in picks for r in real_regret.judge_position(args, advisor, game, 1, k, game["steps"][k]["picks"], states[k], {}, np.random.default_rng(0))]
    assert records and all(record["step"] == "choose" for record in records)
    for record in records:
        made = next(pick for pick in game["steps"][record["turn"]]["picks"] if pick["seat"] == record["seat"])
        assert record["moves"][record["human"]]["picked"] == made["picked"]
        assert record["moves"][record["human"]]["kind"] == made["kind"]


def test_each_seat_is_judged_once_by_its_own_advisor(monkeypatch):
    carthage = min(ADDITIONAL_BOARDS)
    plays = [{"seat": seat} for seat in range(3)]
    game = {"wonders": [0, carthage, 1], "skipped": [2], "steps": [{"type": "discard_build"}, {"type": "turn", "plays": plays}]}
    calls = []
    monkeypatch.setattr(real_regret, "age_turns", lambda game: {})
    monkeypatch.setattr(split, "replayer", lambda game: type("Replays", (), {"replay": staticmethod(lambda *args, **options: None)}))
    monkeypatch.setattr(real_regret, "judge_position", lambda args, advisor, game, number, k, plays, *rest: calls.append((advisor, k, [p["seat"] for p in plays])) or [])
    args = type("Args", (), {"fill_seed": None})
    real_regret.judge_game_wide(args, "usual", game, 1, None, additional="its own")
    assert calls == [("usual", 1, [0]), ("its own", 1, [1])]
    calls.clear()
    real_regret.judge_game_wide(args, "usual", game, 1, None)
    assert calls == [("usual", 1, [0, 1])]


def test_every_judged_game_is_a_file_of_its_own_and_reads_back(tmp_path):
    # One growing file filled the hub: each ten-minute mirror stored all of it again.
    args = type("Args", (), {})()
    args.out = str(tmp_path / "regret")
    args.held_ruler = object()  # a network, which JSON cannot hold
    real_regret.write_game(args, "val", 7, [{"game": 7, "seat": 0}, {"game": 7, "seat": 1}])
    first = (tmp_path / "regret/game-0007.json").stat().st_mtime_ns
    real_regret.write_game(args, "val", 12, [])
    real_regret.write_game(args, "val", 100, [{"game": 100, "seat": 2}])
    assert (tmp_path / "regret/game-0007.json").stat().st_mtime_ns == first
    assert [d["game"] for d in val_rating.stream_decisions(tmp_path / "regret")] == [7, 7, 100]
    assert list(val_rating.stream_decisions(tmp_path / "regret/game-0007.json")) == [{"game": 7, "seat": 0}, {"game": 7, "seat": 1}]
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssertionError, match="no judged games"):
        next(val_rating.stream_decisions(tmp_path / "empty"))
