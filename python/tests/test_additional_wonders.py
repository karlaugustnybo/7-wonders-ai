"""Tables dealt with the additional wonders: Carthage's stages that offer two
effects are two moves to the network."""

import collections
from pathlib import Path

import numpy as np
import py7wonders
import pytest

from py7wonders_ml import bga_games, bga_own, bga_watch, people_label, split

WONDER = 1  # the action features' column that marks a stage build


def stage_choices(additional_wonders: bool, leaders: str) -> int:
    """How often, over whole games, a seat could build one stage with one card
    in two ways. Canonical payments leave one way to pay for each."""
    venv = py7wonders.VecEnv(num_envs=32, players=4, seed=3, wonder_sides="random", canonical_payments=True, leaders=leaders, additional_wonders=additional_wonders)
    found = 0
    for _ in range(18):
        counts, _, features, ids = venv.observe()
        counts = np.frombuffer(counts, np.int32)
        features = np.frombuffer(features, np.float32).reshape(-1, venv.action_size)
        ids = np.frombuffer(ids, np.int32)
        ends = np.cumsum(counts)
        for start, end in zip(ends - counts, ends):
            stages = features[start:end][features[start:end, WONDER] > 0]
            cards = ids[start:end][features[start:end, WONDER] > 0]
            _, ways = np.unique(cards, return_counts=True)
            if ways.size and ways.max() > 1:
                assert (ways == 2).all(), "every card builds the same stage"
                assert len(np.unique(stages, axis=0)) > 1, "the network must see which effect it takes"
                found += 1
        venv.step(venv.agent_choices("tuned"))
    return found


@pytest.mark.parametrize("leaders", ["off", "random"])
def test_carthages_two_effects_are_two_moves(leaders):
    assert stage_choices(True, leaders) > 0
    assert stage_choices(False, leaders) == 0


TABLES = Path(__file__).parents[2] / "data" / "bga-snapshots" / "2026-12-18" / "tables"
SEATS = {"10": 0, "11": 1, "12": 2}


def stage_notes(player: str, step: int, side: int | None) -> list[dict]:
    return [
        {"type": "coinDelta", "args": {"player_id": player, "player_name": "x"}, "log": "${player_name} build a Wonder step"},
        {"type": "wonderBuild", "args": {"player_id": player, "step": step, "side": side}},
    ]


def test_a_logged_stage_names_the_effect_its_builder_took():
    cards = {"type": "cardsPlayed", "args": {"cards": []}}
    notes = [*stage_notes("10", 1, None), *stage_notes("11", 1, 1), *stage_notes("12", 2, 2), cards]
    (step,) = bga_games.turns(notes, SEATS)
    assert [play["kind"] for play in step["plays"]] == ["wonder", "wonder", "wonder_second"]


def test_a_choice_of_effect_gives_carthage_away():
    # Stage 1 offers a choice by Night only; a later choice does not turn the board.
    notes = [*stage_notes("10", 1, 2), *stage_notes("10", 2, 1), *stage_notes("11", 1, None), *stage_notes("11", 2, 1)]
    assert bga_games.boards(notes) == {"10": bga_games.BGA_CARTHAGE_NIGHT, "11": bga_games.BGA_CARTHAGE_DAY}


@pytest.mark.skipif(not TABLES.is_dir(), reason="no recorded tables here")
def test_real_tables_with_carthage_replay_and_every_move_is_found():
    own, carthage = bga_own.load(), {bga_games.BOARDS[bga_games.BGA_CARTHAGE_DAY], bga_games.BOARDS[bga_games.BGA_CARTHAGE_NIGHT]}
    outcomes, labels, second = collections.Counter(), collections.Counter(), 0
    for path in bga_watch.record_paths(TABLES):
        record = bga_watch.read_record(path)
        if not record.get("complete") or split.variant(record) not in split.REPLAYABLE["additional-wonders"]:
            continue
        if split.split_of(record["table"]["id"]) != "train" or own.holds(record):
            continue
        try:
            game = bga_games.convert(record)
            bga_games.replay(game)
        except bga_games.Skip as error:  # mostly records without a whole game
            outcomes["scores differ" if "scores differ" in str(error) else "skipped"] += 1
            continue
        except ValueError:
            outcomes["no game fits"] += 1
            continue
        outcomes["replays"] += 1
        if carthage & set(game["wonders"]):
            second += sum(play["kind"] == "wonder_second" for step in game["steps"] for play in step.get("plays", []))
            list(people_label.game_rows(bga_games, game, {"canonical": True, "pass_gain": False, "hand_slots": 0}, labels))
        if sum(outcomes.values()) == 60:
            break
    assert outcomes["replays"] >= 40, outcomes
    assert outcomes["no game fits"] + outcomes["scores differ"] <= 1, outcomes
    assert second > 0, "someone took a second effect"
    assert labels["unplayable"] == 0, labels
