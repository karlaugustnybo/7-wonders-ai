"""A base-game network grown to the Leaders inputs."""

import copy

import numpy as np
import py7wonders
import pytest
import torch

from py7wonders_ml import action_net
from py7wonders_ml.trainer import expansion_strength, observe_rows


def venv(leaders="random"):
    return py7wonders.VecEnv(num_envs=8, players=4, seed=1, wonder_sides="random", canonical_payments=True, leaders=leaders)


def base_model():
    torch.manual_seed(0)
    tables = venv("off")
    return action_net.ActionScoringNet(tables.observation_size, tables.action_size, tables.card_vocab_size, 32, 8, 2, True, 3).eval()


def test_a_grown_model_plays_cards_as_before():
    base = base_model()
    grown = copy.deepcopy(base)
    action_net.fit_to_tables(grown, venv())
    tables = venv("off")
    rows, _ = observe_rows(tables, None, False, 0)
    index = torch.arange(len(rows))
    with torch.no_grad():
        obs, features, ids, _ = rows.batch(index, torch.device("cpu"))
        wide_obs = torch.cat([obs, torch.rand(len(obs), grown.config["obs_size"] - obs.shape[1])], 1)
        wide_features = torch.cat([features, torch.rand(*features.shape[:2], 6)], 2)
        for before, after in zip(base.heads(obs, features, ids), grown.heads(wide_obs, wide_features, ids)):
            torch.testing.assert_close(before, after)


def test_growing_twice_or_for_the_base_game_changes_nothing():
    model = base_model()
    action_net.fit_to_tables(model, venv("off"))
    assert model.config["obs_size"] == action_net.OBSERVATION_FEATURES_V3
    action_net.fit_to_tables(model, venv())
    encoder = model.state_encoder
    action_net.fit_to_tables(model, venv())
    assert model.state_encoder is encoder
    assert model.config["card_vocab"] == venv().card_vocab_size


def test_growing_keeps_the_rating_column_last():
    model = base_model()
    action_net.add_rating_input(model)
    with torch.no_grad():
        model.state_encoder[0][0].weight[:, -1] = 7.0
    action_net.fit_to_tables(model, venv())
    weight = model.state_encoder[0][0].weight
    assert weight.shape[1] == venv().observation_size + 1
    assert (weight[:, -1] == 7.0).all()
    assert not weight[:, action_net.OBSERVATION_FEATURES_V3 : -1].any()


def test_a_network_at_parity_with_itself(tmp_path, monkeypatch):
    from py7wonders_ml import trainer

    monkeypatch.setattr(trainer, "EXPANSION_EVAL_TABLES", 128)
    path = tmp_path / "base.pt"
    action_net.save(base_model(), path)
    model = action_net.load(path)
    action_net.fit_to_tables(model, venv())
    strength = expansion_strength(model, str(path), "random", additional_wonders=False)
    assert abs(strength - 50) < 12
    assert np.isfinite(strength)


def test_a_searcher_may_roll_out_with_a_base_game_network():
    # No seat plays the rollout's network, so the arena must widen it on its own.
    from py7wonders_ml.personas import Persona
    from py7wonders_ml.search_arena import Field, parse_args, play

    args = parse_args(
        ["--model", "unused", "--opponent", "tuned", "--players", "3", "--tables", "1", "--candidates", "2", "--worlds", "2"]
        + ["--leaders", "random", "--device", "cpu"]
    )
    args.personas = [Persona(base_model())]
    args.rollout_bury_model = None
    outcome = play(args, base_model(), Field(["tuned"], [0], ["tuned"]), 3, np.random.default_rng(0))
    assert np.isfinite(outcome.points).all()


def edifice_venv(leaders="off"):
    return py7wonders.VecEnv(num_envs=8, players=4, seed=1, wonder_sides="random", canonical_payments=True, leaders=leaders, edifice=True)


@pytest.mark.parametrize("leaders", ["off", "random"])
def test_a_network_grown_to_edifice_plays_as_before(leaders):
    # Leaders' columns come before Edifice's, so its networks grow too.
    base = base_model()
    action_net.fit_to_tables(base, venv(leaders))
    grown = copy.deepcopy(base)
    tables = edifice_venv(leaders)
    action_net.fit_to_tables(grown, tables)
    assert grown.config["card_vocab"] == tables.card_vocab_size > base.config["card_vocab"]
    rows, _ = observe_rows(tables, None, False, 0)
    with torch.no_grad():
        obs, features, ids, _ = rows.batch(torch.arange(len(rows)), torch.device("cpu"))
        old_obs, old_features = obs[:, : base.config["obs_size"]], features[..., : base.config["action_size"]]
        for before, after in zip(base.heads(old_obs, old_features, ids), grown.heads(obs, features, ids)):
            torch.testing.assert_close(before, after)


def test_a_network_is_refused_at_a_table_without_its_expansion():
    model = base_model()
    action_net.fit_to_tables(model, venv())
    with pytest.raises(AssertionError, match="does not play"):
        action_net.fit_to_tables(model, edifice_venv())
