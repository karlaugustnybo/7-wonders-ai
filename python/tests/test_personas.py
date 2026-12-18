"""A persona's anchor adds a second network's logits at a weight.

    cd python && uv run python -m pytest tests/test_personas.py
"""

from pathlib import Path

import numpy as np
import py7wonders
import pytest
import torch

from py7wonders_ml import action_net
from py7wonders_ml.personas import Persona
from py7wonders_ml.search_arena import load_field
from py7wonders_ml.trainer import observe_rows

CHAMPION = str(Path(__file__).resolve().parents[2] / "bench" / "champion.pt")


def rows_of(model):
    venv = py7wonders.VecEnv(num_envs=2, players=3, seed=7, canonical_payments=action_net.plays_canonical(model))
    return observe_rows(venv, None, half=False)[0]


def test_anchor_adds_its_logits_at_the_weight():
    model = action_net.load(CHAMPION)
    rows = rows_of(model)
    plain = Persona(model, 1.0).logits(rows)
    anchored = Persona(model, 1.0, anchor=model, anchor_weight=0.25)
    assert not anchored.plain()
    np.testing.assert_allclose(anchored.logits(rows), 1.25 * plain, rtol=1e-6)


def test_anchor_needs_a_positive_weight():
    model = action_net.load(CHAMPION)
    with pytest.raises(AssertionError):
        Persona(model, 1.0, anchor=model)
    with pytest.raises(AssertionError):
        Persona(model, 1.0, anchor_weight=0.1)


def test_field_spec_reads_the_anchor():
    field = load_field(f"{CHAMPION}@1^0.05:{CHAMPION}", "cpu")
    (persona,) = field.styles
    assert persona.temperature == 1.0
    assert persona.anchor_weight == 0.05
    assert len(field.networks()) == 2
    with pytest.raises(AssertionError):
        load_field(f"{CHAMPION}@1^0.05", "cpu")


def test_rating_column_centres_clips_and_reads_missing_as_centre():
    column = action_net.rating_column(np.array([-1, 1500, 1700, 1300, 9000, 0]))
    assert column.shape == (6, 1)
    np.testing.assert_allclose(column[:, 0], [0.0, 0.0, 1.0, -1.0, action_net.RATING_CLIP, -action_net.RATING_CLIP])


def test_rating_input_starts_silent_then_conditions():
    model = action_net.load(CHAMPION)
    rows = rows_of(model)
    plain = Persona(model, 1.0).logits(rows)
    action_net.add_rating_input(model)
    # Zero weights: the rated network plays as before, at any rating, and plain rows still fit.
    np.testing.assert_allclose(Persona(model, 1.0, rating=1800).logits(rows), plain, rtol=1e-6)
    np.testing.assert_allclose(Persona(model, 1.0).logits(rows), plain, rtol=1e-6)
    first = model.state_encoder[0][0]
    with torch.no_grad():
        first.weight[:, -1] = 0.5
    strong, centre = Persona(model, 1.0, rating=1800).logits(rows), Persona(model, 1.0, rating=1500).logits(rows)
    assert not np.allclose(strong, plain)
    np.testing.assert_allclose(centre, Persona(model, 1.0).logits(rows), rtol=1e-6)  # a missing rating is the centre


def test_rating_needs_a_network_that_reads_it(tmp_path):
    model = action_net.load(CHAMPION)
    with pytest.raises(AssertionError):
        Persona(model, 1.0, rating=1600)
    action_net.add_rating_input(model)
    path = tmp_path / "rated.pt"
    action_net.save(model, path)
    field = load_field(f"{path}@1~1650^0.05:{CHAMPION}", "cpu")
    persona = field.styles[0]
    assert persona.rating == 1650 and persona.temperature == 1 and persona.anchor_weight == 0.05


def latent_network(tmp_path, bank_rows: int = 5):
    """The champion reading a rating and a 3-wide latent, with a bank, saved."""
    model = action_net.load(CHAMPION)
    action_net.add_rating_input(model)
    action_net.add_latent_input(model, 3)
    action_net.set_latent_bank(model, torch.arange(bank_rows * 3, dtype=torch.float32).reshape(bank_rows, 3))
    path = tmp_path / "latent.pt"
    action_net.save(model, path)
    return model, path


def test_latent_input_starts_silent_then_conditions(tmp_path):
    plain_model = action_net.load(CHAMPION)
    rows = rows_of(plain_model)
    plain = Persona(plain_model, 1.0).logits(rows)
    model, _ = latent_network(tmp_path)
    np.testing.assert_allclose(Persona(model, 1.0, latent=np.ones(3)).logits(rows), plain, rtol=1e-5)
    with torch.no_grad():
        model.state_encoder[0][0].weight[:, -3:] = 0.5
    assert not np.allclose(Persona(model, 1.0, latent=np.ones(3)).logits(rows), plain)
    # A zero latent and a missing rating read as the plain network.
    np.testing.assert_allclose(Persona(model, 1.0, latent=np.zeros(3)).logits(rows), plain, rtol=1e-5)
    with pytest.raises(AssertionError):
        Persona(model, 1.0, latent=np.ones(2))
    with pytest.raises(AssertionError):
        Persona(plain_model, 1.0, latent=np.ones(3))


def test_field_draws_latents_from_the_bank(tmp_path):
    model, path = latent_network(tmp_path)
    assert action_net.load(path).latent_bank.shape == (5, 3)
    field = load_field(f"{path}@1&4", "cpu")
    assert len(field.styles) == 4 and list(field.seats) == [0, 1, 2, 3]
    drawn = np.stack([style.latent for style in field.styles])
    assert len({tuple(row) for row in drawn}) == 4, "no repeats while the bank lasts"
    assert all(tuple(row) in {tuple(b) for b in model.latent_bank.numpy()} for row in drawn)
    # A mix keeps equal shares: the plain entry plays every other seat.
    mixed = load_field(f"mix:{path}@1&2|{CHAMPION}@1", "cpu")
    assert len(mixed.styles) == 3 and list(mixed.seats) == [0, 2, 1, 2]
    with pytest.raises(AssertionError):
        load_field(f"{CHAMPION}@1&2", "cpu")  # no bank


def test_ppo_opponents_read_field_specs(tmp_path):
    from argparse import Namespace

    from py7wonders_ml.trainer import initial_opponents

    model, path = latent_network(tmp_path)
    canonical = action_net.plays_canonical(model)
    args = Namespace(opponent=[f"field:{path}@1&3", CHAMPION], device="cpu", canonical_payments=canonical, pfsp=0.0, league_size=8)
    league = initial_opponents(args, py7wonders.VecEnv(num_envs=1, players=3, seed=0, canonical_payments=canonical))
    assert league.names == [f"field:{path}@1&3#{n}" for n in range(3)] + [CHAMPION]
    assert all(member.latent is not None for member in league.members[:3])
    assert league.members[3].plain()


def test_top_logits_ranks_moves_and_marks_missing_ones():
    from py7wonders_ml.search_arena import top_logits

    # Row 0 has three moves, row 1 one.
    logits = np.array([0.5, 2.0, 1.0, 7.0])
    candidates, prior = top_logits(logits, np.array([3, 1]), np.array([0, 3]), 2)
    assert candidates[0].tolist() == [1, 2]
    assert prior[0].tolist() == [2.0, 1.0]
    assert candidates[1, 0] == 0 and prior[1, 0] == 7.0
    assert prior[1, 1] == -np.inf


def test_pikl_seats_plan_and_finish_their_games():
    from py7wonders_ml.search_arena import Planner, parse_args, play

    field = load_field(f"pikl@0.1:{CHAMPION}@1", "cpu")
    assert isinstance(field.styles[0], Planner) and field.styles[0].kl == 0.1
    with pytest.raises(AssertionError):
        load_field(f"pikl@0.1:{CHAMPION}", "cpu")  # greedy: nothing to tilt
    with pytest.raises(AssertionError):
        load_field(f"pikl@0:{CHAMPION}@1", "cpu")
    args = parse_args(["--model", CHAMPION, "--opponent", "unused", "--players", "3", "--tables", "2", "--candidates", "1", "--pikl-worlds", "2", "--device", "cpu"])
    model = action_net.load(CHAMPION)
    outcome = play(args, model, field, 3, np.random.default_rng(0))
    assert len(outcome.rank) == 2 and np.isfinite(outcome.points).all()
    # Every seat's own result is kept: the searcher once per table, the planner in the rest.
    assert sorted(outcome.roles[0].tolist()) == [-1, 0, 0]
    assert np.isfinite(outcome.seat_rank).all() and np.isfinite(outcome.seat_points).all()
    assert field.names == [f"pikl@0.1:{CHAMPION}@1"]
