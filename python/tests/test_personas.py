"""A persona's anchor adds a second network's logits at a weight.

    cd python && uv run python -m pytest tests/test_personas.py
"""

from pathlib import Path

import numpy as np
import py7wonders
import pytest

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
