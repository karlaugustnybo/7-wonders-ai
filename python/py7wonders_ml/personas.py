"""Personas: opponents that play like a network with habits of their own.

A persona is a network, a softmax temperature, a style (when the network
reads one, see ``action_net.add_style_input``), biases on the kind of
move it makes, and optionally an anchor: a second, stronger network whose
logits are added at a weight. It plays

    logits = (network logits + bias . descriptors(move)
              + anchor_weight * anchor logits) / temperature

sampled, or the argmax at temperature 0. The anchor makes a people model
play like people without their worst slips (piKL, as in Cicero): the
people model at T = 1 has people's mix of moves but plays weaker than
people, and a small weight on a strong network restores the score while
keeping the mix (EXPERIMENTS.md, 2026-12-18). The descriptors (``DESCRIPTORS``)
are read off the schema v3 action features: building a wonder stage,
discarding, building each colour, paying neighbours, and the coins a move
gains. A bias of ``HOARD_BONUS`` on one colour is a denial bot that builds
every card of it; a small one is a habit, such as a player who discards too
rarely. ``human_moves`` fits biases and temperature to people's moves and
``persona_archive`` searches them for a varied field.

A persona is saved as JSON, any key but ``model`` optional:

    {"model": "../bench/champion.pt", "temperature": 5.0,
     "style": {"science": 1.0}, "bias": {"discard": -1.5, "build_red": 0.5}}

The model path is resolved against the JSON file's folder when relative.
A path ``hf:RUN/personas/NAME.json`` is fetched, with its model, from the
checkpoint repo on Hugging Face: the molab queue only fetches arguments
that start with ``hf:``, not personas inside a ``mix:`` spec.
"""

from __future__ import annotations

import json
import posixpath
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import action_net
from .trainer import Rows, policy_act, root_heads, sample_moves

# Schema v3 action features (schema_v3.rs encode_action_v3): the action kind
# (build, wonder, discard, babel), then the card's colour (COLORS order).
KIND_FIRST = 0
COLOURS = ("brown", "grey", "blue", "yellow", "red", "green", "purple", "black")
COLOUR_FIRST = 4
COINS_GAINED = 36  # the gain summary's coins / 5
COINS_LEFT = 40  # the payment's coins to the left neighbour / 5, then to the right
DESCRIPTORS = (
    "wonder",
    "discard",
    *(f"build_{colour}" for colour in COLOURS[:7]),
    "buys",  # pays a neighbour for resources
    "coins",  # coins the move gains / 5
)
HOARD_BONUS = 20.0  # past any logit gap: +3 barely changed the champion's play
HF = "hf:"
HF_REPO = "Hourglass4566/7-wonders-checkpoints"  # AGENTS.md: where molab mirrors its runs


class Persona:
    """A network opponent with a temperature, a style and move biases."""

    def __init__(
        self,
        model,
        temperature: float = 0.0,
        bias: np.ndarray | None = None,
        style: np.ndarray | None = None,
        anchor=None,
        anchor_weight: float = 0.0,
        rating: float | None = None,
        latent: np.ndarray | None = None,
    ):
        assert temperature >= 0, "a temperature is not negative"
        assert (anchor is None) == (anchor_weight == 0), "an anchor comes with a nonzero weight"
        if anchor is not None:
            assert anchor_weight > 0, "an anchor's weight is positive"
            assert action_net.plays_canonical(anchor) == action_net.plays_canonical(model), "the anchor must score the same payments"
            assert action_net.uses_pass_gain(anchor) == action_net.uses_pass_gain(model), "the anchor must read the same actions"
            assert not anchor.config.get("style"), "an anchor reads no style"
        self.model = model
        self.anchor = anchor
        self.anchor_weight = float(anchor_weight)
        self.temperature = float(temperature)
        self.bias = np.zeros(len(DESCRIPTORS)) if bias is None else np.asarray(bias, np.float64)
        assert self.bias.shape == (len(DESCRIPTORS),), "one bias per descriptor"
        self.style = None if style is None else np.asarray(style, np.float32)
        if self.style is not None:
            assert model.config.get("style") == len(action_net.STYLE_TERMS), "this network reads no style"
            assert self.style.shape == (len(action_net.STYLE_TERMS),), "one weight per style term"
        # A BGA rating the network reads (action_net.add_rating_input).
        self.rating = None if rating is None else float(rating)
        if self.rating is not None:
            assert model.config.get("rating"), "this network reads no rating"
            assert self.rating > 0, "a rating is positive"
        # A style latent the network reads (action_net.add_latent_input), one per game.
        self.latent = None if latent is None else np.asarray(latent, np.float32)
        if self.latent is not None:
            assert self.latent.shape == (model.config.get("latent", 0),), "this network reads no latent of that size"

    def plain(self) -> bool:
        """Whether this persona plays exactly as its greedy network."""
        return self.temperature == 0 and not self.bias.any() and (self.style is None or not self.style.any()) and self.anchor is None and self.rating is None and self.latent is None

    def networks(self) -> list:
        """Every network this persona plays with: its own, then its anchor."""
        return [self.model] if self.anchor is None else [self.model, self.anchor]

    def logits(self, rows: Rows) -> np.ndarray:
        """Pre-temperature logits [M] for ``rows``' moves."""
        logits = root_heads(self.model, self.inputs(rows))[0]
        if self.bias.any():
            logits = logits + descriptors(rows.action_features.float().numpy()) @ self.bias
        if self.anchor is not None:
            logits = logits + self.anchor_weight * root_heads(self.anchor, rows)[0]
        return logits

    def inputs(self, rows: Rows) -> Rows:
        """``rows`` as this persona's network reads them: plain, or with
        ``extra_columns`` appended."""
        extra = self.extra_columns()
        return rows if extra is None else styled(rows, extra)

    def extra_columns(self) -> np.ndarray | None:
        """What this persona appends to every observation, the same for
        every row: the style columns, the rating column and the latent, as
        far as the last one it has (the network reads missing ones as
        zero). None when it appends nothing."""
        if self.style is None and self.rating is None and self.latent is None:
            return None
        groups = [self.style if self.style is not None else np.zeros(self.model.config.get("style", 0), np.float32)]
        if self.rating is not None or self.latent is not None:
            # A missing rating reads as the centre, the column's zero.
            groups.append(action_net.rating_column(np.array([self.rating if self.rating is not None else -1.0]))[0][: self.model.config.get("rating", 0)])
        if self.latent is not None:
            groups.append(self.latent)
        return np.concatenate(groups).astype(np.float32)

    def act(self, rows: Rows, rng: np.random.Generator) -> np.ndarray:
        """One move per row, as an index among its legal moves."""
        if self.plain():
            return policy_act(self.model, rows, sample=False)[0].numpy()
        return sample_moves(self.logits(rows), rows.counts.numpy(), rows.offsets.numpy(), self.temperature, rng)


def descriptors(features: np.ndarray) -> np.ndarray:
    """Per move [M, len(DESCRIPTORS)] float64, from its action features [M, F]."""
    kind = features[:, KIND_FIRST : KIND_FIRST + 4].argmax(1)
    has_card = features[:, KIND_FIRST : KIND_FIRST + 4].max(1) > 0
    colour = features[:, COLOUR_FIRST : COLOUR_FIRST + len(COLOURS)].argmax(1)
    build = has_card & (kind == 0)
    columns = [
        has_card & (kind == 1),
        has_card & (kind == 2),
        *(build & (colour == c) for c in range(7)),
        features[:, COINS_LEFT] + features[:, COINS_LEFT + 1] > 0,
    ]
    out = np.stack(columns, 1).astype(np.float64)
    return np.concatenate([out, features[:, COINS_GAINED, None].astype(np.float64)], 1)


def styled(rows: Rows, style: np.ndarray) -> Rows:
    """``rows`` with ``style`` (style and rating columns) appended to every observation."""
    rows = rows.select(torch.arange(len(rows)))
    rows.obs = torch.cat([rows.obs, torch.from_numpy(style).expand(len(rows), -1)], 1)
    return rows


def load(path: str | Path, device, models: dict | None = None) -> Persona:
    """The persona saved at ``path`` (or ``hf:REPO_PATH``); ``models``
    caches networks by path."""
    path = str(path)
    if path.startswith(HF):
        remote = path.removeprefix(HF)
        spec = json.loads(Path(hub_file(remote)).read_text())
        assert not Path(spec["model"]).is_absolute(), f"{path}: a persona on the hub names its model relative to itself"
        model_path = hub_file(posixpath.normpath(posixpath.join(posixpath.dirname(remote), spec["model"])))
    else:
        spec = json.loads(Path(path).read_text())
        model_path = Path(path).parent / spec["model"]  # an absolute model path replaces the folder
    unknown = set(spec) - {"model", "temperature", "style", "bias", "note"}
    assert not unknown, f"{path}: unknown keys {sorted(unknown)}"
    return from_spec(spec, network(str(model_path), device, models))


def hub_file(remote: str) -> str:
    """A local copy of ``remote`` from ``HF_REPO`` (HF_TOKEN from the environment)."""
    from huggingface_hub import hf_hub_download  # molab has it; local runs pass local paths

    return hf_hub_download(HF_REPO, remote, local_dir=Path(tempfile.gettempdir()) / "py7w-hub")


def from_spec(spec: dict, model) -> Persona:
    """A persona from its JSON fields and an already loaded network."""
    return Persona(
        model,
        spec.get("temperature", 0.0),
        named_vector(spec.get("bias", {}), DESCRIPTORS),
        named_vector(spec["style"], action_net.STYLE_TERMS).astype(np.float32) if "style" in spec else None,
    )


def to_spec(persona: Persona, model_path: str, note: str = "") -> dict:
    """``persona`` as JSON fields, dropping zero biases and style weights."""
    assert persona.anchor is None, "a persona JSON has no anchor field"
    assert persona.rating is None, "a persona JSON has no rating field"
    assert persona.latent is None, "a persona JSON has no latent field"
    spec: dict = {"model": model_path, "temperature": round(persona.temperature, 4)}
    if persona.style is not None:
        spec["style"] = {t: round(float(w), 4) for t, w in zip(action_net.STYLE_TERMS, persona.style) if w}
    bias = {d: round(float(b), 4) for d, b in zip(DESCRIPTORS, persona.bias) if b}
    if bias:
        spec["bias"] = bias
    if note:
        spec["note"] = note
    return spec


def named_vector(weights: dict, names: tuple[str, ...]) -> np.ndarray:
    unknown = set(weights) - set(names)
    assert not unknown, f"unknown names {sorted(unknown)}; expected some of {names}"
    return np.array([float(weights.get(name, 0.0)) for name in names])


def network(path: str, device, models: dict | None):
    """The network at ``path`` (``hf:REPO_PATH`` fetches it), cached in ``models``."""
    if path.startswith(HF):
        path = hub_file(path.removeprefix(HF))
    if models is None:
        return action_net.load(path).to(device)
    if path not in models:
        models[path] = action_net.load(path).to(device)
    return models[path]
