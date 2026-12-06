"""Action-scoring policy/value network over schema v3.

Instead of a fixed head with one logit per action *slot* (whose meaning shifts
with the legal-action order), the network scores each legal action from its own
features:

    h      = state_encoder(observation)                 # [B, H]
    a_i    = action_encoder(features_i, card_embed[id_i])  # [B, A, H]
    logit_i = scorer([h, a_i, h * a_i])                 # [B, A]
    value  = sigmoid(value_head(h))                     # predicted rank score

Padding slots (card id 0) are masked out. Checkpoints are saved with
``architecture="action-scoring"`` and load through ``load``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

import py7wonders

ARCHITECTURE = "action-scoring"
MASKED_LOGIT = -1e9


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ActionScoringNet(nn.Module):
    def __init__(
        self,
        obs_size: int,
        action_size: int,
        card_vocab: int,
        hidden: int = 128,
        card_dim: int = 32,
        depth: int = 2,
        canonical_payments: bool = False,
    ):
        super().__init__()
        # ``canonical_payments``: the policy is offered one payment per play
        # (``legal_actions(p, canonical=True)``), and must be in the arena too.
        self.config = {
            "obs_size": obs_size,
            "action_size": action_size,
            "card_vocab": card_vocab,
            "hidden": hidden,
            "card_dim": card_dim,
            "depth": depth,
            "canonical_payments": canonical_payments,
        }
        assert depth >= 1
        # ``depth`` linear layers per encoder. Checkpoints from before the
        # option have no "depth" key and load as the default 2.
        self.state_encoder = nn.Sequential(_mlp([obs_size] + [hidden] * depth), nn.ReLU())
        self.card_embedding = nn.Embedding(card_vocab, card_dim, padding_idx=0)
        self.action_encoder = nn.Sequential(_mlp([action_size + card_dim] + [hidden] * depth), nn.ReLU())
        self.scorer = _mlp([3 * hidden, hidden, 1])
        self.value_head = _mlp([hidden, hidden // 2, 1])

    def forward(
        self, obs: torch.Tensor, features: torch.Tensor, card_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """obs [B, D], features [B, A, F], card_ids [B, A] (0 = padding).

        Returns masked logits [B, A] and value [B] in (0, 1).
        """
        h = self.state_encoder(obs)
        a = self.action_encoder(torch.cat([features, self.card_embedding(card_ids)], dim=-1))
        hb = h.unsqueeze(1).expand_as(a)
        logits = self.scorer(torch.cat([hb, a, hb * a], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(card_ids == 0, MASKED_LOGIT)
        value = torch.sigmoid(self.value_head(h)).squeeze(-1)
        return logits, value


def save(model: ActionScoringNet, path: Path, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename: a training server can die mid-save, and a torn file
    # would replace the last good checkpoint.
    partial = path.with_name(path.name + ".partial")
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "schema": "v3",
            "config": model.config,
            "model_state_dict": model.state_dict(),
            **extra,
        },
        partial,
    )
    partial.replace(path)


def load(path: str | Path) -> ActionScoringNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("architecture") != ARCHITECTURE:
        raise ValueError(f"{path} is not an {ARCHITECTURE} checkpoint")
    return from_checkpoint(ckpt)


def from_checkpoint(ckpt: dict) -> ActionScoringNet:
    model = ActionScoringNet(**ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


def grow_card_vocab(model: ActionScoringNet, card_vocab: int) -> None:
    """Extend the card embedding to ``card_vocab`` rows, keeping the trained ones.

    Base-game card ids stay fixed as cards are added after them, so a
    checkpoint trained on the base game keeps its card meanings; the new
    rows start untrained. Expansion ids can move, so this is not safe for a
    checkpoint trained with expansions.
    """
    old = model.card_embedding
    assert card_vocab >= old.num_embeddings, "a checkpoint cannot lose cards"
    if card_vocab == old.num_embeddings:
        return
    grown = nn.Embedding(card_vocab, old.embedding_dim, padding_idx=0)
    with torch.no_grad():
        grown.weight[: old.num_embeddings] = old.weight
    model.card_embedding = grown
    model.config["card_vocab"] = card_vocab


class ActionScoringAgent:
    """Greedy arena agent: argmax over the network's action scores."""

    def __init__(self, model: ActionScoringNet):
        self.model = model.eval()
        self.action_size = py7wonders.SevenWondersEnv.action_size_v3()

    def act(self, env: py7wonders.SevenWondersEnv, player: int) -> int:
        """Index into the full ``env.legal_actions(player)``."""
        canonical = plays_canonical(self.model)
        features, ids = env.action_features_v3(player, canonical=canonical)
        choice = 0 if len(ids) <= 1 else self._argmax(env, player, features, ids)
        if not canonical:
            return choice
        return env.legal_actions(player).index(env.legal_actions(player, canonical=True)[choice])

    def _argmax(self, env: py7wonders.SevenWondersEnv, player: int, features: list[float], ids: list[int]) -> int:
        obs = torch.tensor(env.observation_tensor_v3(player)).unsqueeze(0)
        feats = torch.tensor(np.asarray(features, np.float32).reshape(1, len(ids), self.action_size))
        card_ids = torch.tensor(np.asarray(ids, np.int64)).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(obs, feats, card_ids)
        return int(logits[0].argmax())


def plays_canonical(model: torch.nn.Module) -> bool:
    """Whether ``model`` chooses among one payment per play (see ActionScoringNet)."""
    return bool(model.config.get("canonical_payments", False))
