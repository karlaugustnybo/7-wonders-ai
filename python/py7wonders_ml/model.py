"""Simple policy network for 7 Wonders (Phase 11).

A small MLP that maps observation tensors to action logits. The legal-action
mask is applied before softmax to produce a valid policy distribution.

Architecture per spec section 22: "Something from approximately 1M–20M parameters
may already be substantial." This simple MLP is intentionally small for the
bootstrap validation — a transformer can be added later.
"""

import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    """MLP policy: observation → action logits.

    The output size is `max_actions` (a fixed maximum). Legal-action masking
    is applied at inference to zero out illegal actions.
    """

    def __init__(self, obs_size: int, max_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max_actions),
        )
        self.obs_size = obs_size
        self.max_actions = max_actions

    @classmethod
    def from_env(cls, env, hidden: int = 256):
        """Create a model sized to match the given env's schema."""
        obs_size = env.observation_size_current()
        return cls(obs_size=obs_size, max_actions=512, hidden=hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch, max_actions)."""
        return self.net(obs)

    def predict(self, obs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        """Return log-probabilities over legal actions only.

        Args:
            obs: (batch, obs_size)
            legal_mask: (batch, max_actions) boolean
        Returns:
            log_probs: (batch, max_actions) with -inf for illegal actions
        """
        logits = self.forward(obs)
        logits = logits.masked_fill(~legal_mask, -1e9)
        return torch.log_softmax(logits, dim=-1)


class ValueNetwork(nn.Module):
    """Small value head: observation → expected reward."""

    def __init__(self, obs_size: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.obs_size = obs_size

    @classmethod
    def from_env(cls, env, hidden: int = 256):
        """Create a model sized to match the given env's schema."""
        obs_size = env.observation_size_current()
        return cls(obs_size=obs_size, hidden=hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class PolicyValueNetwork(nn.Module):
    """Shared backbone with policy and value heads (spec section 22)."""

    def __init__(self, obs_size: int, max_actions: int, hidden: int = 256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, max_actions)
        self.value_head = nn.Linear(hidden, 1)
        self.obs_size = obs_size
        self.max_actions = max_actions

    @classmethod
    def from_env(cls, env, hidden: int = 256):
        """Create a model sized to match the given env's schema."""
        obs_size = env.observation_size_current()
        return cls(obs_size=obs_size, max_actions=512, hidden=hidden)

    def forward(self, obs: torch.Tensor):
        features = self.backbone(obs)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value

    def predict_policy(self, obs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward(obs)
        logits = logits.masked_fill(~legal_mask, -1e9)
        return torch.log_softmax(logits, dim=-1)
