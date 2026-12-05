"""Retired positional-head networks, kept only so old checkpoints still load.

These score a fixed slot per legal-action *index*, whose meaning shifts with
the legal-action order; under the Second Edition rules a state can have 300+
legal actions. New work uses ``action_net.ActionScoringNet``. The trainers
that produced these checkpoints are archived in ``.retired/`` at the repo root.

``benchmark.load_checkpoint_model`` picks the class from the checkpoint's
``architecture`` field ("residual" or "v2"); the layer names here must not
change, or those state dicts stop loading.
"""

import torch
import torch.nn as nn


class PolicyValueNetworkV2(nn.Module):
    """MLP backbone with LayerNorm (checkpoints saved with architecture="v2")."""

    def __init__(self, obs_size: int, max_actions: int, hidden: int = 512, n_layers: int = 3):
        super().__init__()
        layers = [nn.Linear(obs_size, hidden), nn.LayerNorm(hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU()]
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(hidden, max_actions)
        self.value_head = nn.Linear(hidden, 1)
        self.obs_size = obs_size
        self.max_actions = max_actions

    def forward(self, obs: torch.Tensor):
        features = self.backbone(obs)
        return self.policy_head(features), self.value_head(features).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = torch.relu(self.ln1(self.fc1(x)))
        x = self.ln2(self.fc2(x))
        return torch.relu(x + residual)


class ResidualNetwork(nn.Module):
    """Residual MLP from the AlphaZero experiments (architecture="residual")."""

    def __init__(self, obs_size: int, max_actions: int = 512, hidden: int = 512, n_blocks: int = 4):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(obs_size, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.blocks = nn.ModuleList([ResidualBlock(hidden) for _ in range(n_blocks)])
        self.policy_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, max_actions))
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.obs_size = obs_size
        self.max_actions = max_actions
        self.hidden = hidden
        self.n_blocks = n_blocks

    def forward(self, obs: torch.Tensor):
        x = self.input_proj(obs)
        for block in self.blocks:
            x = block(x)
        return self.policy_head(x), self.value_head(x).squeeze(-1)
