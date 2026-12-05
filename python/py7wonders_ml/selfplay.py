"""Self-play agent and game loop for policy/value training (Phase 12).

The neural agent uses a PyTorch policy network to select actions. During
self-play, all seats use the same network. Trajectories are collected with
final rewards and used for REINFORCE/A2C updates.
"""

import numpy as np
import torch
import py7wonders

from .env_utils import make_env, observation_tensor_for_model
from .model import PolicyValueNetwork


class NeuralAgent:
    """Selects actions using a PolicyValueNetwork with legal-action masking."""

    def __init__(self, model: PolicyValueNetwork, device: torch.device | None = None):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_env(
        cls,
        env: py7wonders.SevenWondersEnv,
        hidden: int = 256,
        device: torch.device | None = None,
    ) -> "NeuralAgent":
        """Build an agent whose model is sized to match ``env``'s schema."""
        model = PolicyValueNetwork.from_env(env, hidden=hidden)
        return cls(model, device=device)

    def choose_action(
        self,
        env: py7wonders.SevenWondersEnv,
        player: int,
        explore: bool = True,
        temperature: float = 1.0,
    ) -> int:
        """Return the index of the chosen action in the legal action list.

        Args:
            env: The game environment.
            player: Player seat index.
            explore: If True, sample from the policy; if False, argmax.
            temperature: Sampling temperature (higher = more exploration).
        """
        obs_tensor = observation_tensor_for_model(self.model, env, player)
        legal_actions = env.legal_actions(player=player)
        num_legal = len(legal_actions)

        if num_legal == 1:
            return 0

        obs = torch.from_numpy(np.array(obs_tensor, dtype=np.float32)).unsqueeze(0).to(self.device)
        legal_mask = torch.zeros(1, self.model.max_actions, dtype=torch.bool, device=self.device)
        legal_mask[0, :num_legal] = True

        with torch.no_grad():
            logits, value = self.model(obs)
            logits = logits.masked_fill(~legal_mask, -1e9)
            probs = torch.softmax(logits / temperature, dim=-1)
            # Zero out the padded positions explicitly
            probs = probs * legal_mask.float()
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        if explore:
            action_idx = torch.multinomial(probs, 1).item()
        else:
            action_idx = logits.argmax(dim=-1).item()

        return min(action_idx, num_legal - 1)

    def choose_action_batch(
        self,
        env: py7wonders.SevenWondersEnv,
        num_players: int,
        explore: bool = True,
        temperature: float = 1.0,
    ) -> list[int]:
        """Choose actions for all players in a turn."""
        return [
            self.choose_action(env, p, explore, temperature)
            for p in range(num_players)
        ]


def play_self_play_game(
    model: PolicyValueNetwork,
    players: int = 7,
    seed: int = 0,
    device: torch.device | None = None,
    explore: bool = True,
    temperature: float = 1.0,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Play one self-play game using the neural agent.

    Collects per-decision: (observation, action_index, num_legal, value_estimate).
    Returns the trajectory and final rewards.

    Expansion flags are forwarded to the environment when enabled.
    """
    env = make_env(
        players=players,
        seed=seed,
        leaders=leaders,
        cities=cities,
        armada=armada,
        edifice=edifice,
        babel=babel,
    )
    env.reset()
    agent = NeuralAgent(model, device)

    trajectory = []  # (player, obs_tensor, action_idx, num_legal, value)

    while not env.is_done():
        obs_tensors = []
        action_indices = []
        num_legals = []
        values = []
        players_this_turn = []

        for p in range(players):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                continue
            obs = observation_tensor_for_model(model, env, p)
            num_legal = len(legal)

            if num_legal <= 1:
                idx = 0
                val = 0.0
            else:
                obs_t = torch.from_numpy(
                    np.array(obs, dtype=np.float32)
                ).unsqueeze(0).to(agent.device)
                mask = torch.zeros(
                    1, model.max_actions, dtype=torch.bool, device=agent.device
                )
                mask[0, :num_legal] = True
                with torch.no_grad():
                    logits, val_t = model(obs_t)
                    logits = logits.masked_fill(~mask, -1e9)
                    probs = torch.softmax(logits / temperature, dim=-1)
                    probs = probs * mask.float()
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    if explore:
                        idx = torch.multinomial(probs, 1).item()
                    else:
                        idx = logits.argmax(dim=-1).item()
                    idx = min(idx, num_legal - 1)
                    val = val_t.item()

            obs_tensors.append(obs)
            action_indices.append(idx)
            num_legals.append(num_legal)
            values.append(val)
            players_this_turn.append(p)

        # Convert action indices to actual action tuples
        index_by_player = dict(zip(players_this_turn, action_indices))
        chosen_actions = []
        for p in range(players):
            legal = env.legal_actions(player=p)
            if not legal:  # seat sits this step out
                chosen_actions.append(None)
                continue
            idx = min(index_by_player[p], len(legal) - 1)
            chosen_actions.append(legal[idx])

        env.step(chosen_actions)

        for i, p in enumerate(players_this_turn):
            trajectory.append(
                (p, obs_tensors[i], action_indices[i], num_legals[i], values[i])
            )

    rewards = env.rewards()
    score_rewards = env.score_rewards()
    ranks = env.result()["ranks"] if env.result() else [0] * players

    return {
        "trajectory": trajectory,
        "rewards": rewards,
        "score_rewards": score_rewards,
        "ranks": ranks,
    }


def collect_self_play_batch(
    model: PolicyValueNetwork,
    num_games: int = 32,
    players: int = 7,
    base_seed: int = 0,
    device: torch.device | None = None,
    explore: bool = True,
    temperature: float = 1.0,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Play multiple self-play games and collect training data.

    Expansion flags are forwarded to each self-play game when enabled.

    Returns tensors ready for REINFORCE/A2C training:
        observations: (N, obs_size) float32
        actions: (N,) int64
        num_legal: list[int]
        values: (N,) float32 — predicted values
        returns: (N,) float32 — advantage-weighted rewards
        obs_size: int — observation tensor size for this expansion config
    """
    all_obs = []
    all_actions = []
    all_num_legal = []
    all_values = []
    all_returns = []
    all_players = []

    # Query the env for the schema size once so callers (e.g. the training
    # loop) know the exact tensor shape without hardcoding 369/510.
    sample_env = make_env(
        players=players, seed=0,
        leaders=leaders, cities=cities, armada=armada,
        edifice=edifice, babel=babel,
    )
    obs_size = sample_env.observation_size_current()

    for game_idx in range(num_games):
        seed = base_seed + game_idx * 9999
        result = play_self_play_game(
            model, players=players, seed=seed, device=device,
            explore=explore, temperature=temperature,
            leaders=leaders, cities=cities, armada=armada,
            edifice=edifice, babel=babel,
        )

        traj = result["trajectory"]
        rewards = result["rewards"]
        scores = result["score_rewards"]

        for (player, obs, action, num_legal, value) in traj:
            all_obs.append(obs)
            all_actions.append(action)
            all_num_legal.append(num_legal)
            all_values.append(value)
            all_players.append(player)
            # Return: use score reward normalised, or win/loss
            r = scores[player] if player < len(scores) else 0.0
            all_returns.append(r)

    return {
        "observations": np.array(all_obs, dtype=np.float32),
        "actions": np.array(all_actions, dtype=np.int64),
        "num_legal": all_num_legal,
        "values": np.array(all_values, dtype=np.float32),
        "returns": np.array(all_returns, dtype=np.float32),
        "players": all_players,
        "obs_size": obs_size,
    }
