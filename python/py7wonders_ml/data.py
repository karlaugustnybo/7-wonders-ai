"""Generate game trajectories for supervised bootstrapping (Phase 11).

Plays games step-by-step using a simple Python-side action selection policy
(random or heuristic), recording (observation, action_index) pairs for training
a policy network to imitate.

This validates the full Rust → Python pipeline: observation tensors, action
tensors, legal-action masks, and reward computation.
"""

import numpy as np

from .env_utils import make_env, observation_tensor


def play_and_collect(
    num_games: int = 100,
    players: int = 7,
    seed: int = 0,
    rng: np.random.Generator | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Play games step-by-step, collecting (observation, action_index) pairs.

    Uses random action selection (uniform over legal actions). This is
    sufficient for Phase 11 — the goal is pipeline validation, not strength.

    Expansion flags (``leaders``, ``cities``, ``armada``, ``edifice``,
    ``babel``) are forwarded to the environment when enabled.

    Returns a dict with:
        observations: (N, obs_size) float32
        action_indices: (N,) int64 — index of chosen action in legal list
        num_legal: list[int] — number of legal actions at each decision
        rewards: (N,) float32 — final reward for the deciding player
        obs_size: int — the observation tensor size for this expansion config
            (queried from the env via ``observation_size_current()`` so
            downstream code knows the exact tensor shape)
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    all_obs = []
    all_actions = []
    all_num_legal = []
    all_rewards = []
    obs_size = None

    for game_idx in range(num_games):
        game_seed = seed + game_idx * 7777
        env = make_env(
            players=players,
            seed=game_seed,
            leaders=leaders,
            cities=cities,
            armada=armada,
            edifice=edifice,
            babel=babel,
        )
        env.reset()
        # Query the env for the schema size matching this configuration.
        if obs_size is None:
            obs_size = env.observation_size_current()

        game_obs = []
        game_actions = []
        game_num_legal = []
        game_players = []

        while not env.is_done():
            # For each player, pick a random legal action
            chosen = []
            for p in range(players):
                legal = env.legal_actions(player=p)
                if not legal:  # seat sits this step out
                    chosen.append(None)
                    continue
                obs = observation_tensor(
                    env, p,
                    leaders=leaders, cities=cities, armada=armada,
                    edifice=edifice, babel=babel,
                )
                idx = int(rng.integers(len(legal)))
                chosen.append(legal[idx])
                game_obs.append(obs)
                game_actions.append(idx)
                game_num_legal.append(len(legal))
                game_players.append(p)

            env.step(chosen)

        # Final rewards
        rewards = env.rewards()
        for i, p in enumerate(game_players):
            all_obs.append(game_obs[i])
            all_actions.append(game_actions[i])
            all_num_legal.append(game_num_legal[i])
            all_rewards.append(rewards[p] if p < len(rewards) else 0.0)

    return {
        "observations": np.array(all_obs, dtype=np.float32),
        "action_indices": np.array(all_actions, dtype=np.int64),
        "num_legal": all_num_legal,
        "rewards": np.array(all_rewards, dtype=np.float32),
        "obs_size": obs_size,
    }
