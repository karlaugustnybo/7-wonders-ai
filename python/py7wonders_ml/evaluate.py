"""Evaluation suite for neural agents (Phase 13).

Pits a neural agent against random/greedy/heuristic baselines and tracks:
win rate, average rank, average score.
"""

import numpy as np
import torch

from .env_utils import make_env
from .model import PolicyValueNetwork
from .selfplay import NeuralAgent


def model_from_checkpoint(
    checkpoint_path: str,
    players: int = 3,
    seed: int = 0,
    hidden: int = 256,
    device: torch.device | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
) -> PolicyValueNetwork:
    """Load a PolicyValueNetwork from a checkpoint, sized to match an env.

    Creates an env with the given expansion flags, queries
    ``observation_size_current()`` for the correct obs_size, and constructs
    the model accordingly. If the checkpoint stores ``obs_size``/``max_actions``
    (as written by the training loops), those are preferred so a checkpoint
    is reconstructed exactly.
    """
    ckpt = torch.load(checkpoint_path, weights_only=False)
    env = make_env(
        players=players, seed=seed,
        leaders=leaders, cities=cities, armada=armada,
        edifice=edifice, babel=babel,
    )
    obs_size = ckpt.get("obs_size", env.observation_size_current())
    max_actions = ckpt.get("max_actions", 512)
    model = PolicyValueNetwork(obs_size=obs_size, max_actions=max_actions, hidden=hidden)
    model.load_state_dict(ckpt["model_state_dict"])
    if device is not None:
        model.to(device)
    model.eval()
    return model


def evaluate_neural_vs_baseline(
    model: PolicyValueNetwork,
    baseline: str = "random",
    players: int = 7,
    num_games: int = 100,
    seed: int = 0,
    device: torch.device | None = None,
    neural_seats: int | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Evaluate a neural agent against a baseline agent.

    Args:
        model: The trained policy/value network.
        baseline: "random", "greedy", or "heuristic".
        players: Number of players per game.
        num_games: Number of evaluation games.
        seed: Base RNG seed.
        neural_seats: ``players`` or None seats the network everywhere (the
            baseline is then unused); any other value seats one network,
            rotating with the deal, against the baseline.
        leaders, cities, armada, edifice, babel: expansion flags forwarded to
            the environment when enabled.

    Returns:
        Dict with win_rate, avg_rank, avg_score for the neural agent.
    """
    if baseline not in ("random", "greedy", "heuristic"):
        raise ValueError(f"unknown baseline {baseline!r}")
    device = device or torch.device("cpu")
    if neural_seats is None:
        neural_seats = players

    # Query the env for the schema size of this expansion config. The neural
    # agent is served a tensor matching the model's own obs_size (model-driven),
    # so this is informational / for the returned result rather than a gate.
    _schema_env = make_env(
        players=players, seed=0,
        leaders=leaders, cities=cities, armada=armada,
        edifice=edifice, babel=babel,
    )
    env_obs_size = _schema_env.observation_size_current()

    agent = NeuralAgent(model, device)
    agent.model.eval()
    rng = np.random.default_rng(seed)

    neural_wins = 0
    neural_ranks = []
    neural_scores = []
    total_games = 0

    for game_idx in range(num_games):
        game_seed = seed + game_idx * 31337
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

        neural_seat = game_idx % players  # rotate the neural seat

        while not env.is_done():
            chosen = []
            for p in range(players):
                legal = env.legal_actions(player=p)
                if not legal:  # seat sits this step out
                    chosen.append(None)
                    continue
                if p == neural_seat or neural_seats == players:
                    idx = agent.choose_action(env, p, explore=False)
                    chosen.append(legal[idx])
                else:
                    idx = env.builtin_action_index(baseline, p, int(rng.integers(2**63)))
                    chosen.append(legal[idx])
            env.step(chosen)

        result = env.result()
        ranks = result["ranks"]
        scores = result["scores"]

        if neural_seats == players:
            winner = result["winner"]
            if ranks[winner] == 1:
                neural_wins += 1
            neural_ranks.append(1)
            neural_scores.append(scores[winner])
        else:
            neural_ranks.append(ranks[neural_seat])
            neural_scores.append(scores[neural_seat])
            if ranks[neural_seat] == 1:
                neural_wins += 1

        total_games += 1

    return {
        "win_rate": neural_wins / total_games if total_games > 0 else 0.0,
        "avg_rank": np.mean(neural_ranks) if neural_ranks else 0.0,
        "avg_score": np.mean(neural_scores) if neural_scores else 0.0,
        "games": total_games,
        "obs_size": env_obs_size,
    }


def evaluate_agent(
    model: PolicyValueNetwork,
    players: int = 7,
    num_games: int = 50,
    seed: int = 0,
    device: torch.device | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Evaluate a neural agent vs random baseline.

    Returns (win_rate, avg_rank, avg_score) for the neural seat.
    """
    result = evaluate_neural_vs_baseline(
        model, baseline="random", players=players,
        num_games=num_games, seed=seed, device=device,
        neural_seats=1,
        leaders=leaders, cities=cities, armada=armada,
        edifice=edifice, babel=babel,
    )
    return result["win_rate"], result["avg_rank"], result["avg_score"]


def evaluate_all_baselines(
    model: PolicyValueNetwork,
    players: int = 7,
    num_games: int = 100,
    seed: int = 0,
    device: torch.device | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Evaluate neural agent against all baselines."""
    results = {}
    for baseline in ["random", "greedy", "heuristic"]:
        r = evaluate_neural_vs_baseline(
            model, baseline=baseline, players=players,
            num_games=num_games, seed=seed, device=device,
            neural_seats=1,
            leaders=leaders, cities=cities, armada=armada,
            edifice=edifice, babel=babel,
        )
        results[baseline] = r
        print(
            f"vs {baseline:10s}: "
            f"win_rate={r['win_rate']:.3f} "
            f"avg_rank={r['avg_rank']:.2f} "
            f"avg_score={r['avg_score']:.1f}"
        )
    return results
