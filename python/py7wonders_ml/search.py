"""MCTS search prototype for 7 Wonders (Phase 14).

Implements Monte Carlo Tree Search with perfect information as a research
baseline. Uses state snapshot/restore for proper forward simulation.

The spec (section 14) says:

    "Initially it may be acceptable to experiment using perfect information
     strictly as a research baseline."

    Purpose: "Determine whether search materially improves playing strength."

NOTE: This agent sees all hands (perfect information). It is NOT a legitimate
playing agent — it exists only to measure whether search helps.

Expansion support: the agent accepts per-expansion flags (leaders, cities,
armada, edifice, babel) which (a) size the search horizon adaptively and
(b) are forwarded when environments are constructed during evaluation. The
Leader Recruitment phase introduced by the Leaders expansion is handled
explicitly in :meth:`MCTSAgent.choose_action`.
"""

import math
import numpy as np
import torch
import py7wonders

from .env_utils import make_env, observation_tensor_for_model
from .model import PolicyValueNetwork
from .selfplay import NeuralAgent


# Action kinds returned by ``env.legal_actions`` during the Leader Recruitment
# phase (Leaders expansion). Regular card-play phases return "build", "wonder",
# "discard", or "babel" instead.
LEADER_ACTION_KINDS = ("recruit", "discard_leader", "wonder_leader")


def _is_leader_recruitment_phase(legal) -> bool:
    """Detect the Leader Recruitment phase from the legal action tuples.

    The bindings do not expose the current phase directly, so we infer it from
    the shape of the legal actions: during recruitment the first element of
    each action tuple is one of :data:`LEADER_ACTION_KINDS`.
    """
    if not legal:
        return False
    first = legal[0]
    if not isinstance(first, (list, tuple)) or not first:
        return False
    return first[0] in LEADER_ACTION_KINDS


class MCTSAgent:
    """MCTS with state snapshot/restore and random rollouts.

    For each simulation:
    1. Snapshot the current state.
    2. The search player uses UCB1 to select an action.
    3. Other players use random actions.
    4. Simulate forward until game end (or depth limit).
    5. Record the final reward.
    6. Restore the snapshot and repeat.
    """

    def __init__(
        self,
        model: PolicyValueNetwork | None = None,
        device: torch.device | None = None,
        simulations: int = 50,
        exploration: float = 1.414,
        max_depth: int | None = None,
        use_neural_leaf: bool = False,
        leaders: bool = False,
        cities: bool = False,
        armada: bool = False,
        edifice: bool = False,
        babel: bool = False,
    ):
        self.model = model
        self.device = device or torch.device("cpu")
        self.simulations = simulations
        self.exploration = exploration
        # Expansion configuration. These size the search horizon and are
        # forwarded whenever the agent constructs environments of its own.
        self.leaders = leaders
        self.cities = cities
        self.armada = armada
        self.edifice = edifice
        self.babel = babel
        self.max_depth = self._compute_max_depth(max_depth)
        self.use_neural_leaf = use_neural_leaf and model is not None

    def _compute_max_depth(self, max_depth: int | None) -> int:
        """Derive the search horizon from the enabled expansions.

        Base game: 18 turns * 3 ages = 54 depth steps.
          * Cities/Armada extend each age by extra turns (+9 -> 63).
          * Leaders adds 3 recruitment phases (+3 -> 66).
          * Edifice/Babel add further phases (+3 -> 69 with all expansions).

        An explicit ``max_depth`` overrides the derived value.
        """
        if max_depth is not None:
            return max_depth
        depth = 54
        if self.cities or self.armada:
            depth += 9
        if self.leaders:
            depth += 3
        if self.edifice or self.babel:
            depth += 3
        return depth

    def choose_action(
        self,
        env: py7wonders.SevenWondersEnv,
        player: int,
    ) -> int:
        """Run MCTS and return the best action index.

        Works in both card-play phases and the Leader Recruitment phase. In
        the latter, ``env.legal_actions`` returns leader action tuples and the
        same index-based search selects among them; ``env.step`` routes the
        chosen tuples through the leader-advancement path automatically.
        """
        legal = env.legal_actions(player=player)
        if len(legal) <= 1:
            return 0

        if _is_leader_recruitment_phase(legal):
            # Leader Recruitment phase: select among leader action tuples
            # ("recruit"/"discard_leader"/"wonder_leader", ...). The MCTS
            # treats them uniformly as indices into the legal list.
            return self._mcts_select(env, player, legal)

        # Regular card-play phase: select among card action tuples.
        return self._mcts_select(env, player, legal)

    def _mcts_select(
        self,
        env: py7wonders.SevenWondersEnv,
        player: int,
        legal,
    ) -> int:
        """Core UCB1 search over the provided legal action list.

        ``legal`` is the search player's legal actions for the current phase
        (either card or leader actions); the index returned maps directly
        back into this list.
        """
        num_legal = len(legal)

        # Track action statistics
        action_values = np.zeros(num_legal, dtype=np.float64)
        action_visits = np.zeros(num_legal, dtype=np.int32)
        rng = np.random.default_rng()

        # Snapshot the current state
        snapshot = env.snapshot()

        for sim in range(self.simulations):
            # UCB1 selection
            if action_visits.min() == 0:
                action_idx = int(np.argmin(action_visits))
            else:
                total_visits = action_visits.sum()
                ucb = (
                    action_values / np.maximum(action_visits, 1)
                    + self.exploration * np.sqrt(math.log(total_visits) / action_visits)
                )
                action_idx = int(np.argmax(ucb))

            # Restore state and simulate this action
            env.restore(snapshot)

            # Build joint action: search player uses chosen action, others random
            chosen = []
            for p in range(env.num_players):
                p_legal = env.legal_actions(player=p)
                if not p_legal:  # seat sits this step out
                    chosen.append(None)
                    continue
                if p == player:
                    idx = min(action_idx, len(p_legal) - 1)
                else:
                    idx = int(rng.integers(len(p_legal)))
                chosen.append(p_legal[idx])

            env.step(chosen)

            # Continue with random rollouts until game end or depth limit
            depth = 1
            while not env.is_done() and depth < self.max_depth:
                chosen = []
                for p in range(env.num_players):
                    p_legal = env.legal_actions(player=p)
                    if not p_legal:  # seat sits this step out
                        chosen.append(None)
                        continue
                    idx = int(rng.integers(len(p_legal)))
                    chosen.append(p_legal[idx])
                env.step(chosen)
                depth += 1

            # Evaluate outcome
            if env.is_done():
                rewards = env.rewards()
                value = rewards[player] if player < len(rewards) else 0.0
                # Convert win/loss to [-1, 1]
                value = value * 2 - 1
            elif self.use_neural_leaf:
                obs = observation_tensor_for_model(self.model, env, player)
                obs_t = torch.from_numpy(
                    np.array(obs, dtype=np.float32)
                ).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    _, val = self.model(obs_t)
                value = val.item()
            else:
                # Use score as value
                score_r = env.score_rewards()
                value = (score_r[player] / 30.0) if player < len(score_r) else 0.0

            action_values[action_idx] += value
            action_visits[action_idx] += 1

        # Restore original state
        env.restore(snapshot)

        # Return most visited action
        return int(np.argmax(action_visits))


def evaluate_mcts_vs_neural_vs_random(
    model: PolicyValueNetwork | None = None,
    players: int = 3,
    num_games: int = 20,
    seed: int = 0,
    device: torch.device | None = None,
    mcts_simulations: int = 30,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Compare MCTS vs neural vs random at the same table.

    Expansion flags are forwarded to every environment created for the
    matches and to the :class:`MCTSAgent` so its search horizon matches the
    enabled expansions.
    """
    device = device or torch.device("cpu")

    # Query the env for the schema size matching this expansion config. The
    # model is served a tensor matching its own obs_size (model-driven), so no
    # hardcoded 369/510 is needed here — this is for diagnostics.
    sample_env = make_env(
        players=players, seed=0,
        leaders=leaders, cities=cities, armada=armada,
        edifice=edifice, babel=babel,
    )
    obs_size = sample_env.observation_size_current()

    mcts_agent = MCTSAgent(
        model,
        device,
        simulations=mcts_simulations,
        leaders=leaders,
        cities=cities,
        armada=armada,
        edifice=edifice,
        babel=babel,
    )
    neural_agent = NeuralAgent(model, device) if model else None
    rng = np.random.default_rng(seed)

    results = {"mcts": [], "neural": [], "random": []}
    wins = {"mcts": 0, "neural": 0, "random": 0}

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

        mcts_seat = game_idx % players
        neural_seat = (game_idx + 1) % players

        while not env.is_done():
            chosen = []
            for p in range(players):
                legal = env.legal_actions(player=p)
                if not legal:  # seat sits this step out
                    chosen.append(None)
                    continue
                if p == mcts_seat:
                    idx = mcts_agent.choose_action(env, p)
                elif p == neural_seat and neural_agent:
                    idx = neural_agent.choose_action(env, p, explore=False)
                else:
                    idx = int(rng.integers(len(legal)))
                chosen.append(legal[min(idx, len(legal) - 1)])
            env.step(chosen)

        result = env.result()
        ranks = result["ranks"]
        scores = result["scores"]

        results["mcts"].append(scores[mcts_seat])
        if neural_seat < players:
            results["neural"].append(scores[neural_seat])
        for p in range(players):
            if p != mcts_seat and p != neural_seat:
                results["random"].append(scores[p])
                break

        if ranks[mcts_seat] == 1:
            wins["mcts"] += 1
        if neural_seat < players and ranks[neural_seat] == 1:
            wins["neural"] += 1
        for p in range(players):
            if p != mcts_seat and p != neural_seat and ranks[p] == 1:
                wins["random"] += 1
                break

    total = num_games
    return {
        "mcts_win_rate": wins["mcts"] / total,
        "neural_win_rate": wins["neural"] / total,
        "random_win_rate": wins["random"] / total,
        "mcts_avg_score": np.mean(results["mcts"]),
        "neural_avg_score": np.mean(results["neural"]),
        "random_avg_score": np.mean(results["random"]),
        "games": total,
        "obs_size": obs_size,
    }


def batched_mcts_search(
    states: list,
    model: PolicyValueNetwork | None = None,
    simulations: int = 50,
    device: torch.device | None = None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
) -> list:
    """Run MCTS on a batch of states (Phase 15 stub).

    In the full implementation, this would batch neural inference across
    multiple search trees for GPU efficiency.
    """
    results = []
    for state in states:
        # Restore state, run MCTS, collect action
        results.append(None)  # placeholder
    return results
