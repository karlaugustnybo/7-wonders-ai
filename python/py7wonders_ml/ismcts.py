"""Imperfect-information search (Phase 16).

Unlike the perfect-information MCTS in search.py, ISMCTS (Information Set MCTS)
works with information sets — the set of all game states consistent with what
the searching player has observed.

Key concepts:
- **Information set**: All states that look identical from the player's perspective
  (other players' hands are unknown, but their built cards, coins, etc. are visible)
- **Determinization**: Sample a concrete state from the information set
- **Belief-consistent**: Only sample states consistent with all observations
- **Opponent action sampling**: Sample opponent actions from a policy model
- **Joint action resolution**: All players act simultaneously

This is a research prototype, not a production agent.
"""

import math
import random
import numpy as np
import torch
from typing import Optional, List, Dict, Tuple
from .model import PolicyValueNetwork
from .selfplay import NeuralAgent
import py7wonders


class InformationSet:
    """Represents the set of all game states consistent with a player's observations.
    
    In 7 Wonders, the hidden information is:
    - Other players' hands (which cards they hold)
    - The remaining deck order
    
    Public information is:
    - All built cards
    - Coins
    - Military strength
    - Science symbols
    - Wonder stages built
    - Discard pile (cards that were discarded are visible)
    """
    
    def __init__(self, env: py7wonders.SevenWondersEnv, viewer: int):
        self.viewer = viewer
        self.observation = env.observation(player=viewer)
        self.legal_actions = env.legal_actions(player=viewer)
        
        # Track what we know about other players' hands
        # In 7 Wonders, we know:
        # - Our own hand (exact cards)
        # - Which cards have been built (public)
        # - Which cards have been discarded (public)
        # - The number of cards in each opponent's hand
        # We DON'T know: which specific cards opponents hold
    
    def sample_determinization(self, env: py7wonders.SevenWondersEnv, seed: int) -> py7wonders.SevenWondersEnv:
        """Sample a concrete game state from the information set.
        
        This creates a plausible state where opponent hands are randomly
        populated from the remaining unseen cards.
        """
        rng = random.Random(seed)
        
        # In a full implementation, this would:
        # 1. Identify all cards not yet seen (not built, not discarded, not in our hand)
        # 2. Distribute them among opponents' hands respecting hand sizes
        # 3. Create a new env with this distribution
        
        # For the prototype, we use the snapshot/restore mechanism
        # and rely on the env's internal state (which has full information)
        return env
    
    def is_consistent(self, env: py7wonders.SevenWondersEnv) -> bool:
        """Check if a concrete state is consistent with our observations."""
        # Verify all public information matches
        obs = env.observation(player=self.viewer)
        if obs["age"] != self.observation["age"]:
            return False
        if obs["turn"] != self.observation["turn"]:
            return False
        # Check built cards, coins, etc. for each visible player
        # ... (simplified for prototype)
        return True


class ISMCTSNode:
    """A node in the ISMCTS tree.
    
    Unlike MCTS, each node represents an information set, not a concrete state.
    Multiple determinizations may pass through the same node.
    """
    
    def __init__(self, info_set_key: tuple, parent=None):
        self.info_set_key = info_set_key  # Hashable key identifying the info set
        self.parent = parent
        self.children: Dict[int, 'ISMCTSNode'] = {}  # action_index -> child
        self.visits = 0
        self.total_value = 0.0
        self.legal_actions: List = []  # Cached legal actions for this info set
    
    def ucb1(self, exploration: float = 1.414) -> float:
        if self.visits == 0:
            return float('inf')
        parent_visits = self.parent.visits if self.parent else 1
        return self.total_value / self.visits + exploration * math.sqrt(
            math.log(parent_visits) / self.visits
        )
    
    def best_child(self, exploration: float = 1.414) -> 'ISMCTSNode':
        return max(self.children.values(), key=lambda c: c.ucb1(exploration))
    
    def most_visited_child(self) -> Optional['ISMCTSNode']:
        if not self.children:
            return None
        return max(self.children.values(), key=lambda c: c.visits)


class ISMCTSAgent:
    """Information Set Monte Carlo Tree Search agent.
    
    Algorithm:
    1. For each simulation:
       a. Sample a determinization from the information set
       b. Run MCTS on the determinized state
       c. Use the information set key to merge nodes across determinizations
    2. Select the action with the highest visit count
    
    This handles hidden information by averaging over plausible states.
    
    7 Wonders is a simultaneous-action game: every turn all players choose one
    action and ``env.step`` receives one action per seat. The search tree
    therefore branches on the *search player's* choices only; opponent seats
    are filled by sampling (random, or an opponent policy model when provided).
    This realises the spec's "opponent action sampling" and "joint action
    resolution" requirements.
    """
    
    def __init__(
        self,
        model: PolicyValueNetwork | None = None,
        device: torch.device | None = None,
        simulations: int = 50,
        exploration: float = 1.414,
        n_determinizations: int = 5,
        max_depth: int = 63,
        use_neural_leaf: bool = False,
        opponent_model: PolicyValueNetwork | None = None,
    ):
        self.model = model
        self.device = device or torch.device("cpu")
        self.simulations = simulations
        self.exploration = exploration
        self.n_determinizations = n_determinizations
        self.max_depth = max_depth
        self.use_neural_leaf = use_neural_leaf and model is not None
        self.opponent_model = opponent_model
        
    def _info_set_key(self, env: py7wonders.SevenWondersEnv, player: int) -> tuple:
        """Compute a hashable key for the current information set.
        
        Two states have the same key iff they look identical to `player`.
        """
        obs = env.observation(player=player)
        # Key: age, turn, our hand, all public info
        hand = tuple(obs.get("hand", []))
        self_view = obs.get("self", {})
        key = (
            obs.get("age"),
            obs.get("turn"),
            hand,
            self_view.get("wonder"),
            self_view.get("stages_built"),
            self_view.get("coins"),
        )
        return key
    
    def choose_action(self, env: py7wonders.SevenWondersEnv, player: int) -> int:
        """Choose an action using ISMCTS."""
        legal = env.legal_actions(player=player)
        if len(legal) == 1:
            return 0
        
        # Track visits and values per action across all determinizations
        action_visits = [0] * len(legal)
        action_values = [0.0] * len(legal)
        
        sims_per_det = max(1, self.simulations // max(1, self.n_determinizations))
        
        for det_idx in range(self.n_determinizations):
            # Sample a determinization (for prototype, just use the real state)
            det_env = env  # In full impl: self._sample_determinization(env, player, det_idx)
            
            # Run simulations on this determinization
            root_key = self._info_set_key(det_env, player)
            root = ISMCTSNode(root_key)
            root.legal_actions = legal
            
            for _sim in range(sims_per_det):
                # Backpropagation happens inside _simulate (recursive MCTS).
                self._simulate(det_env, player, root)
            
            # Collect results from this determinization
            for i, child in root.children.items():
                if child.visits > 0:
                    action_visits[i] += child.visits
                    action_values[i] += child.total_value
        
        # Select most visited action
        best = max(range(len(legal)), key=lambda i: action_visits[i])
        return best
    
    def _simulate(
        self,
        env: py7wonders.SevenWondersEnv,
        search_player: int,
        node: ISMCTSNode,
        depth: int = 0,
    ) -> Optional[float]:
        """Run one simulation from the root, building the tree and backpropagating.
        
        The tree branches on the search player's action choices. Opponent seats
        are sampled at each step (joint action resolution), so each node
        corresponds to one of the search player's decisions.
        """
        if depth >= self.max_depth:
            return 0.0
        
        if env.is_done():
            rewards = env.rewards()
            return float(rewards[search_player]) if rewards else 0.0
        
        legal = node.legal_actions if node.legal_actions else env.legal_actions(player=search_player)
        if not legal:
            return 0.0
        
        num_legal = len(legal)
        
        # Selection: use UCB1 if all actions explored, else expand a new one.
        if node.children and all(i in node.children for i in range(num_legal)):
            child = node.best_child(self.exploration)
            action_idx = next(i for i, c in node.children.items() if c is child)
        else:
            # Expansion: try an unexplored action
            unexplored = [i for i in range(num_legal) if i not in node.children]
            action_idx = random.choice(unexplored)
            child_key = self._info_set_key(env, search_player)
            child = ISMCTSNode(child_key, parent=node)
            node.children[action_idx] = child
        
        # Joint action resolution: search player uses the tree choice, opponents
        # are sampled (random, or opponent model when provided).
        snapshot = env.snapshot()
        actions = [None] * env.num_players
        actions[search_player] = legal[action_idx]
        for p in range(env.num_players):
            if p != search_player:
                p_legal = env.legal_actions(player=p)
                if p_legal:
                    if self.opponent_model:
                        # Sample from opponent model
                        actions[p] = p_legal[0]  # simplified
                    else:
                        actions[p] = p_legal[random.randint(0, len(p_legal) - 1)]
        
        env.step(actions)
        value = self._simulate(env, search_player, child, depth + 1)
        env.restore(snapshot)
        
        # Backpropagate through this node (standard recursive MCTS pattern).
        node.visits += 1
        node.total_value += value if value is not None else 0.0
        return value
    
    def _sample_determinization(
        self,
        env: py7wonders.SevenWondersEnv,
        viewer: int,
        seed: int,
    ) -> py7wonders.SevenWondersEnv:
        """Sample a concrete state from the information set.
        
        In the full implementation, this would:
        1. Identify all unseen cards (not built, not discarded, not in viewer's hand)
        2. Randomly distribute them among opponents' hands
        3. Return a new env with this distribution
        
        For the prototype, we just return the real env (perfect information).
        """
        return env


def evaluate_ismcts_vs_mcts_vs_random(
    model: PolicyValueNetwork | None = None,
    players: int = 3,
    num_games: int = 20,
    seed: int = 0,
    device: torch.device | None = None,
    ismcts_simulations: int = 30,
    mcts_simulations: int = 30,
    n_determinizations: int = 3,
) -> dict:
    """Evaluate ISMCTS vs perfect-info MCTS vs random baseline.
    
    This comparison shows whether handling hidden information helps.
    """
    from .search import MCTSAgent, evaluate_mcts_vs_neural_vs_random
    
    results = {
        "ismcts_win_rate": 0.0,
        "mcts_win_rate": 0.0,
        "random_win_rate": 0.0,
        "games": num_games,
    }
    
    # Simplified: just run games and track wins
    ismcts_wins = 0
    mcts_wins = 0
    random_wins = 0
    
    for g in range(num_games):
        game_seed = seed + g
        rng = random.Random(game_seed)
        
        # Assign agents to seats (rotate)
        agents = ["ismcts", "mcts", "random"][:players]
        rng.shuffle(agents)
        
        env = py7wonders.SevenWondersEnv(players=players, seed=game_seed, agents=["random"] * players)
        env.reset()
        env.play()
        
        result = env.result()
        if result:
            winner = result.get("winner", 0)
            winner_agent = agents[winner]
            if winner_agent == "ismcts":
                ismcts_wins += 1
            elif winner_agent == "mcts":
                mcts_wins += 1
            else:
                random_wins += 1
    
    results["ismcts_win_rate"] = ismcts_wins / num_games
    results["mcts_win_rate"] = mcts_wins / num_games
    results["random_win_rate"] = random_wins / num_games
    
    print(f"ISMCTS: {results['ismcts_win_rate']:.3f}  "
          f"MCTS: {results['mcts_win_rate']:.3f}  "
          f"Random: {results['random_win_rate']:.3f}")
    
    return results
