"""Interpretability infrastructure (Phase 24).

Tools for analysing trained policies and game trajectories:

* :class:`DecisionRecorder` — sample games and store per-decision records.
* :class:`CardValueAnalyzer` — which cards are picked most/least and their value.
* :class:`CounterfactualAnalyzer` — "what if a different action was taken".
* :class:`PolicySensitivity` — how stable the policy is to small perturbations.
* :class:`TrajectoryClusterer` — cluster game trajectories by strategy.
* :class:`TrajectoryAnalyzer` — track how games evolve over turns.

Implemented with only numpy + torch (no sklearn/scipy dependency): k-means and
statistics are written inline.
"""

import json
import math
import os

import numpy as np
import torch

from .env_utils import make_env


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _to_jsonable(obj):
    """Recursively convert numpy/torch scalars and tuples to JSON-safe types."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return list(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (torch.Tensor,)):
        return obj.detach().cpu().tolist()
    return obj


def _action_card_id(action):
    """Return the card id referenced by an action tuple, or None."""
    if action is None or not isinstance(action, (list, tuple)) or len(action) < 2:
        return None
    kind = action[0]
    if kind in ("build", "wonder", "discard"):
        try:
            return int(action[1])
        except (TypeError, ValueError):
            return None
    return None


def _action_type(action):
    if isinstance(action, (list, tuple)) and action:
        return action[0]
    return "?"


# ---------------------------------------------------------------------------
# Decision recording
# ---------------------------------------------------------------------------

class DecisionRecorder:
    """Records decisions from games for analysis.

    A *game record* is a dict::

        {
            "players": int,
            "seed": int,
            "expansions": {...},
            "wonders": [int, ...],
            "scores": [int, ...],
            "ranks": [int, ...],
            "winner": int,
            "breakdowns": [{...}, ...],
            "decisions": [
                {
                    "player", "age", "turn", "hand", "legal_actions",
                    "chosen_idx", "action", "action_type", "card_id",
                    "num_legal", "policy", "value", "player_state",
                    "final_score", "final_rank", "won",
                }, ...
            ],
        }

    Use :meth:`play_and_record` to play a game with an agent and store it, or
    :meth:`record_game` to store a pre-built game record.
    """

    def __init__(self, model=None, device: torch.device | None = None):
        self.model = model
        self.device = device or torch.device("cpu")
        self.games = []

    # -- collection --------------------------------------------------------

    def _player_state(self, env, player):
        """Compact summary of a player's public state at a decision point."""
        view = env.observation(player=player)
        self_view = view.get("self", {})
        return {
            "coins": self_view.get("coins", 0),
            "military_strength": self_view.get("military_strength", 0),
            "military_tokens": self_view.get("military_tokens", 0),
            "science_counts": list(self_view.get("science_counts", [])),
            "science_wildcards": self_view.get("science_wildcards", 0),
            "num_built": len(self_view.get("built_cards", [])),
            "wonder_stages_built": self_view.get("stages_built", 0),
        }

    def _policy_and_value(self, env, player, num_legal):
        """Return (policy_probs over legal actions, value estimate) or None."""
        if self.model is None or num_legal <= 1:
            return None, None
        obs = env.observation_tensor(player=player)
        obs_t = torch.from_numpy(np.array(obs, dtype=np.float32)).unsqueeze(0).to(self.device)
        mask = torch.zeros(1, self.model.max_actions, dtype=torch.bool, device=self.device)
        mask[0, :num_legal] = True
        with torch.no_grad():
            logits, val = self.model(obs_t)
            logits = logits.masked_fill(~mask, -1e9)
            probs = torch.softmax(logits, dim=-1)
            probs = probs * mask.float()
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs[0, :num_legal].cpu().tolist(), float(val.item())

    def play_and_record(
        self,
        players: int = 7,
        seed: int = 0,
        agent=None,
        leaders: bool = False,
        cities: bool = False,
        armada: bool = False,
        edifice: bool = False,
        babel: bool = False,
        rng: np.random.Generator | None = None,
    ):
        """Play one game with ``agent`` (or random) and store its record.

        ``agent`` may be any object with ``choose_action(env, player)`` (e.g.
        a :class:`py7wonders_ml.selfplay.NeuralAgent`). If None, actions are
        chosen uniformly at random.
        """
        rng = rng or np.random.default_rng(seed)
        env = make_env(
            players=players, seed=seed,
            leaders=leaders, cities=cities, armada=armada,
            edifice=edifice, babel=babel,
        )
        env.reset()

        decisions = []
        age = env.age
        turn = env.turn

        while not env.is_done():
            age = env.age
            turn = env.turn
            chosen = []
            turn_records = []

            for p in range(players):
                legal = env.legal_actions(player=p)
                if not legal:  # seat sits this step out
                    chosen.append(None)
                    continue
                num_legal = len(legal)
                hand = env.hand(p)
                policy, value = self._policy_and_value(env, p, num_legal)

                if agent is not None and num_legal > 1:
                    idx = agent.choose_action(env, p, explore=False)
                    idx = min(int(idx), num_legal - 1)
                else:
                    idx = int(rng.integers(num_legal))

                action = legal[idx]
                chosen.append(action)
                turn_records.append({
                    "player": p,
                    "age": age,
                    "turn": turn,
                    "hand": list(hand),
                    "legal_actions": [list(a) for a in legal],
                    "chosen_idx": idx,
                    "action": list(action),
                    "action_type": _action_type(action),
                    "card_id": _action_card_id(action),
                    "num_legal": num_legal,
                    "policy": policy,
                    "value": value,
                    "player_state": self._player_state(env, p),
                })

            env.step(chosen)
            decisions.extend(turn_records)

        result = env.result()
        scores = list(result["scores"]) if result else [0] * players
        ranks = list(result["ranks"]) if result else [0] * players
        winner = result["winner"] if result else 0
        breakdowns = []
        if result and "breakdowns" in result:
            for bd in result["breakdowns"]:
                breakdowns.append({k: bd[k] for k in bd})

        wonders = []
        for p in range(players):
            view = env.observation(player=p)
            wonders.append(view.get("self", {}).get("wonder", 0))

        # Backfill final outcome into each decision.
        for d in decisions:
            p = d["player"]
            d["final_score"] = int(scores[p]) if p < len(scores) else 0
            d["final_rank"] = int(ranks[p]) if p < len(ranks) else 0
            d["won"] = bool(ranks[p] == 1) if p < len(ranks) else False

        game_data = {
            "players": players,
            "seed": seed,
            "expansions": {
                "leaders": leaders, "cities": cities, "armada": armada,
                "edifice": edifice, "babel": babel,
            },
            "wonders": wonders,
            "scores": scores,
            "ranks": ranks,
            "winner": winner,
            "breakdowns": breakdowns,
            "decisions": decisions,
        }
        self.record_game(game_data)
        return game_data

    def record_game(self, game_data: dict):
        """Store a pre-built game record."""
        self.games.append(game_data)

    # -- persistence -------------------------------------------------------

    def all_decisions(self):
        """Flatten all recorded games into a list of decision dicts."""
        out = []
        for g in self.games:
            for d in g.get("decisions", []):
                out.append(d)
        return out

    def save(self, path):
        """Save recorded games to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(_to_jsonable(self.games), f)

    @classmethod
    def load(cls, path, model=None, device=None):
        """Load recorded games from a JSON file."""
        rec = cls(model=model, device=device)
        with open(path) as f:
            rec.games = json.load(f)
        return rec


# ---------------------------------------------------------------------------
# Card value analysis
# ---------------------------------------------------------------------------

class CardValueAnalyzer:
    """Analyses which cards are valued by policies.

    For each card id encountered in build/wonder/discard decisions, computes:
    pick rate (picks / appearances in hand), average value estimate when picked,
    win rate and average rank of the player who picked it, and how often it is
    discarded (a proxy for low value).
    """

    def __init__(self, card_names: dict | None = None):
        self.card_names = card_names or {}

    def analyze(self, decisions):
        """Analyse a list of decision dicts (or game records).

        Returns a dict keyed by card id with value statistics.
        """
        if decisions and isinstance(decisions[0], dict) and "decisions" in decisions[0]:
            # List of game records -> flatten.
            flat = []
            for g in decisions:
                flat.extend(g.get("decisions", []))
            decisions = flat

        stats = {}
        # appearances: card id -> count of hands containing it
        appearances = {}
        picks = {}
        discards = {}
        pick_value = {}
        pick_won = []
        pick_rank = []
        pick_card = []

        for d in decisions:
            hand = d.get("hand", [])
            for cid in hand:
                appearances[cid] = appearances.get(cid, 0) + 1
            action_type = d.get("action_type")
            cid = d.get("card_id")
            if cid is None:
                continue
            if action_type == "build" or action_type == "wonder":
                picks[cid] = picks.get(cid, 0) + 1
                if d.get("value") is not None:
                    pick_value[cid] = pick_value.get(cid, 0.0) + float(d["value"])
                pick_won.append(bool(d.get("won", False)))
                pick_rank.append(int(d.get("final_rank", 0)))
                pick_card.append(cid)
            elif action_type == "discard":
                discards[cid] = discards.get(cid, 0) + 1

        # Aggregate win/rank per card from the pick lists.
        won_by_card = {}
        rank_by_card = {}
        count_by_card = {}
        for cid, won, rank in zip(pick_card, pick_won, pick_rank):
            won_by_card[cid] = won_by_card.get(cid, 0) + (1 if won else 0)
            rank_by_card[cid] = rank_by_card.get(cid, 0) + rank
            count_by_card[cid] = count_by_card.get(cid, 0) + 1

        all_cards = set(appearances) | set(picks) | set(discards)
        for cid in all_cards:
            app = appearances.get(cid, 0)
            pk = picks.get(cid, 0)
            dc = discards.get(cid, 0)
            cnt = count_by_card.get(cid, 0)
            stats[cid] = {
                "card_id": cid,
                "name": self.card_names.get(cid, str(cid)),
                "appearances": app,
                "picks": pk,
                "discards": dc,
                "pick_rate": (pk / app) if app else 0.0,
                "discard_rate": (dc / app) if app else 0.0,
                "avg_value": (pick_value.get(cid, 0.0) / pk) if pk else None,
                "win_rate_when_picked": (won_by_card.get(cid, 0) / cnt) if cnt else None,
                "avg_rank_when_picked": (rank_by_card.get(cid, 0) / cnt) if cnt else None,
            }
        return stats

    def ranked(self, decisions, by="pick_rate"):
        """Return card stats sorted by a metric (descending)."""
        stats = self.analyze(decisions)
        items = [v for v in stats.values() if v["appearances"] > 0]
        items.sort(key=lambda v: v.get(by) or 0.0, reverse=True)
        return items


# ---------------------------------------------------------------------------
# Counterfactual analysis
# ---------------------------------------------------------------------------

class CounterfactualAnalyzer:
    """Counterfactual analysis: what if a different action was taken?

    Uses state snapshot/restore and random rollouts to estimate the score
    delta between the chosen action and an alternative at a single decision
    point. Averaged over ``num_rollouts`` to reduce variance.
    """

    def __init__(self, model=None, device: torch.device | None = None,
                 num_rollouts: int = 8):
        self.model = model
        self.device = device or torch.device("cpu")
        self.num_rollouts = num_rollouts

    def _rollout_score(self, env, snapshot, player, action_for_player, rng):
        """Roll out one game branch from a snapshot; return player's final score."""
        env.restore(snapshot)
        n = env.num_players
        # Play the focal turn: focal player uses the given action, others random.
        joint = []
        for p in range(n):
            p_legal = env.legal_actions(player=p)
            if not p_legal:  # seat sits this step out
                joint.append(None)
                continue
            if p == player:
                joint.append(action_for_player)
            else:
                joint.append(p_legal[int(rng.integers(len(p_legal)))])
        env.step(joint)
        # Random rollouts to game end.
        while not env.is_done():
            joint = []
            for p in range(n):
                p_legal = env.legal_actions(player=p)
                if not p_legal:  # seat sits this step out
                    joint.append(None)
                    continue
                joint.append(p_legal[int(rng.integers(len(p_legal)))])
            env.step(joint)
        res = env.result()
        return res["scores"][player] if res else 0

    def analyze_decision(self, env, player: int, chosen_idx: int,
                         alternative_idx: int, seed: int = 0):
        """Compare the chosen action against an alternative at the current state.

        Returns a dict with the average score of each branch and the delta
        (alternative - chosen). The environment is restored to its pre-decision
        state on return.
        """
        snapshot = env.snapshot()
        legal = env.legal_actions(player=player)
        if chosen_idx >= len(legal) or alternative_idx >= len(legal):
            raise ValueError("action index out of range")
        chosen_action = legal[chosen_idx]
        alt_action = legal[alternative_idx]

        rng = np.random.default_rng(seed)
        chosen_scores = []
        alt_scores = []
        for _ in range(self.num_rollouts):
            chosen_scores.append(self._rollout_score(env, snapshot, player, chosen_action, rng))
            alt_scores.append(self._rollout_score(env, snapshot, player, alt_action, rng))

        env.restore(snapshot)
        chosen_mean = float(np.mean(chosen_scores))
        alt_mean = float(np.mean(alt_scores))
        return {
            "player": player,
            "chosen_idx": chosen_idx,
            "alternative_idx": alternative_idx,
            "chosen_action": list(chosen_action),
            "alternative_action": list(alt_action),
            "chosen_score": chosen_mean,
            "alternative_score": alt_mean,
            "delta": alt_mean - chosen_mean,
            "chosen_std": float(np.std(chosen_scores)),
            "alternative_std": float(np.std(alt_scores)),
            "rollouts": self.num_rollouts,
        }


# ---------------------------------------------------------------------------
# Policy sensitivity
# ---------------------------------------------------------------------------

class PolicySensitivity:
    """How much does the policy change under small observation perturbations?

    Adds Gaussian noise (scaled by ``epsilon`` relative to the observation
    magnitude) and measures the average KL divergence between the original and
    perturbed policy over legal actions, plus the top-1 flip rate and value
    standard deviation.
    """

    def __init__(self, model, device: torch.device | None = None):
        self.model = model
        self.device = device or torch.device("cpu")

    def _policy(self, obs_tensor, num_legal):
        obs = torch.from_numpy(np.array(obs_tensor, dtype=np.float32)).unsqueeze(0).to(self.device)
        mask = torch.zeros(1, self.model.max_actions, dtype=torch.bool, device=self.device)
        mask[0, :num_legal] = True
        with torch.no_grad():
            logits, val = self.model(obs)
            logits = logits.masked_fill(~mask, -1e9)
            probs = torch.softmax(logits, dim=-1)
            probs = probs * mask.float()
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs[0, :num_legal], float(val.item())

    def sensitivity(self, observation, num_legal: int, epsilon: float = 0.01,
                    n_perturb: int = 20, seed: int = 0):
        if num_legal <= 1:
            return {"kl": 0.0, "top1_flip_rate": 0.0, "value_std": 0.0, "n_perturb": 0}

        obs = np.array(observation, dtype=np.float32)
        scale = np.linalg.norm(obs) + 1e-6
        rng = np.random.default_rng(seed)

        base_probs, base_value = self._policy(obs, num_legal)
        base_probs_np = base_probs.cpu().numpy()
        base_top1 = int(np.argmax(base_probs_np))

        kls = []
        flips = 0
        values = [base_value]
        for _ in range(n_perturb):
            noise = rng.normal(0.0, epsilon * scale, size=obs.shape).astype(np.float32)
            perturbed = obs + noise
            p_probs, p_value = self._policy(perturbed, num_legal)
            p_np = p_probs.cpu().numpy()
            # KL(base || perturbed) over legal actions.
            kl = float(np.sum(base_probs_np * np.log(base_probs_np / np.maximum(p_np, 1e-12))))
            kls.append(kl)
            if int(np.argmax(p_np)) != base_top1:
                flips += 1
            values.append(p_value)

        return {
            "kl": float(np.mean(kls)),
            "kl_std": float(np.std(kls)),
            "top1_flip_rate": flips / n_perturb,
            "value_std": float(np.std(values)),
            "epsilon": epsilon,
            "n_perturb": n_perturb,
        }


# ---------------------------------------------------------------------------
# Trajectory clustering (numpy k-means)
# ---------------------------------------------------------------------------

def _kmeans(X: np.ndarray, k: int, n_init: int = 10, max_iter: int = 100,
            seed: int = 0):
    """Minimal k-means in numpy. Returns (labels, centers, inertia)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros((0, X.shape[1])), 0.0
    k = min(k, n)
    best = None
    for _ in range(n_init):
        idx = rng.choice(n, k, replace=False)
        centers = X[idx].copy()
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            d = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            labels = d.argmin(axis=1)
            new = np.array([
                X[labels == j].mean(axis=0) if (labels == j).any() else centers[j]
                for j in range(k)
            ])
            if np.allclose(new, centers):
                centers = new
                break
            centers = new
        d = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = d.argmin(axis=1)
        inertia = float(((X - centers[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels, centers)
    return best[1], best[2], best[0]


def trajectory_feature_vector(traj: dict) -> np.ndarray:
    """Build a numeric feature vector from a per-player trajectory dict.

    Uses the score breakdown if present, plus wonder id, science counts and
    military position. Falls back to a ``features`` list if provided.
    """
    if "features" in traj and not isinstance(traj["features"], dict):
        return np.asarray(traj["features"], dtype=np.float32)

    bd = traj.get("breakdown", {})
    feats = [
        float(bd.get("civilian", 0)),
        float(bd.get("military", 0)),
        float(bd.get("treasury", 0)),
        float(bd.get("science", 0)),
        float(bd.get("commercial", 0)),
        float(bd.get("guild", 0)),
        float(bd.get("wonder", 0)),
        float(traj.get("score", bd.get("total", 0))),
        float(traj.get("wonder", 0)),
        float(traj.get("rank", 0)),
        float(traj.get("won", 0)),
    ]
    for s in traj.get("science_counts", []):
        feats.append(float(s))
    feats.append(float(traj.get("coins", 0)))
    feats.append(float(traj.get("military_strength", 0)))
    return np.array(feats, dtype=np.float32)


class TrajectoryClusterer:
    """Clusters game trajectories by strategy using k-means."""

    def cluster(self, trajectories, n_clusters: int = 5, seed: int = 0):
        """Cluster per-player trajectories.

        Args:
            trajectories: list of per-player trajectory dicts (each may have a
                ``breakdown``, ``score``, ``wonder``, ``science_counts`` …) or
                a 2D array of feature vectors.
            n_clusters: number of clusters.

        Returns:
            Dict with ``labels``, ``centers``, ``sizes``, and a per-cluster
            ``summary`` (avg score, avg rank, dominant wonder, win rate).
        """
        if isinstance(trajectories, np.ndarray):
            X = trajectories.astype(np.float32)
            is_dict = False
        else:
            is_dict = bool(trajectories) and isinstance(trajectories[0], dict)
            if is_dict:
                X = np.stack([trajectory_feature_vector(t) for t in trajectories])
            else:
                X = np.asarray(trajectories, dtype=np.float32)

        # Normalise columns to zero mean / unit variance for clustering.
        means = X.mean(axis=0, keepdims=True)
        stds = X.std(axis=0)
        stds[stds < 1e-6] = 1.0
        Xn = (X - means) / stds

        labels, centers, inertia = _kmeans(Xn, n_clusters, seed=seed)
        k = centers.shape[0]

        summary = []
        for j in range(k):
            mask = labels == j
            if is_dict:
                members = [trajectories[i] for i in range(len(trajectories)) if labels[i] == j]
                scores = [m.get("score", 0) for m in members]
                ranks = [m.get("rank", 0) for m in members]
                wonders = [m.get("wonder", 0) for m in members]
                won = [m.get("won", False) for m in members]
                summary.append({
                    "cluster": j,
                    "size": int(mask.sum()),
                    "avg_score": float(np.mean(scores)) if scores else 0.0,
                    "avg_rank": float(np.mean(ranks)) if ranks else 0.0,
                    "win_rate": float(np.mean([1 if w else 0 for w in won])) if won else 0.0,
                    "dominant_wonder": int(np.bincount([int(w) for w in wonders]).argmax()) if wonders else 0,
                })
            else:
                summary.append({"cluster": j, "size": int(mask.sum())})

        return {
            "labels": labels.tolist(),
            "centers": centers.tolist(),
            "inertia": inertia,
            "n_clusters": k,
            "summary": summary,
        }


# ---------------------------------------------------------------------------
# Trajectory analysis
# ---------------------------------------------------------------------------

class TrajectoryAnalyzer:
    """Track how games evolve over turns.

    Consumes game records (as produced by :class:`DecisionRecorder`) and
    reports action-type distributions by age, card pick frequency by age,
    military/science evolution, and per-wonder performance.
    """

    def __init__(self, games=None):
        self.games = list(games) if games else []

    def add_game(self, game_data):
        self.games.append(game_data)

    def _flat(self):
        out = []
        for g in self.games:
            for d in g.get("decisions", []):
                out.append(d)
        return out

    def action_type_distribution(self):
        """Count build/wonder/discard actions by age."""
        counts = {}
        for d in self._flat():
            age = d.get("age", "?")
            at = d.get("action_type", "?")
            key = (age, at)
            counts[key] = counts.get(key, 0) + 1
        # Reshape into {age: {type: count}}.
        out = {}
        for (age, at), c in counts.items():
            out.setdefault(age, {})[at] = c
        return out

    def military_evolution(self):
        """Average military strength per player at each (age, turn)."""
        series = {}
        for d in self._flat():
            key = (d.get("age", "?"), d.get("turn", 0))
            ms = d.get("player_state", {}).get("military_strength", 0)
            series.setdefault(key, []).append(ms)
        return {f"{a} t{t}": float(np.mean(v)) for (a, t), v in series.items()}

    def science_evolution(self):
        """Average total science symbols per player at each (age, turn)."""
        series = {}
        for d in self._flat():
            key = (d.get("age", "?"), d.get("turn", 0))
            counts = d.get("player_state", {}).get("science_counts", [])
            total = sum(counts) if counts else 0
            series.setdefault(key, []).append(total)
        return {f"{a} t{t}": float(np.mean(v)) for (a, t), v in series.items()}

    def coins_evolution(self):
        series = {}
        for d in self._flat():
            key = (d.get("age", "?"), d.get("turn", 0))
            coins = d.get("player_state", {}).get("coins", 0)
            series.setdefault(key, []).append(coins)
        return {f"{a} t{t}": float(np.mean(v)) for (a, t), v in series.items()}

    def per_wonder_performance(self):
        """Average score and win rate per wonder id."""
        by_wonder = {}
        for g in self.games:
            wonders = g.get("wonders", [])
            scores = g.get("scores", [])
            ranks = g.get("ranks", [])
            for p, w in enumerate(wonders):
                by_wonder.setdefault(w, {"scores": [], "ranks": []})
                if p < len(scores):
                    by_wonder[w]["scores"].append(scores[p])
                if p < len(ranks):
                    by_wonder[w]["ranks"].append(ranks[p])
        out = {}
        for w, v in by_wonder.items():
            out[w] = {
                "avg_score": float(np.mean(v["scores"])) if v["scores"] else 0.0,
                "win_rate": float(np.mean([1 if r == 1 else 0 for r in v["ranks"]])) if v["ranks"] else 0.0,
                "games": len(v["scores"]),
            }
        return out

    def summary(self):
        return {
            "games": len(self.games),
            "decisions": len(self._flat()),
            "action_type_distribution": self.action_type_distribution(),
            "military_evolution": self.military_evolution(),
            "science_evolution": self.science_evolution(),
            "coins_evolution": self.coins_evolution(),
            "per_wonder_performance": self.per_wonder_performance(),
        }
