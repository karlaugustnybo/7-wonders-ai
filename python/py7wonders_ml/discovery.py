"""Automated strategy discovery (Phase 25).

Searches game records for statistically meaningful relationships between
*features* (wonder, seat, neighbor economy, military position, resource
availability, science commitment, player count, expansion configuration, …)
and *outcomes* (expected score, win rate).

Example finding (spec Phase 25)::

    Feature:  two science symbols by Age II turn 3
    Outcome:  +X expected score when continuing science

Implemented with numpy + stdlib only (no scipy): Pearson correlation and a
large-n normal-approximation p-value via :func:`math.erfc`.
"""

import argparse
import json
import math
import os

import numpy as np

from .env_utils import make_env


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 3 or x.std() < 1e-9 or y.std() < 1e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _corr_pvalue(r, n):
    """Two-tailed p-value for a Pearson r (large-n normal approximation)."""
    if r is None or abs(r) >= 1.0 - 1e-12:
        return 0.0
    t = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
    return float(math.erfc(abs(t) / math.sqrt(2)))


def _thresholds_for(values):
    """Candidate ``>=`` thresholds for a numeric feature."""
    arr = np.asarray(values, dtype=float)
    uniq = np.unique(arr)
    if len(uniq) <= 8:
        # Few distinct values (e.g. counts): use each as a >= threshold,
        # dropping the maximum (which would select everything).
        return [float(v) for v in uniq if v < uniq.max()]
    qs = np.quantile(arr, [0.25, 0.5, 0.75])
    return [float(q) for q in qs]


# ---------------------------------------------------------------------------
# Feature extraction from played games
# ---------------------------------------------------------------------------

def _neighbor_military(view, players, p):
    left = view.get("left", {}).get("military_strength", 0)
    right = view.get("right", {}).get("military_strength", 0)
    return max(int(left), int(right))


def _science_total(view_self):
    counts = view_self.get("science_counts", [])
    return int(sum(counts)) if counts else 0


def _science_diversity(view_self):
    counts = view_self.get("science_counts", [])
    return int(np.count_nonzero(counts)) if counts else 0


def collect_discovery_data(
    num_games: int = 200,
    players: int = 7,
    seed: int = 0,
    agents=None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Play games and extract per-player feature/outcome records.

    Returns a flat list of per-player-game dicts::

        {
            "game": int, "seat": int, "players": int, "wonder": int,
            "expansions": {...},
            "score": int, "rank": int, "won": int,
            "science_score": int, "military_score": int, ...,
            "features": {"science_I_t6": 2, "military_II_t3": 1, ...},
        }
    """
    rng = np.random.default_rng(seed)
    records = []

    for game_idx in range(num_games):
        game_seed = seed + game_idx * 7777
        env = make_env(
            players=players, seed=game_seed,
            leaders=leaders, cities=cities, armada=armada,
            edifice=edifice, babel=babel,
        )
        env.reset()

        # Per-player time-series of feature snapshots keyed by (age, turn).
        snapshots = [{} for _ in range(players)]

        while not env.is_done():
            age = env.age
            turn = env.turn

            # Build joint action.
            if agents is not None:
                chosen = []
                for p in range(players):
                    legal = env.legal_actions(player=p)
                    if not legal:  # seat sits this step out
                        chosen.append(None)
                        continue
                    ag = agents[p] if isinstance(agents, (list, tuple)) else agents
                    if hasattr(ag, "choose_action"):
                        idx = ag.choose_action(env, p, explore=False)
                        idx = min(int(idx), len(legal) - 1)
                    else:
                        idx = int(rng.integers(len(legal)))
                    chosen.append(legal[idx])
            else:
                chosen = []
                for p in range(players):
                    legal = env.legal_actions(player=p)
                    if not legal:  # seat sits this step out
                        chosen.append(None)
                        continue
                    chosen.append(legal[int(rng.integers(len(legal)))])

            env.step(chosen)

            # Snapshot per-player state after this turn.
            for p in range(players):
                view = env.observation(player=p)
                self_v = view.get("self", {})
                key = f"{age}_t{turn}"
                snapshots[p][key] = {
                    "science": _science_total(self_v),
                    "science_diversity": _science_diversity(self_v),
                    "military": int(self_v.get("military_strength", 0)),
                    "neighbor_military": _neighbor_military(view, players, p),
                    "coins": int(self_v.get("coins", 0)),
                    "built": len(self_v.get("built_cards", [])),
                    "wonder_stages": int(self_v.get("stages_built", 0)),
                }

        result = env.result()
        scores = list(result["scores"]) if result else [0] * players
        ranks = list(result["ranks"]) if result else [0] * players
        breakdowns = result.get("breakdowns", []) if result else []
        wonders = []
        for p in range(players):
            view = env.observation(player=p)
            wonders.append(view.get("self", {}).get("wonder", 0))

        for p in range(players):
            feats = {
                "seat": p,
                "players": players,
                "wonder": wonders[p] if p < len(wonders) else 0,
            }
            # Flatten time-series snapshots into named features.
            for key, snap in snapshots[p].items():
                for metric, val in snap.items():
                    feats[f"{metric}_{key}"] = val
            # Derived: military lead at end of Age I (last turn t6).
            mil_i = snapshots[p].get("I_t6", {}).get("military", 0)
            nbr_i = snapshots[p].get("I_t6", {}).get("neighbor_military", 0)
            feats["military_lead_I"] = mil_i - nbr_i
            sci_ii = snapshots[p].get("II_t6", {}).get("science", 0)
            feats["science_symbols_II_end"] = sci_ii

            bd = breakdowns[p] if p < len(breakdowns) else {}
            records.append({
                "game": game_idx,
                "seat": p,
                "players": players,
                "wonder": wonders[p] if p < len(wonders) else 0,
                "expansions": {
                    "leaders": leaders, "cities": cities, "armada": armada,
                    "edifice": edifice, "babel": babel,
                },
                "score": int(scores[p]) if p < len(scores) else 0,
                "rank": int(ranks[p]) if p < len(ranks) else 0,
                "won": 1 if (p < len(ranks) and ranks[p] == 1) else 0,
                "science_score": int(bd.get("science", 0)),
                "military_score": int(bd.get("military", 0)),
                "civilian_score": int(bd.get("civilian", 0)),
                "treasury_score": int(bd.get("treasury", 0)),
                "commercial_score": int(bd.get("commercial", 0)),
                "guild_score": int(bd.get("guild", 0)),
                "wonder_score": int(bd.get("wonder", 0)),
                "features": feats,
            })

    return records


# ---------------------------------------------------------------------------
# Strategy discovery
# ---------------------------------------------------------------------------

OUTCOMES = ["score", "won", "rank", "science_score", "military_score"]


class StrategyDiscovery:
    """Searches for meaningful feature-outcome relationships in game data.

    Args:
        games_data: list of per-player-game records (e.g. from
            :func:`collect_discovery_data`), each a dict with a ``features``
            mapping and per-outcome fields. Game-level records with a ``records``
            key are flattened automatically.
    """

    def __init__(self, games_data):
        if games_data and isinstance(games_data[0], dict) and "records" in games_data[0]:
            self.records = []
            for g in games_data:
                self.records.extend(g["records"])
        else:
            self.records = list(games_data)

    def _feature_values(self, feature):
        return [float(r.get("features", {}).get(feature, 0.0)) for r in self.records]

    def _outcome_values(self, outcome):
        return [float(r.get(outcome, 0.0)) for r in self.records]

    def compute_correlation(self, feature, outcome):
        """Compute the correlation between a feature and an outcome.

        ``feature`` may be:
          * a string — the continuous feature name (Pearson r vs outcome), or
          * a ``(name, threshold)`` tuple — a binary "feature >= threshold"
            variant (point-biserial correlation vs outcome).

        Returns a dict with ``r``, ``n``, ``t``, ``p`` (or ``None`` if undefined).
        """
        if isinstance(feature, (list, tuple)) and not isinstance(feature, str):
            name, threshold = feature[0], feature[1]
            x = [1.0 if v >= threshold else 0.0 for v in self._feature_values(name)]
            label = f"{name}>= {threshold}"
        else:
            x = self._feature_values(feature)
            label = str(feature)

        y = self._outcome_values(outcome)
        n = len(x)
        r = _pearson(x, y)
        if r is None:
            return {"feature": label, "outcome": outcome, "r": None, "n": n,
                    "t": None, "p": None}
        t = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
        p = _corr_pvalue(r, n)
        return {"feature": label, "outcome": outcome, "r": r, "n": n,
                "t": float(t), "p": p}

    def search_features(self, min_samples: int = 100):
        """Search across all features, thresholds, and outcomes.

        For each numeric feature, candidate ``>=`` thresholds are generated
        from the data. Each binary variant is correlated with each outcome.
        Findings are filtered to those with at least ``min_samples`` positive
        examples and at least ``min_samples`` negative examples, then sorted by
        ascending p-value.
        """
        names = set()
        for r in self.records:
            names.update(r.get("features", {}).keys())

        findings = []
        n_total = len(self.records)
        for name in sorted(names):
            values = self._feature_values(name)
            thresholds = _thresholds_for(values)
            # Always include a "has any" threshold at 1 for count-like features.
            if all(v.is_integer() for v in values[:50]) and 1.0 not in thresholds:
                thresholds.append(1.0)
            for thr in thresholds:
                binary = [1.0 if v >= thr else 0.0 for v in values]
                n_true = int(sum(binary))
                n_false = n_total - n_true
                if n_true < min_samples or n_false < min_samples:
                    continue
                for outcome in OUTCOMES:
                    y = self._outcome_values(outcome)
                    r = _pearson(binary, y)
                    if r is None:
                        continue
                    n = n_total
                    t = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
                    p = _corr_pvalue(r, n)
                    findings.append({
                        "feature": f"{name} >= {thr:g}",
                        "feature_name": name,
                        "threshold": float(thr),
                        "outcome": outcome,
                        "n_true": n_true,
                        "n": n,
                        "r": float(r),
                        "t": float(t),
                        "p": p,
                    })

        findings.sort(key=lambda f: (f["p"], -abs(f["r"])))
        return findings

    def report(self, top: int = 20, min_samples: int = 100):
        """Print the top findings as a readable table."""
        findings = self.search_features(min_samples=min_samples)
        print(f"Strategy discovery: {len(findings)} findings "
              f"({len(self.records)} records, min_samples={min_samples})")
        print()
        print(f"{'#':>3} {'feature':<32} {'outcome':<14} {'r':>7} {'p':>10} {'n+':>6}")
        for i, f in enumerate(findings[:top], 1):
            print(
                f"{i:>3} {f['feature']:<32} {f['outcome']:<14} "
                f"{f['r']:>7.3f} {f['p']:>10.2e} {f['n_true']:>6}"
            )
        return findings[:top]

    def save(self, path, min_samples: int = 100):
        findings = self.search_features(min_samples=min_samples)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(findings, f, indent=2)
        return findings


def main():
    from .resources import apply_limits

    apply_limits()  # 2 cores, 4 GB: see AGENTS.md
    parser = argparse.ArgumentParser(description="7 Wonders strategy discovery")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--players", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-samples", type=int, default=100)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--leaders", action="store_true")
    parser.add_argument("--cities", action="store_true")
    parser.add_argument("--armada", action="store_true")
    parser.add_argument("--edifice", action="store_true")
    parser.add_argument("--babel", action="store_true")
    args = parser.parse_args()

    print(f"Collecting {args.games} games ({args.players} players)...")
    data = collect_discovery_data(
        num_games=args.games, players=args.players, seed=args.seed,
        leaders=args.leaders, cities=args.cities, armada=args.armada,
        edifice=args.edifice, babel=args.babel,
    )
    print(f"Collected {len(data)} per-player records")

    disc = StrategyDiscovery(data)
    findings = disc.report(top=args.top, min_samples=args.min_samples)
    if args.out:
        disc.save(args.out, min_samples=args.min_samples)
        print(f"Saved findings to {args.out}")


if __name__ == "__main__":
    main()
