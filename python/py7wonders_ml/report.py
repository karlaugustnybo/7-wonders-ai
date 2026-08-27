"""Strategy report generator (Phase 26).

Generates structured empirical reports from game data, e.g.::

    Science strategy
    ├── commitment thresholds
    ├── resource requirements
    ├── neighbor conditions
    ├── wonder synergies
    ├── denial value
    ├── expansion effects
    └── failure cases

Consumes per-player-game records (as produced by
:func:`py7wonders_ml.discovery.collect_discovery_data`) — each record carries a
``features`` mapping and per-outcome fields (``score``, ``rank``, ``won``,
score breakdown components, ``expansions``).
"""

import json
import os
from collections import defaultdict

import numpy as np


def _mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else 0.0


def _win_rate(records):
    if not records:
        return 0.0
    return float(np.mean([1 if r.get("won", 0) else 0 for r in records]))


def _group_stats(records):
    if not records:
        return {"n": 0, "avg_score": 0.0, "win_rate": 0.0, "avg_rank": 0.0}
    return {
        "n": len(records),
        "avg_score": _mean(r.get("score", 0) for r in records),
        "win_rate": _win_rate(records),
        "avg_rank": _mean(r.get("rank", 0) for r in records),
    }


def _feat(record, name, default=0.0):
    return record.get("features", {}).get(name, default)


class StrategyReport:
    """Generates strategy reports from game data.

    Args:
        games_data: list of per-player-game records (see module docstring).
    """

    def __init__(self, games_data):
        if games_data and isinstance(games_data[0], dict) and "records" in games_data[0]:
            self.records = []
            for g in games_data:
                self.records.extend(g["records"])
        else:
            self.records = list(games_data)

    # -- generic helpers ---------------------------------------------------

    def _split(self, predicate):
        yes = [r for r in self.records if predicate(r)]
        no = [r for r in self.records if not predicate(r)]
        return yes, no

    def _threshold_ladder(self, feature_name, thresholds, outcome="score"):
        """Compute stats at each commitment threshold for a feature."""
        rows = []
        for thr in thresholds:
            yes = [r for r in self.records if _feat(r, feature_name) >= thr]
            rows.append({
                "threshold": thr,
                "n": len(yes),
                "avg_score": _mean(r.get(outcome, 0) for r in yes),
                "win_rate": _win_rate(yes),
            })
        return rows

    def _wonder_synergies(self, predicate):
        """Win rate / avg score per wonder among committed records."""
        by_wonder = defaultdict(list)
        for r in self.records:
            if predicate(r):
                by_wonder[r.get("wonder", 0)].append(r)
        out = {}
        for w, recs in by_wonder.items():
            out[w] = {**_group_stats(recs), "avg_science": _mean(_feat(r, "science_symbols_II_end") for r in recs)}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["win_rate"]))

    def _co_committers(self, predicate):
        """For each game, count how many players satisfy the predicate.

        Returns a mapping: n_committers -> stats for the focal committed players.
        """
        games = defaultdict(list)
        for r in self.records:
            games[r.get("game")].append(r)
        by_count = defaultdict(list)
        for g, recs in games.items():
            k = sum(1 for r in recs if predicate(r))
            for r in recs:
                if predicate(r):
                    by_count[k].append(r)
        return {k: _group_stats(v) for k, v in sorted(by_count.items())}

    def _expansion_breakdown(self, predicate):
        """Stats for committed players grouped by expansion configuration."""
        groups = defaultdict(list)
        for r in self.records:
            if predicate(r):
                key = tuple(sorted(r.get("expansions", {}).items()))
                label = "+".join(k for k, v in r.get("expansions", {}).items() if v) or "base"
                groups[label].append(r)
        return {label: _group_stats(recs) for label, recs in groups.items()}

    # -- public report generators ------------------------------------------

    def science_report(self):
        """Report on the science strategy."""
        committed = lambda r: _feat(r, "science_symbols_II_end") >= 2

        yes, no = self._split(committed)
        thresholds = self._threshold_ladder("science_symbols_II_end", [1, 2, 3, 4])

        # Resource requirements: correlate coins / built / wonder_stages with
        # science score among committed players.
        res_req = {}
        for feat in ["coins_II_t6", "built_II_t6", "wonder_stages_II_t6"]:
            vals = [_feat(r, feat) for r in yes]
            res_req[feat] = {
                "avg": _mean(vals),
                "corr_with_science_score": _safe_corr(vals, [r.get("science_score", 0) for r in yes]),
            }

        # Neighbor conditions: effect of neighbor military on science success.
        nbr_mil = _mean(_feat(r, "neighbor_military_I_t6") for r in yes)
        strong_nbr = [r for r in yes if _feat(r, "neighbor_military_I_t6") >= 2]
        weak_nbr = [r for r in yes if _feat(r, "neighbor_military_I_t6") < 2]

        # Failure cases: committed players with below-median score.
        scores = [r.get("score", 0) for r in yes]
        median = float(np.median(scores)) if scores else 0.0
        failures = [r for r in yes if r.get("score", 0) < median]

        return {
            "strategy": "science",
            "summary": {
                "committed": _group_stats(yes),
                "others": _group_stats(no),
                "score_delta": _mean(r.get("score", 0) for r in yes) - _mean(r.get("score", 0) for r in no),
            },
            "commitment_thresholds": thresholds,
            "resource_requirements": res_req,
            "neighbor_conditions": {
                "avg_neighbor_military_age1": nbr_mil,
                "strong_neighbor_military": _group_stats(strong_nbr),
                "weak_neighbor_military": _group_stats(weak_nbr),
            },
            "wonder_synergies": self._wonder_synergies(committed),
            "denial_value": self._co_committers(committed),
            "expansion_effects": self._expansion_breakdown(committed),
            "failure_cases": {
                "n": len(failures),
                "avg_score": _mean(r.get("score", 0) for r in failures),
                "avg_neighbor_military": _mean(_feat(r, "neighbor_military_I_t6") for r in failures),
                "avg_science_score": _mean(r.get("science_score", 0) for r in failures),
            },
        }

    def military_report(self):
        """Report on the military strategy."""
        committed = lambda r: _feat(r, "military_lead_I") >= 1
        yes, no = self._split(committed)
        thresholds = self._threshold_ladder("military_lead_I", [1, 2, 3])

        return {
            "strategy": "military",
            "summary": {
                "committed": _group_stats(yes),
                "others": _group_stats(no),
                "score_delta": _mean(r.get("score", 0) for r in yes) - _mean(r.get("score", 0) for r in no),
            },
            "commitment_thresholds": thresholds,
            "wonder_synergies": self._wonder_synergies(committed),
            "denial_value": self._co_committers(committed),
            "expansion_effects": self._expansion_breakdown(committed),
            "failure_cases": _failure_summary(yes, "military_score"),
        }

    def economy_report(self):
        """Report on the economy / commerce strategy."""
        committed = lambda r: _feat(r, "coins_II_t6") >= 6
        yes, no = self._split(committed)
        thresholds = self._threshold_ladder("coins_II_t6", [4, 6, 8, 12])

        return {
            "strategy": "economy",
            "summary": {
                "committed": _group_stats(yes),
                "others": _group_stats(no),
                "score_delta": _mean(r.get("score", 0) for r in yes) - _mean(r.get("score", 0) for r in no),
            },
            "commitment_thresholds": thresholds,
            "wonder_synergies": self._wonder_synergies(committed),
            "expansion_effects": self._expansion_breakdown(committed),
            "failure_cases": _failure_summary(yes, "commercial_score"),
        }

    def generate_report(self, strategy_name: str):
        """Dispatch to a named report generator."""
        reports = {
            "science": self.science_report,
            "military": self.military_report,
            "economy": self.economy_report,
        }
        key = strategy_name.lower()
        if key not in reports:
            raise ValueError(f"unknown strategy: {strategy_name} "
                             f"(available: {sorted(reports)})")
        return reports[key]()

    def save_report(self, path, strategy_name: str = "science"):
        """Generate a report and save it as Markdown."""
        report = self.generate_report(strategy_name)
        md = render_markdown(report)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w") as f:
            f.write(md)
        return md


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or x.std() < 1e-9 or y.std() < 1e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _failure_summary(records, metric):
    if not records:
        return {"n": 0, "avg_score": 0.0, f"avg_{metric}": 0.0}
    scores = [r.get("score", 0) for r in records]
    median = float(np.median(scores)) if scores else 0.0
    failures = [r for r in records if r.get("score", 0) < median]
    return {
        "n": len(failures),
        "avg_score": _mean(r.get("score", 0) for r in failures),
        f"avg_{metric}": _mean(r.get(metric, 0) for r in failures),
    }


def _fmt_stats(s):
    if not s or s.get("n", 0) == 0:
        return "n=0"
    return (f"n={s['n']} score={s['avg_score']:.1f} "
            f"win={s['win_rate']:.1%} rank={s['avg_rank']:.2f}")


def render_markdown(report: dict) -> str:
    """Render a report dict to a Markdown string."""
    name = report.get("strategy", "strategy").capitalize()
    lines = [f"# {name} strategy", ""]

    summary = report.get("summary", {})
    lines.append("## Summary")
    lines.append(f"- Committed: {_fmt_stats(summary.get('committed', {}))}")
    lines.append(f"- Others:    {_fmt_stats(summary.get('others', {}))}")
    lines.append(f"- Score delta: {summary.get('score_delta', 0):.2f}")
    lines.append("")

    if "commitment_thresholds" in report:
        lines.append("## Commitment thresholds")
        lines.append("| threshold | n | avg score | win rate |")
        lines.append("|-----------|---|-----------|----------|")
        for row in report["commitment_thresholds"]:
            lines.append(f"| {row['threshold']} | {row['n']} | "
                         f"{row['avg_score']:.1f} | {row['win_rate']:.1%} |")
        lines.append("")

    if "resource_requirements" in report:
        lines.append("## Resource requirements")
        for feat, info in report["resource_requirements"].items():
            corr = info.get("corr_with_science_score")
            corr_s = f"{corr:+.2f}" if corr is not None else "n/a"
            lines.append(f"- {feat}: avg={info['avg']:.1f}, "
                         f"corr w/ science_score={corr_s}")
        lines.append("")

    if "neighbor_conditions" in report:
        nc = report["neighbor_conditions"]
        lines.append("## Neighbor conditions")
        lines.append(f"- Avg neighbor military (Age I): {nc.get('avg_neighbor_military_age1', 0):.2f}")
        lines.append(f"- Strong neighbor military: {_fmt_stats(nc.get('strong_neighbor_military', {}))}")
        lines.append(f"- Weak neighbor military: {_fmt_stats(nc.get('weak_neighbor_military', {}))}")
        lines.append("")

    if "wonder_synergies" in report:
        lines.append("## Wonder synergies")
        lines.append("| wonder | stats |")
        lines.append("|--------|-------|")
        for w, s in report["wonder_synergies"].items():
            lines.append(f"| {w} | {_fmt_stats(s)} |")
        lines.append("")

    if "denial_value" in report:
        lines.append("## Denial value (by co-committers per game)")
        lines.append("| co-committers | stats |")
        lines.append("|---------------|-------|")
        for k, s in report["denial_value"].items():
            lines.append(f"| {k} | {_fmt_stats(s)} |")
        lines.append("")

    if "expansion_effects" in report:
        lines.append("## Expansion effects")
        lines.append("| config | stats |")
        lines.append("|--------|-------|")
        for label, s in report["expansion_effects"].items():
            lines.append(f"| {label} | {_fmt_stats(s)} |")
        lines.append("")

    if "failure_cases" in report:
        fc = report["failure_cases"]
        lines.append("## Failure cases")
        lines.append(f"- Count: {fc.get('n', 0)}")
        lines.append(f"- Avg score: {fc.get('avg_score', 0):.1f}")
        if "avg_neighbor_military" in fc:
            lines.append(f"- Avg neighbor military: {fc['avg_neighbor_military']:.2f}")
        if "avg_science_score" in fc:
            lines.append(f"- Avg science score: {fc['avg_science_score']:.1f}")
        lines.append("")

    return "\n".join(lines)
