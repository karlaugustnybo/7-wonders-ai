"""Shared helpers for the y5 playbook analysis over collect2.py pickles."""
from paths import DATA, read_records
from collections import Counter

import numpy as np
import py7wonders

T = DATA
BOARDS = ("Alexandria", "Babylon", "Ephesos", "Gizah", "Halikarnassos", "Olympia", "Rhodos")
DOUBLE_NAMES = {"Timber Yard", "Clay Pit", "Excavation", "Forest Cave", "Tree Farm", "Mine"}
COLOURS = ("brown", "grey", "blue", "green", "red", "yellow", "purple")
AGES = ("I", "II", "III")

_env = py7wonders.SevenWondersEnv(players=3, seed=0)
COLOUR = _env.card_colors()
NAME = {i: _env.card_name(i) for i in COLOUR}
DOUBLE_IDS = {i for i, nm in NAME.items() if nm in DOUBLE_NAMES}
STYLE_NAMES = ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")


def load(n):
    """Seat records with Halikarnassos discard-pile builds dropped (they are logged under the next age)."""
    S = read_records(f"{T}/d-{n}.pkl.gz")
    dealt = age_cards(S)
    for s in S:
        s["decisions"] = [d for d in s["decisions"] if regular(d, dealt)]
    return S


def board(s):
    return BOARDS[s["wonder"] // 2]


def win(s):
    return float(s["rank"] == 1)


def rel(seats):
    seats = list(seats)
    return float(np.mean([win(s) for s in seats]) * seats[0]["n"]) if seats else float("nan")


def wins(seats):
    """Share of these seats that finished first (a shared first place counts)."""
    return float(np.mean([win(s) for s in seats])) if seats else float("nan")


def pts(seats):
    seats = list(seats)
    return float(np.mean([s["total"] for s in seats])) if seats else float("nan")


def colour_count(snap, c):
    return snap["colours"].get(c, 0)


def lane(s):
    f = s["final"]
    if colour_count(f, "green") >= 4:
        return "science"
    if colour_count(f, "red") >= 2:
        return "military"
    return "neither"


def doubles(snap):
    return sum(c in DOUBLE_IDS for c in snap["built"])


def state_after(s, age):
    """Snapshots (me, left, right) at the first decision of the next age, or final."""
    nxt = {"I": "II", "II": "III"}.get(age)
    for d in s["decisions"]:
        if d["age"] == nxt:
            return d["me"], d["left"], d["right"]
    return s["final"], None, None


def tables(S):
    out = {}
    for s in S:
        out.setdefault(s["deal"], [None] * s["n"])[s["seat"]] = s
    return out


def neighbours(t, s):
    n = s["n"]
    return t[(s["seat"] - 1) % n], t[(s["seat"] + 1) % n]


def assign_styles(S):
    """Rule styles a human can apply to a finished tableau (stable across counts)."""
    out = []
    for s in S:
        f = s["final"]
        if colour_count(f, "green") >= 4:
            out.append("Scientist")
        elif colour_count(f, "purple") >= 2:
            out.append("Guild builder")
        elif colour_count(f, "blue") >= colour_count(f, "yellow"):
            out.append("Civic soldier")
        else:
            out.append("Merchant soldier")
    return out


def assign_styles_kmeans(S, seed_count=8):
    """k=4 k-means on final colour counts + stages, clusters named by their signature colour."""
    X = np.array([[colour_count(s["final"], c) for c in COLOURS] + [s["final"]["stages"]] for s in S], float)
    Z = (X - X.mean(0)) / X.std(0)
    best = None
    for seed in range(seed_count):
        rng = np.random.default_rng(seed)
        centres = Z[rng.choice(len(Z), 4, replace=False)]
        for _ in range(100):
            labels = np.argmin(((Z[:, None] - centres[None]) ** 2).sum(-1), axis=1)
            new = np.array([Z[labels == j].mean(0) if (labels == j).any() else centres[j] for j in range(4)])
            if np.allclose(new, centres):
                break
            centres = new
        inertia = ((Z - centres[labels]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, labels, centres)
    _, labels, centres = best
    # Signature columns: green, purple, blue, yellow (indices in COLOURS).
    sig = {"Scientist": 3, "Guild builder": 6, "Civic soldier": 2, "Merchant soldier": 5}
    mapping, used = {}, set()
    for name, col in sig.items():
        j = max((j for j in range(4) if j not in used), key=lambda j: centres[j][col])
        mapping[j] = name
        used.add(j)
    return [mapping[l] for l in labels]


# ---- A small CART classifier (bounded depth, so the recursion is bounded) ----


def gini(y, k):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y, minlength=k) / len(y)
    return 1.0 - float((p ** 2).sum())


def best_split(X, y, k, min_leaf):
    best = (0.0, None, None)
    base = gini(y, k)
    for f in range(X.shape[1]):
        values = np.unique(X[:, f])
        if len(values) > 24:
            values = np.unique(np.quantile(X[:, f], np.linspace(0.05, 0.95, 19)))
        for v in values[:-1]:
            m = X[:, f] <= v
            nl = m.sum()
            if nl < min_leaf or len(y) - nl < min_leaf:
                continue
            gain = base - (nl * gini(y[m], k) + (len(y) - nl) * gini(y[~m], k)) / len(y)
            if gain > best[0]:
                best = (gain, f, v)
    return best


def grow(X, y, k, depth, min_leaf, gain_min=0.002):
    node = {"n": len(y), "dist": np.bincount(y, minlength=k) / max(len(y), 1), "idx": None}
    if depth == 0:
        return node
    gain, f, v = best_split(X, y, k, min_leaf)
    if f is None or gain < gain_min:
        return node
    m = X[:, f] <= v
    node.update(f=f, v=v, left=grow(X[m], y[m], k, depth - 1, min_leaf, gain_min), right=grow(X[~m], y[~m], k, depth - 1, min_leaf, gain_min))
    return node


def leaves(node, X, idx=None):
    """Assign each row to a leaf id; returns list of (leaf node, row indices)."""
    if idx is None:
        idx = np.arange(len(X))
    if "f" not in node:
        return [(node, idx)]
    m = X[idx, node["f"]] <= node["v"]
    return leaves(node["left"], X, idx[m]) + leaves(node["right"], X, idx[~m])


def render(node, names, classes, outcome=None, X=None, idx=None, indent="", is_binary=None):
    """Markdown-ish rule list. outcome(idx) -> str adds win/points per leaf."""
    lines = []
    if idx is None:
        idx = np.arange(node["n"])
    if "f" not in node:
        top = np.argsort(-node["dist"])[:3]
        dist = ", ".join(f"{classes[c]} {node['dist'][c]:.0%}" for c in top if node["dist"][c] >= 0.05)
        extra = f"; {outcome(idx)}" if outcome else ""
        lines.append(f"{indent}→ **{classes[top[0]]}** ({dist}; n={node['n']}{extra})")
        return lines
    f, v = node["f"], node["v"]
    m = X[idx, f] <= v
    binary = is_binary and is_binary[f]
    lo = f"not {names[f]}" if binary else f"{names[f]} ≤ {v:g}"
    hi = f"{names[f]}" if binary else f"{names[f]} > {v:g}"
    lines.append(f"{indent}- if {lo}:")
    lines += render(node["left"], names, classes, outcome, X, idx[m], indent + "  ", is_binary)
    lines.append(f"{indent}- if {hi}:")
    lines += render(node["right"], names, classes, outcome, X, idx[~m], indent + "  ", is_binary)
    return lines


def accuracy(node, X, y):
    hits = 0
    for leaf, idx in leaves(node, X):
        hits += (y[idx] == np.argmax(leaf["dist"])).sum()
    return hits / len(y)


from py7wonders_ml.resources import apply_limits, footprint_mb  # noqa: E402

apply_limits()


def age_cards(S):
    """Card names dealt in each age, from first-turn hands; used to drop discard-pile builds.

    A name counts for an age when it appears there at least a fifth as often as in its main
    age, so the rare discard-pile decision logged as turn 1 does not leak old cards in."""
    from collections import Counter
    seen = Counter()
    for s in S:
        for d in s["decisions"]:
            if d["turn"] == 1:
                for c in d["hand"]:
                    seen[(NAME[c], d["age"])] += 1
    top = Counter()
    for (name, _), k in seen.items():
        top[name] = max(top[name], k)
    out = {a: set() for a in AGES}
    for (name, age), k in seen.items():
        if k * 5 >= top[name]:
            out[age].add(name)
    return out


def regular(d, dealt):
    """False for Halikarnassos discard-pile builds, which are logged under the next age."""
    cards = list(d["hand"]) + list(d["builds"]) + ([d["card"]] if d["card"] is not None else [])
    return all(NAME[c] in dealt[d["age"]] for c in cards)
