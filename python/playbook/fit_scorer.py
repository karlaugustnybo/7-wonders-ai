"""Where the rule bot and y5 disagree, and a pick scorer fitted to y5's picks.

usage: fit_scorer.py
Reads fit-N.pkl.gz (fit) and fit-hold-N.pkl.gz (held out) from collect_fit.py. Prints
  1. how often the rule bot picks what y5 picks, and a tree of where it doesn't;
  2. two conditional-logit scorers fitted to y5 per age and lane: "count" (the points,
     coins and costs a card brings now) and "full" (count plus colour, lane priority,
     chains, resources and a few situations), with held-out agreement.
Saves the weights to DATA/fit-weights.json for FitBot and the numbers to facts/fit.json.
"""
from paths import DATA, read_records
import json
import subprocess
import sys
from collections import Counter

import numpy as np
import torch

import pb
from facts import Facts
from pick_features import COUNT, FULL, option_matrix
from playbook_bot import COLOUR, priority
from py7wonders_ml.resources import apply_limits

COUNTS = (3, 4, 5, 6, 7)
AGES = ("I", "II", "III")
LANES = ("all", "science", "military")
CATEGORIES = ("brown", "grey", "blue", "yellow", "red", "green", "purple", "stage", "discard")
L2 = 1e-3
FIT_DEALS_MAX = 600  # per count
TREE_SAMPLE = 60_000
CONTEXT = ["players", "age", "cards in hand", "my greens", "my reds", "my coins", "shields minus stronger neighbour",
           "greener neighbour's greens", "stages built", "stages left", "bot lane science", "bot lane military"]
CONTEXT_BINARY = [False] * 10 + [True, True]


def main():
    apply_limits()
    torch.set_num_threads(2)
    facts = Facts("fit")
    train = merge([load("fit", n) for n in COUNTS])
    hold = merge([load("fit-hold", n) for n in COUNTS])
    print(f"{len(train['y5'])} fit decisions, {len(hold['y5'])} held out")
    facts.add("decisions", len(train["y5"]))
    disagreements(hold, facts)

    saved = {}
    for model, names in (("count", COUNT), ("full", FULL)):
        columns = [FULL.index(c) for c in names]
        weights = {}
        for age in AGES:
            for lane in LANES:
                pick = np.flatnonzero((train["age"] == AGES.index(age)) & (train["lane"] == LANES.index(lane)))
                if len(pick):
                    weights[age, lane] = fit(train, pick, columns)
        saved[model] = {f"{a}|{lane}": dict(zip(names, map(float, w))) for (a, lane), w in weights.items()}
        hits = agreement(hold, weights, columns)
        for n in COUNTS:
            facts.add(f"agree.{model}", float(hits[hold["n"] == n].mean()), n)
        print(f"\n## {model} scorer: held-out agreement with y5 " + " / ".join(f"{facts.values[f'agree.{model}'][n]:.0%}" for n in COUNTS))
        cells = list(weights)
        print(" feature".ljust(22) + "".join(f"{a + ' ' + lane[:4]:>10}" for a, lane in cells))
        for k, name in enumerate(names):
            print(f" {name:<21}" + "".join(f"{weights[c][k]:10.2f}" for c in cells))
            for c in cells:
                facts.add(f"w.{model}.{c[0]}.{c[1]}.{name}", float(weights[c][k]))
    # The full scorer fitted only to the seats that won: copy y5's winning games, not all of them.
    columns = list(range(len(FULL)))
    weights = {}
    for age in AGES:
        for lane in LANES:
            pick = np.flatnonzero((train["won"] == 1) & (train["age"] == AGES.index(age)) & (train["lane"] == LANES.index(lane)))
            if len(pick):
                weights[age, lane] = fit(train, pick, columns)
    saved["full-winners"] = {f"{a}|{lane}": dict(zip(FULL, map(float, w))) for (a, lane), w in weights.items()}
    hits = agreement(hold, weights, columns)
    for n in COUNTS:
        facts.add("agree.full-winners", float(hits[hold["n"] == n].mean()), n)
    print("\n## full scorer on winners: held-out agreement with y5 " + " / ".join(f"{facts.values['agree.full-winners'][n]:.0%}" for n in COUNTS))

    # The same full scorer with its own weights at each player count.
    columns = list(range(len(FULL)))
    weights = {}
    for n in COUNTS:
        for age in AGES:
            for lane in LANES:
                pick = np.flatnonzero((train["n"] == n) & (train["age"] == AGES.index(age)) & (train["lane"] == LANES.index(lane)))
                if len(pick):
                    weights[n, age, lane] = fit(train, pick, columns)
    saved["full-by-count"] = {f"{n}|{a}|{lane}": dict(zip(FULL, map(float, w))) for (n, a, lane), w in weights.items()}
    hits = agreement(hold, weights, columns, by_count=True)
    for n in COUNTS:
        facts.add("agree.full-by-count", float(hits[hold["n"] == n].mean()), n)
    print("\n## full scorer per count: held-out agreement with y5 " + " / ".join(f"{facts.values['agree.full-by-count'][n]:.0%}" for n in COUNTS))
    (DATA / "fit-weights.json").write_text(json.dumps(saved, indent=1))
    facts.save()


# ---- Data: one row per option, decisions as offsets into the rows -------------------------------


def load(name, n):
    """Compact arrays for one file, cached: the raw pickles are too big to hold together in 4 GB,
    so each is compacted in its own process first."""
    path = DATA / f"fitc-{name}-{n}.npz"
    if not path.exists():
        subprocess.run([sys.executable, __file__, "compact", name, str(n)], check=True)
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["X"] = out["X"].astype(np.float32)
    return out


def compact(name, n):
    raw = read_records(DATA / f"{name}-{n}.pkl.gz")
    first = min(r["deal"] for r in raw)
    raw = [r for r in raw if r["deal"] < first + FIT_DEALS_MAX]
    X, same, sizes = [], [], []
    cols = {k: [] for k in ("y5", "bot", "agree", "y5_cat", "bot_cat", "age", "lane", "won", "ctx")}
    for r in raw:
        pri = [priority(n, r["age"], r["lane"], c) if k == "build" else 0.0 for k, c in zip(r["kinds"], r["cards"])]
        X.append(option_matrix(r["features"], pri, r, FULL))
        same.append([same_pick(r, r["y5"], j) for j in range(len(r["kinds"]))])
        sizes.append(len(r["kinds"]))
        cols["y5"].append(r["y5"])
        cols["bot"].append(r["bot"])
        cols["agree"].append(same_pick(r, r["y5"], r["bot"]))
        cols["y5_cat"].append(CATEGORIES.index(category(r["kinds"][r["y5"]], r["cards"][r["y5"]])))
        cols["bot_cat"].append(CATEGORIES.index(category(r["kinds"][r["bot"]], r["cards"][r["bot"]])))
        cols["age"].append(AGES.index(r["age"]))
        cols["lane"].append(LANES.index(r["lane"]))
        cols["won"].append(r["rank"] == 1)
        cols["ctx"].append(context(r))
    # Features are small counts and log priorities: float16 keeps them to 3 significant digits.
    np.savez_compressed(DATA / f"fitc-{name}-{n}.npz", X=np.concatenate(X).astype(np.float16), same=np.concatenate(same),
             offsets=np.concatenate([[0], np.cumsum(sizes)]), n=np.full(len(raw), n, np.int8),
             **{k: np.asarray(v, np.float32 if k == "ctx" else np.int16) for k, v in cols.items()})


def merge(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "offsets"}
    starts = np.cumsum([0] + [len(p["X"]) for p in parts[:-1]])
    out["offsets"] = np.concatenate([p["offsets"][:-1] + s for p, s in zip(parts, starts)] + [[len(out["X"])]])
    return out


def category(kind, card):
    return "stage" if kind == "wonder" else "discard" if kind == "discard" else COLOUR[card]


def same_pick(r, i, j):
    """Two options are the same pick when they build the same card, or both build a stage, or both discard.
    Which card goes under a stage or into the discard pile only denies it, so it is not compared."""
    if r["kinds"][i] == r["kinds"][j] and r["kinds"][i] in ("discard", "wonder"):
        return True
    return r["kinds"][i] == r["kinds"][j] and r["cards"][i] == r["cards"][j]


def context(r):
    me, left, right = r["me"], r["left"], r["right"]
    return [r["n"], AGES.index(r["age"]) + 1, r["hand_size"], me["colours"]["green"], me["colours"]["red"],
            me["coins"], me["shields"] - max(left["shields"], right["shields"]),
            max(left["colours"]["green"], right["colours"]["green"]), me["stages"], me["stages_total"] - me["stages"],
            float(r["lane"] == "science"), float(r["lane"] == "military")]


# ---- Fit ----------------------------------------------------------------------------------------


def fit(data, decisions, columns):
    """Conditional logit: P(option) ∝ exp(w · x), fitted to y5's choices.

    Decisions have very different numbers of options (payment variants), so the softmax
    runs over flat option rows grouped by decision instead of a padded batch."""
    start, end = data["offsets"][decisions], data["offsets"][decisions + 1]
    sizes = end - start
    rows = np.concatenate([np.arange(s, e) for s, e in zip(start, end)])
    X = torch.from_numpy(np.ascontiguousarray(data["X"][rows][:, columns]))
    group = torch.from_numpy(np.repeat(np.arange(len(decisions)), sizes))
    chosen = torch.from_numpy(np.cumsum(np.concatenate([[0], sizes[:-1]])) + data["y5"][decisions].astype(np.int64))
    w = torch.zeros(len(columns), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w
        top = torch.zeros(len(decisions)).index_reduce_(0, group, logits.detach(), "amax", include_self=False)
        total = torch.zeros(len(decisions)).index_add_(0, group, torch.exp(logits - top[group]))
        loss = (torch.log(total) + top - logits[chosen]).mean() + L2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def agreement(data, weights, columns, by_count=False):
    """Per held-out decision: does the scorer's top option make y5's pick?"""
    hits = np.zeros(len(data["y5"]), bool)
    for i in range(len(hits)):
        s, e = data["offsets"][i], data["offsets"][i + 1]
        cell = (AGES[data["age"][i]], LANES[data["lane"][i]])
        w = weights[(int(data["n"][i]),) + cell if by_count else cell]
        hits[i] = data["same"][s + int(np.argmax(data["X"][s:e][:, columns] @ w))]
    return hits


# ---- Disagreements ------------------------------------------------------------------------------


def disagreements(data, facts):
    agree = data["agree"].astype(bool)
    for n in COUNTS:
        facts.add("agree.bot", float(agree[data["n"] == n].mean()), n)
    print("## Rule bot picks what y5 picks: " + " / ".join(f"{facts.values['agree.bot'][n]:.0%}" for n in COUNTS))
    for a, age in enumerate(AGES):
        facts.add(f"agree.bot.{age}", float(agree[data["age"] == a].mean()))
    print(" by age: " + ", ".join(f"{a} {facts.values[f'agree.bot.{a}']:.0%}" for a in AGES))
    pairs = Counter((CATEGORIES[b], CATEGORIES[y]) for b, y, ok in zip(data["bot_cat"], data["y5_cat"], agree) if not ok)
    print("\n Most common disagreements (bot took → y5 took), share of all decisions:")
    for (b, y), c in pairs.most_common(12):
        print(f"  {b:>8} → {y:<8} {c / len(agree):5.1%}")
        facts.add(f"pair.{b}.{y}", c / len(agree))
    idx = np.arange(0, len(agree), max(1, len(agree) // TREE_SAMPLE))
    X, y = data["ctx"][idx].astype(float), agree[idx].astype(int)
    bot_cat, y5_cat = data["bot_cat"][idx], data["y5_cat"][idx]
    tree = pb.grow(X, y, 2, 4, len(idx) // 40)

    def outcome(rows):
        top = Counter((CATEGORIES[bot_cat[i]], CATEGORIES[y5_cat[i]]) for i in rows if not y[i]).most_common(2)
        return "; ".join(f"{b}→{t} {c / len(rows):.0%}" for (b, t), c in top)
    print("\n### Where the bot disagrees with y5 (tree on the decision's context)")
    print("\n".join(pb.render(tree, CONTEXT, ("differs", "agrees"), outcome, X, None, "", CONTEXT_BINARY)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["compact"]:
        apply_limits()
        compact(sys.argv[2], int(sys.argv[3]))
    else:
        main()
