"""Why does the network break the human tactics? Paired counterfactuals.

    cd python && uv run python -m py7wonders_ml.tactic_probe --agent ckpt:PATH [--players 3] [--deals 300]

Plays self-play games with an action-scoring network in every seat. At each
decision that matches a probe (say, a red card is buildable but the policy
builds something else), it snapshots the table and replays that step with
the seat's move replaced by the probe's alternative: the policy's own
best-scored move of the other kind. The network then finishes the game in
every seat. The engine is deterministic given the state, so the policy's
branch is the main game itself and the comparison is paired on the same deal
and the same future hands.

Each row reports, for the probed seat, alternative minus policy: rank score
x 100 (fraction of opponents beaten), points, and points by category, with
the share of spots where the alternative ranked better and the mean logit gap
by which the policy preferred its own move. A negative difference means the
policy's departure from the human tactic is right, at least against itself.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

import py7wonders

from . import benchmark
from .action_net import ActionScoringAgent, plays_canonical
from .resources import apply_limits

CATEGORIES = ("civilian", "military", "treasury", "science", "commercial", "wonder")
SPOTS_PER_GAME_MAX = 64  # bounds the branches one game can spawn


def main() -> None:
    apply_limits()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, help="ckpt:PATH of an action-scoring network")
    ap.add_argument("--players", type=int, default=3)
    ap.add_argument("--deals", type=int, default=300)
    args = ap.parse_args()
    assert 3 <= args.players <= 7, "the base game seats 3 to 7 players"
    assert 0 < args.deals <= 1000, "deals must be in 1..1000"
    agent = benchmark.load_agent(args.agent)
    assert isinstance(agent, ActionScoringAgent), "probes need the network's scores"
    assert plays_canonical(agent.model), "probes branch on canonical actions"

    rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for deal in range(args.deals):
        for probe, tag, delta in play_and_probe(agent, args.players, deal):
            rows[probe, tag].append(delta)
    report(rows, args)


def play_and_probe(agent, n: int, deal: int):
    """One self-play game, then one branch per probe spot; yields (probe, tag, delta)."""
    env = py7wonders.SevenWondersEnv(players=n, seed=benchmark.DEAL_BASE + deal)
    env.reset()
    spots = []
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            break
        snapshot = env.snapshot()
        joint, found = [], []
        for p in range(n):
            canonical = env.legal_actions(p, canonical=True)
            if not canonical:  # seat sits this step out
                joint.append(None)
                continue
            logits = agent.scores(env, p)
            choice = int(logits.argmax())
            joint.append(canonical[choice])
            context = seat_context(env, p, n)
            for probe, test in PROBES.items():
                hit = test(context, canonical, logits, choice)
                if hit is not None:
                    alternative, tag = hit
                    gap = float(logits[choice] - logits[alternative])
                    found.append((probe, tag, p, canonical[alternative], gap, context))
        spots += [(snapshot, list(joint), *spot) for spot in found]
        env.step(joint)
    assert env.is_done(), f"deal {deal} still running after {benchmark.STEPS_MAX} steps"
    base = outcomes(env, n)
    final_reds = [sum(COLOURS[c] == "red" for c in env.observation(p)["self"]["built_cards"]) for p in range(n)]
    if len(spots) > SPOTS_PER_GAME_MAX:  # a uniform sample keeps every age equally likely to be probed
        keep = np.random.default_rng(deal).choice(len(spots), SPOTS_PER_GAME_MAX, replace=False)
        spots = [spots[i] for i in sorted(keep)]
    for snapshot, joint, probe, tag, p, alternative, gap, context in spots:
        env.restore(snapshot)
        joint[p] = alternative
        env.step(joint)
        finish(agent, env, n)
        branch = outcomes(env, n)
        receiver = context["receiver"]
        delta = {key: branch[p][key] - base[p][key] for key in base[p]}
        delta["receiver science"] = branch[receiver]["science"] - base[receiver]["science"]
        delta["logit gap"] = gap
        if probe == "war":
            tag += ", seat ends with no red" if final_reds[p] == 0 else ", seat ends with reds"
        yield probe, tag, delta


def finish(agent, env, n: int) -> None:
    for _ in range(benchmark.STEPS_MAX):
        if env.is_done():
            return
        env.step([env.legal_actions(p)[agent.act(env, p)] if env.legal_actions(p) else None for p in range(n)])
    raise AssertionError("branch still running after STEPS_MAX steps")


def outcomes(env, n: int) -> list[dict]:
    result = env.result()
    ranks = result["ranks"]
    rows = []
    for p in range(n):
        beaten = sum((ranks[p] < ranks[q]) + 0.5 * (ranks[p] == ranks[q]) for q in range(n) if q != p)
        row = {c: result["breakdowns"][p][c] for c in CATEGORIES}
        row["rank x100"] = 100.0 * beaten / (n - 1)
        row["points"] = result["scores"][p]
        rows.append(row)
    return rows


def seat_context(env, p: int, n: int) -> dict:
    obs = env.observation(p)
    age = obs["age"]
    receiver = (p + (1 if age in ("I", "III") else -1)) % n
    neighbours = [env.observation(q)["self"]["military_strength"] for q in ((p - 1) % n, (p + 1) % n)]
    return {
        "age": age,
        "turn": obs["turn"],
        "hand colours": [COLOURS[c] for c in obs["hand"]],
        "own science": sum(obs["self"]["science_counts"]) + obs["self"]["science_wildcards"],
        "receiver science": sum(env.observation(receiver)["self"]["science_counts"]),
        "receiver": receiver,
        "coins": obs["self"]["coins"],
        "lead": obs["self"]["military_strength"] - max(neighbours),
    }


# ---- Probes ------------------------------------------------------------------
# Each takes (context, canonical actions, logits, policy choice) and returns
# (alternative index, tag) when the decision is a spot, else None.


def probe_war(context, actions, logits, choice):
    """Human rule: stay in the war. Alternative: the best red build the policy passed up."""
    reds = [i for i, a in enumerate(actions) if a[0] == "build" and COLOURS[a[1]] == "red"]
    if not reds or choice in reds:
        return None
    return best(reds, logits), f"Age {context['age']}"


def probe_deny(context, actions, logits, choice):
    """Hate-draft a green from a science player downstream (passer not in science).

    Tagged by what the policy did, so the alternative is the opposite: keep
    the greens in the hand if it denied, take one out if it passed them on."""
    if not (context["receiver science"] >= 3 and context["own science"] <= 1 and context["turn"] < 6):
        return None
    removes = [i for i, a in enumerate(actions) if a[0] in ("build", "wonder", "discard") and COLOURS[a[1]] == "green"]
    keeps = [i for i in range(len(actions)) if i not in removes]
    if not removes or not keeps:
        return None
    if choice in removes:
        return best(keeps, logits), f"Age {context['age']}, policy denied: pass the green on"
    return best(removes, logits), f"Age {context['age']}, policy passed it on: deny"


def probe_spend(context, actions, logits, choice):
    """Human rule: spend coins. Age III, 6+ coins, the policy pays no one: buy instead."""
    if context["age"] != "III" or context["coins"] < 6 or paid(actions[choice]) > 0:
        return None
    buys = [i for i, a in enumerate(actions) if paid(a) > 0]
    return (best(buys, logits), f"coins {'6-9' if context['coins'] < 10 else '10+'}") if buys else None


def probe_early_wonder(context, actions, logits, choice):
    """Human rule: about one stage per age. Age I, a stage is legal, the policy skips it."""
    if context["age"] != "I" or actions[choice][0] == "wonder":
        return None
    stages = [i for i, a in enumerate(actions) if a[0] == "wonder"]
    return (best(stages, logits), f"Age I turn {context['turn']}") if stages else None


def probe_overshoot(context, actions, logits, choice):
    """Human rule: win by just enough. Age III, already ahead of both neighbours, the policy builds a red."""
    a = actions[choice]
    if context["age"] != "III" or context["lead"] <= 0 or a[0] != "build" or COLOURS[a[1]] != "red":
        return None
    others = [i for i, b in enumerate(actions) if not (b[0] == "build" and COLOURS[b[1]] == "red")]
    return (best(others, logits), f"lead {'1-2' if context['lead'] <= 2 else '3+'}") if others else None


def probe_control(context, actions, logits, choice):
    """Scale for the rest: the policy's second choice of any kind, on turns 2 and 5 of each age."""
    if context["turn"] not in (2, 5) or len(actions) < 2:
        return None
    return best([i for i in range(len(actions)) if i != choice], logits), f"Age {context['age']}"


PROBES = {
    "control": probe_control,
    "war": probe_war,
    "deny": probe_deny,
    "spend": probe_spend,
    "early wonder": probe_early_wonder,
    "overshoot": probe_overshoot,
}


def best(indices: list[int], logits: np.ndarray) -> int:
    return max(indices, key=lambda i: logits[i])


def paid(action) -> int:
    if action[0] == "build":
        return action[2][3] + action[2][4]
    if action[0] == "wonder":
        return action[3][3] + action[3][4]
    return 0


def _colours() -> dict[int, str]:
    return py7wonders.SevenWondersEnv(players=3, seed=0).card_colors()


COLOURS = _colours()


def report(rows: dict[tuple[str, str], list[dict]], args) -> None:
    print(f"{args.agent}: {args.players}p self-play, {args.deals} deals; alternative minus policy, mean ± se")
    print(f"{'probe / spot':<58}{'n':>6}{'rank x100':>16}{'points':>14}{'alt better':>11}{'gap':>6}  by category")
    for probe in PROBES:
        for (name, tag), deltas in sorted(rows.items()):
            if name != probe:
                continue
            rank = np.array([d["rank x100"] for d in deltas])
            points = np.array([d["points"] for d in deltas])
            parts = {c: np.mean([d[c] for d in deltas]) for c in (*CATEGORIES, "receiver science")}
            by_category = " ".join(f"{c[:4]} {v:+.1f}" for c, v in parts.items() if abs(v) >= 0.15)
            print(
                f"{name + ': ' + tag:<58}{len(deltas):>6}{ms(rank):>16}{ms(points):>14}"
                f"{np.mean(rank > 0):>11.0%}{np.mean([d['logit gap'] for d in deltas]):>6.1f}  {by_category}"
            )


def ms(a: np.ndarray) -> str:
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    return f"{a.mean():+.1f} ± {se:.1f}"


if __name__ == "__main__":
    main()
