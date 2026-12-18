"""Readable features of each legal action, shared by fit_scorer.py (fitting) and FitBot (playing).

Every feature is something a player can count at the table: the points a card scores
now, the science and war points it adds now, coins in and out, its colour, the lane's
priority for it. The engine's v3 action rows (schema_v3.rs) supply the card effects.
"""
import numpy as np

COLOURS_V3 = ("brown", "grey", "blue", "yellow", "red", "green", "purple")  # v3 order, black left out
AGE_WAR = {"I": 1, "II": 3, "III": 5}

# Counting features: what a human adds up for one card.
COUNT = ("stage", "discard", "points now", "science points now", "war points now",
         "coins gained", "coins to neighbours", "coins to bank", "chain build")
# The full scorer adds what a card is for, beyond its points now.
FULL = COUNT + COLOURS_V3 + ("priority", "chains later", "resources", "discounts", "shields",
                             "discard when poor", "stage on last pick", "stage in last three picks",
                             "stage, per stage left")

# Column offsets in a v3 action row (schema_v3.rs: type 4, colour 8, age, chains, stage, gain 25, payment 6).
STAGE, DISCARD, COLOUR0, CHAINS = 1, 2, 4, 13
VP_FLAT, VP_COND, SHIELDS, SCIENCE0, WILD = 15, 16, 17, 18, 21
RESOURCE0, RESOURCE1, COINS, DISCOUNT_RAW, DISCOUNT_MAN = 22, 36, 36, 37, 38
PAY_LEFT, PAY_RIGHT, PAY_TOTAL, CHAIN_FREE = 40, 41, 42, 44  # PAY_TOTAL includes the neighbours' coins


def science_points(counts, wild):
    """Science score with the wildcards placed as well as possible (wildcards are few, so try them all)."""
    assert 0 <= wild <= 4
    best = 0
    for a in range(wild + 1):
        for b in range(wild - a + 1):
            c = (counts[0] + a, counts[1] + b, counts[2] + wild - a - b)
            best = max(best, c[0] ** 2 + c[1] ** 2 + c[2] ** 2 + 7 * min(c))
    return best


def war_points(mine, left, right, age):
    """Military points this age's battles would give at these shield totals."""
    value = AGE_WAR[age]
    return sum(value if mine > x else -1 if mine < x else 0 for x in (left, right))


def option_matrix(rows, priorities, ctx, names):
    """Feature matrix [options, len(names)] for one decision.

    rows: v3 action rows; priorities: the lane's priority per option (0 for non-builds);
    ctx: n, age, hand_size and the me/left/right seat views from seat_view().
    """
    rows = np.asarray(rows, dtype=np.float32)
    me, age = ctx["me"], ctx["age"]
    build = rows[:, 0]
    stage, discard = rows[:, STAGE], rows[:, DISCARD]
    sci_before = science_points(me["science"], me["wild"])
    war_before = war_points(me["shields"], ctx["left"]["shields"], ctx["right"]["shields"], age)
    out = {}
    out["stage"], out["discard"] = stage, discard
    out["points now"] = (rows[:, VP_FLAT] + rows[:, VP_COND]) * 5
    gained = np.round(rows[:, SCIENCE0:SCIENCE0 + 3]).astype(int)
    wild = np.round(rows[:, WILD]).astype(int)
    out["science points now"] = np.array([
        science_points(tuple(me["science"][i] + g[i] for i in range(3)), me["wild"] + w) - sci_before if (g.any() or w) else 0
        for g, w in zip(gained, wild)], dtype=np.float32)
    shields = np.round(rows[:, SHIELDS] * 2)
    out["war points now"] = np.array([
        war_points(me["shields"] + s, ctx["left"]["shields"], ctx["right"]["shields"], age) - war_before if s else 0
        for s in shields], dtype=np.float32)
    out["coins gained"] = rows[:, COINS] * 5
    out["coins to neighbours"] = (rows[:, PAY_LEFT] + rows[:, PAY_RIGHT]) * 5
    out["coins to bank"] = (rows[:, PAY_TOTAL] - rows[:, PAY_LEFT] - rows[:, PAY_RIGHT]) * 5
    out["chain build"] = rows[:, CHAIN_FREE]
    for i, c in enumerate(COLOURS_V3):
        out[c] = rows[:, COLOUR0 + i] * build
    out["priority"] = np.asarray(priorities, dtype=np.float32)
    out["chains later"] = rows[:, CHAINS] * 2 * build
    out["resources"] = rows[:, RESOURCE0:RESOURCE1].sum(1)
    out["discounts"] = (rows[:, DISCOUNT_RAW] + rows[:, DISCOUNT_MAN]) * 2
    out["shields"] = shields
    out["discard when poor"] = discard * (me["coins"] <= 2)
    out["stage on last pick"] = stage * (ctx["hand_size"] == 2)
    out["stage in last three picks"] = stage * (ctx["hand_size"] <= 4)
    out["stage, per stage left"] = stage * (me["stages_total"] - me["stages"])
    return np.stack([out[k] for k in names], axis=1).astype(np.float32)


def seat_view(view, colour):
    """The parts of an observation seat the features read."""
    built = view["built_cards"]
    return {
        "coins": view["coins"], "shields": view["military_strength"], "stages": view["stages_built"],
        "stages_total": view["stages_total"], "science": tuple(view["science_counts"]),
        "wild": view["science_wildcards"], "wonder": view["wonder"],
        "colours": {c: sum(colour[b] == c for b in built) for c in COLOURS_V3},
        "built": tuple(built),
    }
