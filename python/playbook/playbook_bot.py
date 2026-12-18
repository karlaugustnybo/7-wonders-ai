"""A rule bot that plays only by the human playbook in docs/play-like-y5.md.

Lane: science if the board and Age I picks say so, otherwise soldier. Picks: the
lane's card priority list (log Bradley-Terry strength), minus cost, plus simple
military, resource (Age I doubles; Age II doubles the table lacks, and the Caravansery), wonder
and last-card rules. In Age III, the move worth the most
points, with war points discounted while neighbours can still answer and points that count
cards grown by the cards still to come. Used as `py:playbook_bot:PlaybookBot`.
There is one PlaybookBot, holding every rule that has helped in the arena; the subclasses below
each change one rule, as ablations and experiments, and keep the rest.
"""
from paths import DATA
import json

import numpy as np

import py7wonders
from pick_features import VP_COND, option_matrix, seat_view

BT = json.load(open(DATA / "bt.json"))
SCIENCE_BOARDS = {1, 2, 4}  # Babylon, Ephesos, Halikarnassos (wonder index // 2)
DOUBLE_NAMES = {"Timber Yard", "Clay Pit", "Excavation", "Forest Cave", "Tree Farm", "Mine"}
_env = py7wonders.SevenWondersEnv(players=3, seed=0)
COLOUR = _env.card_colors()
NAME = {i: _env.card_name(i) for i in COLOUR}
COLOUR_BY_NAME = {NAME[c]: COLOUR[c] for c in COLOUR}

COIN_COST = 0.12  # score lost per coin paid
CHAIN_BONUS = 0.4
STAGE_VALUE = {"I": -0.6, "II": 0.9, "III": 0.3}
DISCARD_VALUE = -2.0
UNKNOWN_CARD = -1.5
PRODUCES = {"Lumber Yard": "w", "Stone Pit": "s", "Clay Pool": "c", "Ore Vein": "o", "Tree Farm": "wc",
            "Excavation": "sc", "Clay Pit": "co", "Timber Yard": "sw", "Forest Cave": "wo", "Mine": "so",
            "Sawmill": "ww", "Quarry": "ss", "Brickyard": "cc", "Foundry": "oo"}  # w wood, s stone, c clay, o ore
HARD = 10.0  # larger than any gap between two priorities, so a rule with this weight always decides

def priority(n, age, lane, card):
    """The lane's priority for a card (log Bradley-Terry strength); the all-lanes list fills gaps."""
    fallback = BT[f"{n}|{age}|all"]
    table = BT.get(f"{n}|{age}|{lane}") or fallback
    return table.get(NAME[card], fallback.get(NAME[card], UNKNOWN_CARD))


def count(view, colour):
    return sum(COLOUR[c] == colour for c in view["built_cards"])


class PlaybookBot:
    use_lane = True
    use_military = True
    coin_cost = COIN_COST
    chain_bonus = CHAIN_BONUS
    stage_value = STAGE_VALUE
    last_pick_stage = {"I": 1.0, "II": 1.0, "III": 1.0}  # stage bonus on an age's last pick
    brown_bonus = HARD  # rule 7: in Age I a double brown comes first
    first_brown_bonus = 1.0  # rule 7: the first single brown gets a nudge, not a rule
    bought_red_cost = HARD  # rule 7: in Age I never buy resources for a red
    count_points_iii = True  # Age III: take the move that scores the most points now (covers guilds too)
    count_points_hand_ii = 0  # Age II: count points too once the hand is this small (0: never)
    keep_up_bonus = 0.6  # a red when a neighbour has as many shields or more
    bought_red_cost_ii = 0.0  # Age II: a red that needs resources bought from neighbours
    war_now = 1.0  # Age III: weight on war points at today's shields, on the last pick
    war_early = 0.5  # ... and with seven cards in hand, when neighbours can still answer (linear between)
    scarce_brown_ii = 0.7  # Age II double brown: per unit of scarcity below 3 (twice my units of it plus my neighbours')
    scarce_grey = {"I": 0.0, "II": 0.0}  # a grey whose good neither I nor my neighbours make (y5 Age I military lane: 22%, bot 3%)
    caravansery_bonus = 1.0  # Age II: the Caravansery (any raw resource) before a red; y5 takes it 80% in the military lane
    growth = 0.3  # Age III: points that count cards (guilds, Haven...) grow by this share with seven cards in hand, none at the end

    def lane(self, obs) -> str:
        me = obs["self"]
        greens = count(me, "green")
        doubles = sum(NAME[c] in DOUBLE_NAMES for c in me["built_cards"])
        board_science = me["wonder"] // 2 in SCIENCE_BOARDS
        if obs["age"] == "I":
            if greens >= 1 and doubles == 0:
                return "science"
            if board_science and doubles == 0:
                return "science"
            return "military" if doubles else "all"
        neighbour_greens = max(count(x, "green") for x in (obs["left"], obs["right"]))
        if greens >= 2:
            return "science"
        if greens == 1 and doubles == 0 and neighbour_greens <= 1:
            return "science"
        return "military"

    def card_score(self, obs, name, base):
        """A card's priority. Subclasses change how one card is valued here."""
        return base + self.caravansery_bonus * (name == "Caravansery" and obs["age"] == "II")

    def resource_rule(self, obs, name, colour, pay):
        """Resource rules: rule 7 in Age I, scarce browns (and greys) later. pay: (left, right, bank
        coins, left coins, right coins, free reason, ...)."""
        if colour == "grey" and obs["age"] in self.scarce_grey:
            owners = [x for x in ("self", "left", "right") if any(NAME[c] == name for c in obs[x]["built_cards"])]
            return self.scarce_grey[obs["age"]] * (not owners)
        if obs["age"] == "II" and colour == "brown":
            return self.scarce_brown_ii * max(0, 3 - supply(obs, PRODUCES[name][0]))
        if obs["age"] != "I":
            return 0.0
        if colour == "brown":
            if name in DOUBLE_NAMES:
                return self.brown_bonus
            return self.first_brown_bonus * (count(obs["self"], "brown") == 0)
        if colour == "red":
            return -self.bought_red_cost * (pay[3] + pay[4] > 0)
        return 0.0

    def point_weights(self, obs):
        """POINT_WEIGHTS with war points weighted by how late in the age it is."""
        late = (7 - len(obs["hand"])) / 5  # 0 with seven cards, 1 with two
        weights = POINT_WEIGHTS.copy()
        weights[POINT_FEATURES.index("war points now")] = self.war_early + (self.war_now - self.war_early) * late
        return weights

    def act(self, env, player):
        legal = env.legal_actions(player=player)
        if len(legal) <= 1:
            return 0
        obs = env.observation(player)
        n, age = obs["num_players"], obs["age"]
        lane = self.lane(obs) if self.use_lane else "all"
        if (age == "III" and self.count_points_iii) or (age == "II" and len(obs["hand"]) <= self.count_points_hand_ii):
            early = (len(obs["hand"]) - 2) / 5
            points = point_values(env, player, obs, legal, lane, self.point_weights(obs), self.growth * early)
            return int(np.argmax(points))
        table = BT.get(f"{n}|{age}|{lane}") or BT[f"{n}|{age}|all"]
        fallback = BT[f"{n}|{age}|all"]
        me = obs["self"]
        gap = me["military_strength"] - max(obs["left"]["military_strength"], obs["right"]["military_strength"])
        last_pick = len(obs["hand"]) == 2
        best, best_score = 0, -1e9
        for i, a in enumerate(legal):
            kind = a[0]
            if kind == "build":
                name, colour = NAME[a[1]], COLOUR[a[1]]
                pay = a[2]
                score = self.card_score(obs, name, table.get(name, fallback.get(name, UNKNOWN_CARD)))
                score -= self.coin_cost * (pay[2] + pay[3] + pay[4])
                score += self.chain_bonus * (pay[5] == "chain")
                score += self.resource_rule(obs, name, colour, pay)
                if colour == "red" and self.use_military:
                    if lane == "science":
                        score -= 2.0
                    elif age == "III" and gap >= 1:
                        score -= 1.0  # already ahead: don't overshoot (only without the Age III count)
                    elif gap <= 0 and age != "III":
                        score += self.keep_up_bonus  # keep up with the stronger neighbour
                    if age == "II":
                        score -= self.bought_red_cost_ii * (pay[3] + pay[4] > 0)
            elif kind == "wonder":
                pay = a[3]
                score = self.stage_value[age] - self.coin_cost * (pay[2] + pay[3] + pay[4]) + (self.last_pick_stage[age] if last_pick else 0.0)
            else:
                score = DISCARD_VALUE + (0.8 if me["coins"] < 3 else 0.0)
            if score > best_score:
                best, best_score = i, score
        return best


def made(view, resource):
    """Units of a raw resource a seat's browns make. Wonder boards not counted."""
    return sum(PRODUCES.get(NAME[c], "").count(resource) for c in view["built_cards"])


def supply(obs, resource):
    """Twice the units of a resource my browns make, plus my neighbours'."""
    return 2 * made(obs["self"], resource) + made(obs["left"], resource) + made(obs["right"], resource)


POINT_FEATURES = ("points now", "science points now", "war points now", "coins gained", "coins to neighbours", "coins to bank")
# Three coins are a point; a coin paid to a neighbour also gives them that third of a point.
POINT_WEIGHTS = np.array([1.0, 1.0, 1.0, 1 / 3, -2 / 3, -1 / 3], np.float32)
POINT_TIEBREAK = 0.01  # per unit of lane priority, so equal points fall to the card list


def point_values(env, player, obs, legal, lane, weights, growth=0.0):
    """What each legal move adds in points now, counting coins at three to the point, plus a
    tiebreak by the lane's card list. growth: the share by which points that count cards are expected
    to grow before the game ends. The best move is its argmax."""
    n, age = obs["num_players"], obs["age"]
    flat, ids = env.action_features_v3(player)
    assert len(ids) == len(legal), "features follow legal_actions order"
    rows = np.asarray(flat, np.float32).reshape(len(legal), -1)
    pri = [priority(n, age, lane, a[1]) if a[0] == "build" else UNKNOWN_CARD for a in legal]
    ctx = {"age": age, "hand_size": len(obs["hand"]),
           **{k: seat_view(obs[k2], COLOUR) for k, k2 in (("me", "self"), ("left", "left"), ("right", "right"))}}
    points = option_matrix(rows, pri, ctx, POINT_FEATURES) @ weights + growth * 5 * rows[:, VP_COND]
    return points + POINT_TIEBREAK * np.asarray(pri, np.float32)


# Ablations: one rule removed or reweighted, the rest kept.

class NoLane(PlaybookBot):
    use_lane = False


class NoMilitary(PlaybookBot):
    use_military = False


class NoCost(PlaybookBot):
    coin_cost = 0.0


class NoChain(PlaybookBot):
    chain_bonus = 0.0


class NoStage(PlaybookBot):
    stage_value = {"I": -0.6, "II": -0.6, "III": -0.6}
    last_pick_stage = {"I": 0.0, "II": 0.0, "III": 0.0}


class NoLastPickStage(PlaybookBot):
    """No stage bonus on an age's last pick (rule 12)."""

    last_pick_stage = {"I": 0.0, "II": 0.0, "III": 0.0}


class NoPointsIII(PlaybookBot):
    """Age III by the card list, like Ages I and II."""

    count_points_iii = False


class NoWarLate(PlaybookBot):
    """Age III war points count in full at any hand size."""

    war_early = 1.0


class NoGrowth(PlaybookBot):
    """Age III points that count cards count only today's cards."""

    growth = 0.0


class NoScarceBrown(PlaybookBot):
    """Age II browns are just cards."""

    scarce_brown_ii = 0.0


class NoCaravansery(PlaybookBot):
    caravansery_bonus = 0.0


class NoResource(PlaybookBot):
    """Without rule 7."""

    brown_bonus = 0.0
    first_brown_bonus = 0.0
    bought_red_cost = 0.0


class SoftResource(PlaybookBot):
    """Rule 7 as a nudge (+1 / -1) instead of a hard rule."""

    brown_bonus = 1.0
    first_brown_bonus = 1.0
    bought_red_cost = 1.0


class NoBoughtRed(PlaybookBot):
    """Rule 7's brown half only."""

    bought_red_cost = 0.0


class NoBrownBonus(PlaybookBot):
    """Rule 7's red half only."""

    brown_bonus = 0.0
    first_brown_bonus = 0.0


class NoFirstBrown(PlaybookBot):
    """Rule 7 for double browns only: a single brown is just a card."""

    first_brown_bonus = 0.0


class HardFirstBrown(PlaybookBot):
    """The first single brown as a hard rule too."""

    first_brown_bonus = HARD


class CoinHigh(PlaybookBot):
    coin_cost = 0.25


class CoinLow(PlaybookBot):
    coin_cost = 0.06


class StageHigh(PlaybookBot):
    stage_value = {"I": -0.6, "II": 1.6, "III": 0.6}


class StageLow(PlaybookBot):
    stage_value = {"I": -0.6, "II": 0.4, "III": 0.0}


# Experiments: a rule the arena has not (yet) accepted.

class RedII(PlaybookBot):
    """Age II: no keep-up bonus, and a bought red costs one priority unit."""

    keep_up_bonus = 0.0
    bought_red_cost_ii = 1.0


class NoKeepUp(PlaybookBot):
    keep_up_bonus = 0.0


class PointsLateII(PlaybookBot):
    count_points_hand_ii = 3


class PointsII(PlaybookBot):
    count_points_hand_ii = 7


def greens_against_neighbour(obs):
    return count(obs["self"], "green"), max(count(x, "green") for x in (obs["left"], obs["right"]))


class Y5Age(PlaybookBot):
    """Diagnostic: y5 picks for this seat in one age, the bot in the others. Shows which age's
    picks cost the bot the most against y5."""

    y5_age = None
    hand_min, hand_max = 0, 7  # y5 picks only with this many cards in hand
    _y5 = None

    def act(self, env, player):
        obs = env.observation(player)
        if obs["age"] != self.y5_age or not self.hand_min <= len(obs["hand"]) <= self.hand_max:
            return super().act(env, player)
        if Y5Age._y5 is None:
            from arena_one import Y5
            from py7wonders_ml import benchmark
            Y5Age._y5 = benchmark.opponent_agent(Y5, salt=0)
        return Y5Age._y5.act(env, player)


class Y5AgeI(Y5Age):
    y5_age = "I"


class Y5AgeII(Y5Age):
    y5_age = "II"


class Y5AgeIII(Y5Age):
    y5_age = "III"


class Y5AgeIEarly(Y5Age):
    y5_age, hand_min = "I", 5


class Y5AgeILate(Y5Age):
    y5_age, hand_max = "I", 4


class Y5AgeIIEarly(Y5Age):
    y5_age, hand_min = "II", 5


class Y5AgeIILate(Y5Age):
    y5_age, hand_max = "II", 4


class ScarceGrey(PlaybookBot):
    scarce_grey = {"I": 1.0, "II": 1.0}


class ScarceGreyI(PlaybookBot):
    scarce_grey = {"I": 1.0, "II": 0.0}


class ScarceGreyHigh(PlaybookBot):
    scarce_grey = {"I": 2.0, "II": 1.0}


class NeighbourCoinThird(PlaybookBot):
    """Age III: a coin to a neighbour costs a third of a point, like a coin to the bank."""

    def point_weights(self, obs):
        weights = super().point_weights(obs)
        weights[POINT_FEATURES.index("coins to neighbours")] = -1 / 3
        return weights


class Crowded(PlaybookBot):
    """Leave science to a neighbour who is ahead in greens."""

    def lane(self, obs):
        lane = super().lane(obs)
        if lane == "science" and obs["age"] != "I":
            greens, neighbour = greens_against_neighbour(obs)
            if neighbour > greens and greens <= 2:
                return "military"
        return lane


class NeverScience(PlaybookBot):
    """Rule 13 at its bluntest: never take the science lane."""

    def lane(self, obs):
        lane = super().lane(obs)
        return "military" if lane == "science" else lane


class ReadTable(PlaybookBot):
    """Science only when no neighbour is already a clear scientist (2+ greens ahead of you)."""

    def lane(self, obs):
        lane = super().lane(obs)
        if lane == "science" and obs["age"] != "I":
            greens, neighbour = greens_against_neighbour(obs)
            if neighbour >= 2 and greens < 3:
                return "military"
        return lane


class WarFree(PlaybookBot):
    """Read the table: in Age II, a neighbour with no shields is a war you can win cheaply (Age III counts points)."""

    def card_score(self, obs, name, base):
        score = super().card_score(obs, name, base)
        if COLOUR_BY_NAME.get(name) != "red" or obs["age"] == "I":
            return score
        weakest = min(obs["left"]["military_strength"], obs["right"]["military_strength"])
        if weakest == 0 and obs["self"]["military_strength"] <= 1:
            return score + 1.0
        return score


import random as _random


class StyleBot(PlaybookBot):
    """A one-style opponent: competent card sense (the all-lanes list) plus a fixed bias toward its
    style's colours. `epsilon` > 0 makes a poor player that picks a random legal move that often.
    It plays none of PlaybookBot's resource or Age III rules, so the mixed tables keep their opponents."""

    forced_lane = "all"
    colour_bonus: dict = {}
    stage_bonus = 0.0
    epsilon = 0.0
    use_military = False
    brown_bonus = 0.0
    first_brown_bonus = 0.0
    bought_red_cost = 0.0
    count_points_iii = False
    scarce_brown_ii = 0.0
    scarce_grey = {"I": 0.0, "II": 0.0}
    caravansery_bonus = 0.0

    def __init__(self):
        self._rng = _random.Random(id(self))

    def lane(self, obs):
        return self.forced_lane

    def card_score(self, obs, name, base):
        return base + self.colour_bonus.get(COLOUR_BY_NAME[name], 0.0)

    def act(self, env, player):
        legal = env.legal_actions(player=player)
        if self.epsilon > 0 and len(legal) > 1 and self._rng.random() < self.epsilon:
            return self._rng.randrange(len(legal))
        self.stage_value = {age: value + self.stage_bonus for age, value in STAGE_VALUE.items()}
        return super().act(env, player)


def _style(name, lane, bonus, stage=0.0):
    good = type(name, (StyleBot,), {"forced_lane": lane, "colour_bonus": bonus, "stage_bonus": stage})
    poor = type(name + "Poor", (good,), {"epsilon": 0.35})
    return good, poor


StyleScience, StyleSciencePoor = _style("StyleScience", "science", {"green": 6.0, "grey": 2.0})
StyleMilitary, StyleMilitaryPoor = _style("StyleMilitary", "military", {"red": 6.0, "brown": 1.0})
StyleCivic, StyleCivicPoor = _style("StyleCivic", "all", {"blue": 6.0})
StyleMerchant, StyleMerchantPoor = _style("StyleMerchant", "all", {"yellow": 6.0})
StyleGuild, StyleGuildPoor = _style("StyleGuild", "all", {"purple": 8.0, "brown": 2.0, "grey": 1.0})
StyleWonder, StyleWonderPoor = _style("StyleWonder", "all", {}, stage=5.0)


class StyleBanker(StyleBot):
    """Hoards: values coins highly and discards for 3 coins whenever nothing is cheap."""

    coin_cost = 0.35

    def act(self, env, player):
        global DISCARD_VALUE
        saved = DISCARD_VALUE
        DISCARD_VALUE = -1.0
        try:
            return super().act(env, player)
        finally:
            DISCARD_VALUE = saved


class StyleBuyer(StyleBot):
    """Owns no production: never builds browns or greys, buys everything from its neighbours."""

    colour_bonus = {"brown": -8.0, "grey": -8.0}
    coin_cost = 0.0


class StyleChainer(StyleBot):
    """Chases chains: a free chain build is worth a lot, and so is any card that starts one."""

    chain_bonus = 4.0
    coin_cost = 0.3


class StyleDenier(StyleBot):
    """Hate-drafts: favours the colour the seat it passes to has collected most."""

    def act(self, env, player):
        obs = env.observation(player)
        receiver = obs["right"] if obs["age"] == "II" else obs["left"]
        counts = {}
        for c in receiver["built_cards"]:
            counts[COLOUR[c]] = counts.get(COLOUR[c], 0) + 1
        top = max(counts, key=counts.get) if counts else None
        self.colour_bonus = {top: 4.0} if top in ("green", "red", "blue", "yellow", "purple") else {}
        return super().act(env, player)


StyleBankerPoor = type("StyleBankerPoor", (StyleBanker,), {"epsilon": 0.35})
StyleBuyerPoor = type("StyleBuyerPoor", (StyleBuyer,), {"epsilon": 0.35})
StyleChainerPoor = type("StyleChainerPoor", (StyleChainer,), {"epsilon": 0.35})
StyleDenierPoor = type("StyleDenierPoor", (StyleDenier,), {"epsilon": 0.35})


class FitBot(PlaybookBot):
    """Scores every legal action with weights fitted to y5's picks (fit_scorer.py), one set per age
    and lane. Only the lane is PlaybookBot's; the features are pick_features.FULL, all countable at the table."""

    model = "full"
    _weights = None

    def weights(self, age, lane):
        if FitBot._weights is None:
            FitBot._weights = json.load(open(DATA / "fit-weights.json"))
        cell = FitBot._weights[self.model][f"{age}|{lane}"]
        return list(cell), np.array(list(cell.values()), np.float32)

    def act(self, env, player):
        legal = env.legal_actions(player=player)
        if len(legal) <= 1:
            return 0
        obs = env.observation(player)
        n, age = obs["num_players"], obs["age"]
        lane = self.lane(obs)
        names, w = self.weights(age, lane)
        flat, ids = env.action_features_v3(player)
        assert len(ids) == len(legal), "features follow legal_actions order"
        rows = np.asarray(flat, np.float32).reshape(len(legal), -1)
        pri = [priority(n, age, lane, a[1]) if a[0] == "build" else 0.0 for a in legal]
        ctx = {"age": age, "hand_size": len(obs["hand"]),
               **{k: seat_view(obs[k2], COLOUR) for k, k2 in (("me", "self"), ("left", "left"), ("right", "right"))}}
        return int(np.argmax(option_matrix(rows, pri, ctx, names) @ w))


class CountBot(FitBot):
    """FitBot with only the counting features: points, science and war points now, coins in and out."""

    model = "count"

