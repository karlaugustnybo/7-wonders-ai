"""The base game of 7 Wonders in PyTorch, for self-play and search rollouts
on a GPU.

Rust (`crates/engine`) stays the reference. This module plays the base game
(3-7 players, Day and Night sides) with canonical payments and emits the
same schema-v3 observation and action features, so checkpoints run on it
unchanged. `test_gpu_engine.py` plays it in lockstep with `VecEnv` and
compares every step.

State is a few primitive tensors per table (`State`). Everything a rule or a
feature reads (production, science, discounts, colour counts, pending
points) is derived each step from the built cards and Wonder stages with one
matmul (`derive`).

Payments: raw and manufactured resources are priced independently, since
every choice slot lies within one of the two categories. The canonical plan
(fewest coins, then the most coins to the neighbour ahead) is therefore the
per-category optimum, summed. Each category's cost parts are split over
(left, right, own) by static tables, and whether a seat can produce a part
is a Hall check over the category's few sub-costs (`Content`).

Drafting actions sit in 21 fixed slots per seat (hand position x
[discard, build, wonder]), in Rust's canonical order; a duplicate card's
slots stay empty, as canonical payments collapse it onto the first copy.
With the additional wonders a position has a fourth slot, a stage's second
effect (Carthage); a board then has a row in the static tables for every set
of second effects taken, and `State.wonder` moves to the row that fits.
Halikarnassos' discard builds index pile positions, on the rare tables in
that phase.

`gpu_leaders` extends these classes with the Leaders expansion, and
`gpu_edifice` with Edifice.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, fields

import numpy as np
import torch

import py7wonders

HAND_MAX = 7
# A stage's second effect only exists with the additional wonders, and a stage
# that joins the Age's Edifice (either effect) with Edifice (`Content.verbs`).
VERB_DISCARD, VERB_BUILD, VERB_WONDER, VERB_WONDER_SECOND, VERB_JOIN, VERB_JOIN_SECOND = 0, 1, 2, 3, 4, 5
PILE_MAX = 152
# Every card dealt can end in the pile, and the base game deals at most 21
# per seat: so a pile never overflows and no step needs to check it.
assert PILE_MAX >= 7 * 3 * HAND_MAX  # seats * ages * cards per hand
COMPILED = ("derive", "legal", "observe", "action_dynamic", "features")
# Engine modes: torch.compile's mode for the COMPILED parts, None = eager.
# CUDA graphs (mode "reduce-overhead") were slower than "compiled" at every
# size on molab (gpu-bench-12): outputs must be copied out of each replay,
# and varying sizes re-record.
ENGINE_MODES = {"eager": None, "compiled": "default"}
COMPILED_SHAPES_MAX = 128  # (engine, table count) pairs one process compiles
STAGES_MAX = 4
TURNS = 6
COLORS = 8
# Colours 0-7, Wonder stages 8, any colour 9 (`gpu_export::category_index`).
CATEGORIES = 10
OBSERVATION_SIZE = 309
ACTION_FEATURES = 46
SEAT_FEATURES = 42
HEADER_WORDS = 16
SEAT_WORDS = 48
RAW = (0, 1, 2, 3)
MANUFACTURED = (4, 5, 6)
STARTING_COINS = 3
# Payment keys pack (coins, coins to the leader) as coins * KEY_SCALE +
# (KEY_SCALE - 1 - to_leader), so the smallest key is the canonical plan.
KEY_SCALE = 64
KEY_NONE = 1 << 30
PURPLE = 6
PHASE_DRAFT, PHASE_DISCARD_BUILD, PHASE_OVER = 0, 1, 2
# `State.owed` bits of the boards' discard builds (`engine::state::DiscardBuild`);
# bit 0 is Solomon's. The lowest resolves first.
OWED_HALIKARNASSOS, OWED_CARTHAGE = 2, 4
SIDES = ("day", "night", "random")

# Action feature columns (schema_v3.rs `encode_action_v3`).
COL_STAGE = 14
COL_VP_CONDITIONAL = 16
COL_COINS = 36
COL_PAYMENT = 40
DYNAMIC = 8  # columns `action_dynamic` fills in the base game: 16, 36 and 40-45


def takes_second(verb: torch.Tensor) -> torch.Tensor:
    """Which slots' verbs take a stage's second effect."""
    return (verb >= VERB_WONDER) & (verb % 2 == 1)


def state_words(players: int) -> int:
    return HEADER_WORDS + players * SEAT_WORDS + PILE_MAX


class _Layout:
    """Named column ranges of one accumulated row."""

    def __init__(self, widths: dict[str, int]):
        self.slices: dict[str, slice] = {}
        at = 0
        for name, width in widths.items():
            self.slices[name] = slice(at, at + width)
            at += width
        self.width = at

    def __getitem__(self, name: str) -> slice:
        return self.slices[name]


def _f32_div(value: float, divisor: float) -> np.float32:
    """`value as f32 / divisor` exactly as Rust rounds it."""
    return np.float32(value) / np.float32(divisor)


def _seat_weights(target: int, category: int, multiplier: int) -> np.ndarray:
    """A PointsPer/CoinsPer effect as weights over (self, left, right) x category."""
    seats = {0: (0,), 1: (1,), 2: (2,), 3: (1, 2), 4: (0, 1, 2)}[target]
    out = np.zeros(3 * CATEGORIES, np.int64)
    for seat in seats:
        out[seat * CATEGORIES + category] += multiplier
    return out


class Content:
    """Static tables for the base game, built from `py7wonders.base_content()`.

    Asserts every assumption the vectorised rules make, so a content change
    the engine cannot model fails here rather than diverging from Rust.
    """

    EXPANSIONS = ("",)  # the modules whose Wonders are dealt
    # Stage effects beyond the base game's, which a subclass applies itself.
    STAGE_POWERS: tuple[str, ...] = ()
    JOINS = False  # a stage may join an Edifice
    ACTION_EXTRA = 0  # action columns per drafting slot after the base game's

    def __init__(self, device: torch.device | str = "cpu", additional_wonders: bool = False):
        self.device = torch.device(device)
        self.additional_wonders = additional_wonders
        expansions = (*self.EXPANSIONS, "additional") if additional_wonders else self.EXPANSIONS
        data = py7wonders.base_content()
        # Expansion content never enters a base deal; base ids come first.
        cards = [c for c in data["cards"] if c["expansion"] == ""]
        wonders = _board_rows([w for w in data["wonders"] if w["expansion"] in expansions])
        assert [c["id"] for c in cards] == list(range(len(cards))), (
            "base card ids are a prefix"
        )
        self.num_cards = len(cards)
        self.num_wonders = len(wonders)
        # A slot per verb and hand position; the fourth verb costs every table, so only where a board needs it.
        self.verbs = 1 + (VERB_WONDER_SECOND if any(w["second_mask"] for w in wonders) else VERB_WONDER)
        if self.JOINS:
            assert self.verbs == VERB_JOIN, "Edifice deals a board whose stages offer a second effect"
            self.verbs = 1 + VERB_JOIN_SECOND
        self.slots = HAND_MAX * self.verbs
        for w in wonders:
            assert w["expansion"] or w["power"] == [], "base boards have no powers beyond stages"
            assert len(w["stages"]) <= STAGES_MAX
            if w["second_mask"] == 0:
                assert w["night"] == (w["row"] % 2 == 1), "Day rows are even, Night = Day + 1"
                if w["night"]:
                    assert w["name"] == wonders[w["row"] - 1]["name"]

        masks = sorted(
            {
                a
                for effects in self._all_effects(cards, wonders)
                for kind, a, _, _ in effects
                if kind == "choice"
            }
        )
        for mask in masks:
            raw = mask & 0b1111
            assert raw == mask or raw == 0, f"choice mask {mask} mixes categories"
        self.masks = masks
        k = len(masks)
        self.acc = _Layout(
            {
                "vp": 1,
                "shields": 1,
                "science": 3,
                "wildcards": 1,
                "fixed": 7,
                "choice": k,
                "discounts": 4,
                "flags": 4,
                "colors": COLORS,
                "trade_fixed": 7,
                "trade_choice": k,
                "points_per": 3 * CATEGORIES,
                "vp_if_complete": 1,
            }
        )
        names = sorted({c["name"] for c in cards})
        self.num_names = len(names)
        name_of = np.array([names.index(c["name"]) for c in cards], np.int64)

        nc, nw, a_width = self.num_cards, self.num_wonders, self.acc.width
        card_acc = np.zeros((nc, a_width), np.int64)
        card_gain = np.zeros((nc, 25), np.float32)
        card_coins = np.zeros(nc, np.int64)
        card_coins_per = np.zeros((nc, 3 * CATEGORIES), np.int64)
        card_points_per = np.zeros((nc, 3 * CATEGORIES), np.int64)
        card_vp_if_complete = np.zeros(nc, np.int64)
        card_owe = np.zeros(nc, np.int64)
        for c in cards:
            i = c["id"]
            tradeable = c["color"] in (0, 1)  # Brown and Grey sell to neighbours.
            self._effects_into(
                c["effects"],
                card_acc[i],
                card_gain[i],
                tradeable,
            )
            card_acc[i, self.acc["colors"].start + c["color"]] += 1
            (
                card_coins[i],
                card_coins_per[i],
                card_points_per[i],
                card_vp_if_complete[i],
                card_owe[i],
            ) = self._dynamic(c["effects"])

        stage_count = np.array([len(w["stages"]) for w in wonders], np.int64)
        stage_acc = np.zeros((nw, STAGES_MAX + 1, a_width), np.int64)
        stage_feat = np.zeros((nw, STAGES_MAX + 1, ACTION_FEATURES), np.float32)
        stage_coins = np.zeros((nw, STAGES_MAX + 1), np.int64)
        stage_coins_per = np.zeros((nw, STAGES_MAX + 1, 3 * CATEGORIES), np.int64)
        stage_points_per = np.zeros((nw, STAGES_MAX + 1, 3 * CATEGORIES), np.int64)
        stage_vp_if_complete = np.zeros((nw, STAGES_MAX + 1), np.int64)
        stage_owe = np.zeros((nw, STAGES_MAX + 1), np.int64)
        stage_cost = np.zeros((nw, STAGES_MAX + 1, 8), np.int64)
        for w in wonders:
            base = np.zeros(a_width, np.int64)
            if w["base_resource"] >= 0:
                base[self.acc["fixed"].start + w["base_resource"]] += 1
                base[self.acc["trade_fixed"].start + w["base_resource"]] += 1
            running = base.copy()
            for s in range(STAGES_MAX + 1):
                stage_acc[w["row"], s] = running
                if s >= len(w["stages"]):
                    continue
                cost, effects = w["stages"][s]
                assert cost[0] == 0, "stages cost no coins"
                stage_cost[w["row"], s] = cost
                row = np.zeros(a_width, np.int64)
                gain = np.zeros(25, np.float32)
                self._effects_into(effects, row, gain, tradeable=False)
                running = running + row
                feat = stage_feat[w["row"], s]
                feat[COL_STAGE] = _f32_div(s + 1, 4)
                feat[15:40] = gain
                (
                    stage_coins[w["row"], s],
                    stage_coins_per[w["row"], s],
                    stage_points_per[w["row"], s],
                    stage_vp_if_complete[w["row"], s],
                    owes,
                ) = self._dynamic(effects)
                stage_owe[w["row"], s] = owes * (OWED_CARTHAGE if w["name"] == "Carthage" else OWED_HALIKARNASSOS)
        wildcards = self.acc["wildcards"].start
        most_wildcards = (
            stage_acc[:, STAGES_MAX, wildcards].max() + card_acc[:, wildcards].sum()
        )
        assert most_wildcards <= 2, "science scoring enumerates at most 2 wildcards"
        assert (card_owe == 0).all(), "only stages owe discard builds"
        assert set(stage_owe.flatten()) <= {0, OWED_HALIKARNASSOS, OWED_CARTHAGE}, "only two boards build from the pile"

        act_static = np.zeros((nc, self.verbs, ACTION_FEATURES), np.float32)
        for c in cards:
            i = c["id"]
            for verb, kind in enumerate((2, 0, 1, 1, 1, 1)[: self.verbs]):  # discard, build, then the stages
                row = act_static[i, verb]
                row[kind] = 1.0
                row[4 + c["color"]] = 1.0
                row[12] = (_f32_div(1, 3), _f32_div(2, 3), np.float32(1.0))[c["age"]]
                row[13] = _f32_div(c["chains_to"], 2)
            act_static[i, VERB_BUILD, 15:40] = card_gain[i]

        chain = np.zeros((nc, nc), np.int64)  # [source, target]
        for c in cards:
            for source in c["chain_sources"]:
                if source < nc:  # expansion cards that chain here are never built
                    chain[source, c["id"]] = 1
        name_matrix = np.zeros((nc, self.num_names), np.int64)
        name_matrix[np.arange(nc), name_of] = 1
        card_cost = np.array([c["cost"] for c in cards], np.int64)

        # Pricing: every cost part per category, its sub-costs, and splits.
        parts_raw = {tuple(cost[1:5]) for cost in card_cost} | {
            tuple(stage_cost[w, s, 1:5])
            for w in range(nw)
            for s in range(STAGES_MAX + 1)
        }
        parts_man = {tuple(cost[5:8]) for cost in card_cost} | {
            tuple(stage_cost[w, s, 5:8])
            for w in range(nw)
            for s in range(STAGES_MAX + 1)
        }
        self.raw = _Pricing(self._priced(parts_raw), 0, masks)
        self.man = _Pricing(self._priced(parts_man), 4, masks)

        def t(array, dtype=torch.int64):
            return torch.as_tensor(np.ascontiguousarray(array)).to(self.device, dtype)

        self.card_color = t([c["color"] for c in cards])
        self.card_name = t(name_of)
        self.card_cost_coins = t(card_cost[:, 0])
        self.card_has_cost = t(card_cost.any(1), torch.bool)
        self.card_q_raw = t([self.raw.index[tuple(c[1:5])] for c in card_cost])
        self.card_q_man = t([self.man.index[tuple(c[5:8])] for c in card_cost])
        self.card_coins = t(card_coins)
        self.card_coins_per = t(card_coins_per)
        self.card_points_per = t(card_points_per)
        self.card_vp_if_complete = t(card_vp_if_complete)
        self.card_age = t([c["age"] for c in cards])
        self.act_static = t(act_static, torch.float32)
        # One matmul of the built one-hot gives the accumulated effects, the
        # names built, and which cards a chain makes free.
        self.query = t(np.concatenate([card_acc, name_matrix, chain], 1), torch.float32)
        self.stage_count = t(stage_count)
        # The row a stage's second effect leads to; its own row where the stage has none.
        self.stage_second = t([w["second_rows"] for w in wonders])
        self.board_id = t([w["id"] for w in wonders])
        self.board_second_mask = t([w["second_mask"] for w in wonders])
        row_of = np.full((len(data["wonders"]) + 1, 1 << STAGES_MAX), -1, np.int64)
        for w in wonders:
            row_of[w["id"], w["second_mask"]] = w["row"]
        self.row_of = t(row_of)  # [board id, second effects taken], -1 for a board this content does not deal
        self.stage_acc = t(stage_acc.reshape(nw * (STAGES_MAX + 1), a_width))
        self.stage_feat = t(stage_feat, torch.float32)
        self.stage_coins = t(stage_coins)
        self.stage_coins_per = t(stage_coins_per)
        self.stage_points_per = t(stage_points_per)
        self.stage_vp_if_complete = t(stage_vp_if_complete)
        self.stage_owe = t(stage_owe)
        self.stage_q_raw = t(
            [[self.raw.index[tuple(c[1:5])] for c in row] for row in stage_cost]
        )
        self.stage_q_man = t(
            [[self.man.index[tuple(c[5:8])] for c in row] for row in stage_cost]
        )
        mask_bits = np.array(
            [[(m >> r) & 1 for r in range(7)] for m in masks], np.int64
        )
        self.choice_supply_single = t(mask_bits, torch.float32)  # [K, 7]
        self.raw.to(self.device)
        self.man.to(self.device)

        self._cards = cards
        self._wonders = wonders
        self.day_rows = [w["row"] for w in wonders if not w["night"] and w["second_mask"] == 0]
        self._decks: dict[tuple[int, int], tuple[list[int], list[int]]] = {}
        for age in range(3):
            for players in range(3, 8):
                self._decks[(age, players)] = self._deck(age, players)

    @staticmethod
    def _all_effects(cards, wonders):
        for c in cards:
            yield c["effects"]
        for w in wonders:
            for _, effects in w["stages"]:
                yield effects

    def _priced(self, parts: set[tuple[int, ...]]) -> list[tuple[int, ...]]:
        """The cost parts to price, in index order: those printed."""
        return sorted(parts)

    def _effects_into(self, effects, acc_row, gain, tradeable):
        """Add `effects` to an accumulated row and a static gain row.

        The gain's conditional points and coins (columns 1 and 21 of the 25)
        depend on the table, so `features` fills them in.
        """
        a = self.acc
        for kind, x, y, z in effects:
            if kind == "vp":
                acc_row[a["vp"].start] += x
            elif kind == "military":
                acc_row[a["shields"].start] += x
            elif kind == "science":
                acc_row[a["science"].start + x] += 1
            elif kind == "wildcard":
                acc_row[a["wildcards"].start] += 1
            elif kind == "produce":
                acc_row[a["fixed"].start + x] += 1
                if tradeable:
                    acc_row[a["trade_fixed"].start + x] += 1
            elif kind == "choice":
                slot = self.masks.index(x)
                acc_row[a["choice"].start + slot] += y
                if tradeable:
                    acc_row[a["trade_choice"].start + slot] += y
            elif kind == "discount":
                base = 0 if x == 0 else 2
                if y in (0, 2):
                    acc_row[a["discounts"].start + base] += 1
                if y in (1, 2):
                    acc_row[a["discounts"].start + base + 1] += 1
            elif kind == "points_per":
                acc_row[a["points_per"]] += _seat_weights(x, y, z)
            elif kind == "vp_if_complete":
                acc_row[a["vp_if_complete"].start] += x
            elif kind == "play_last_card":
                acc_row[a["flags"].start + 0] += 1
            elif kind == "free_first_of_color":
                acc_row[a["flags"].start + 1] += 1
            elif kind == "free_first_of_age":
                acc_row[a["flags"].start + 2] += 1
            elif kind == "free_last_of_age":
                acc_row[a["flags"].start + 3] += 1
            elif kind in ("coins", "coins_per", "build_from_discard", *self.STAGE_POWERS):
                pass
            else:
                raise AssertionError(f"effect {kind} is not in the base game")
        _gain_row(effects, gain)

    @staticmethod
    def _dynamic(effects):
        """(coins, coins_per weights, points_per weights, vp_if_complete, discard builds owed)."""
        coins = 0
        coins_per = np.zeros(3 * CATEGORIES, np.int64)
        points_per = np.zeros(3 * CATEGORIES, np.int64)
        vp_if_complete = 0
        owe = 0
        for kind, x, y, z in effects:
            if kind == "coins":
                coins += x
            elif kind == "coins_per":
                coins_per += _seat_weights(x, y, z)
            elif kind == "points_per":
                points_per += _seat_weights(x, y, z)
            elif kind == "vp_if_complete":
                vp_if_complete += x
            elif kind == "build_from_discard":
                owe += 1
        return coins, coins_per, points_per, vp_if_complete, owe

    def _deck(self, age: int, players: int) -> tuple[list[int], list[int]]:
        """Age `age`'s cards at `players` before shuffling: (deck, guilds).

        Mirrors `rules::deal_age`: ids in order, one entry per copy marker at
        most `players`; in Age III the guilds come out to be shuffled and cut
        to players + 2 first.
        """
        deck: list[int] = []
        for c in self._cards:
            if c["age"] != age:
                continue
            deck.extend(c["id"] for marker in c["copies"] if marker <= players)
        guilds: list[int] = []
        if age == 2:
            guilds = [i for i in deck if self._cards[i]["color"] == PURPLE]
            deck = [i for i in deck if self._cards[i]["color"] != PURPLE]
            assert len(deck) + players + 2 == 7 * players, "Age III deals 7 per seat"
        else:
            assert len(deck) == 7 * players, f"Age {age} deals 7 per seat"
        return deck, guilds


def _board_rows(wonders: list[dict]) -> list[dict]:
    """The rows of the static board tables: every board as dealt, in id
    order, then those with some of their stages' second effects taken, whose
    `stages` hold those effects. Each names its `row`, its `second_mask` and
    per stage the row that taking the second effect leads to
    (`second_rows`)."""
    rows = [{**w, "second_mask": 0} for w in wonders]
    for w in wonders:
        choices = sum(1 << s for s, effects in enumerate(w["second_effects"]) if effects)
        for mask in range(1, 1 << len(w["stages"])):
            if mask & ~choices == 0:
                stages = [(cost, w["second_effects"][s] if mask >> s & 1 else effects) for s, (cost, effects) in enumerate(w["stages"])]
                rows.append({**w, "stages": stages, "second_mask": mask})
    at = {(w["id"], w["second_mask"]): row for row, w in enumerate(rows)}
    for row, w in enumerate(rows):
        w["row"] = row
        w["second_rows"] = [at.get((w["id"], w["second_mask"] | 1 << s), row) for s in range(STAGES_MAX + 1)]
    return rows


def _gain_row(effects, gain):
    """The static part of `encode_gain` for `effects` (schema_v3.rs)."""
    vp_flat = shields = wildcard = special = disc_raw = disc_man = 0
    science = [0, 0, 0]
    fixed = [0] * 7
    choice = [0] * 7
    for kind, x, y, _ in effects:
        if kind == "vp":
            vp_flat += x
        elif kind in ("points_per", "vp_if_complete", "coins", "coins_per"):
            pass  # conditional points and coins are filled in per table
        elif kind == "military":
            shields += x
        elif kind == "science":
            science[x] += 1
        elif kind == "wildcard":
            wildcard += 1
        elif kind == "produce":
            fixed[x] += 1
        elif kind == "choice":
            for r in range(7):
                if x & (1 << r):
                    choice[r] += y
        elif kind == "discount":
            disc_raw += y in (0, 2)
            disc_man += y in (1, 2)
        else:
            special += 1
    row = [_f32_div(vp_flat, 5), 0.0, _f32_div(shields, 2)]
    row += [np.float32(s) for s in science] + [np.float32(wildcard)]
    row += [np.float32(r) for r in fixed] + [np.float32(r) for r in choice]
    row += [0.0, _f32_div(disc_raw, 2), _f32_div(disc_man, 2), np.float32(special)]
    assert len(row) == 25
    gain[:] = np.array(row, np.float32)


class _Pricing:
    """One resource category's pricing tables.

    `parts` are the distinct cost parts (counts of this category's
    resources), `closure` every sub-cost of a part. A split of part q is
    (left, right, own) sub-costs summing to q; `best` takes, per seat and
    part, the canonical key over the feasible splits.
    """

    def __init__(self, parts, first, all_masks):
        self.width = len(parts[0])
        self.first = first
        self.parts = parts
        self.index = {p: i for i, p in enumerate(parts)}
        closure = sorted(
            {d for p in parts for d in itertools.product(*(range(n + 1) for n in p))}
        )
        self.closure = closure
        position = {d: i for i, d in enumerate(closure)}
        split_a, split_b, split_o, split_q = [], [], [], []
        for qi, q in enumerate(parts):
            for a in itertools.product(*(range(n + 1) for n in q)):
                rest = tuple(n - x for n, x in zip(q, a))
                for b in itertools.product(*(range(n + 1) for n in rest)):
                    o = tuple(n - x for n, x in zip(rest, b))
                    split_a.append(position[a])
                    split_b.append(position[b])
                    split_o.append(position[o])
                    split_q.append(qi)
        self.split_a = np.array(split_a)
        self.split_b = np.array(split_b)
        self.split_o = np.array(split_o)
        self.split_q = np.array(split_q)
        self.split_count_a = np.array([sum(closure[i]) for i in split_a])
        self.split_count_b = np.array([sum(closure[i]) for i in split_b])
        subsets = list(range(1 << self.width))
        # need(d, S) = sum over r in S of the deficit of r; supply(S) sums the
        # slots whose mask meets S.
        self.subset_matrix = np.array(
            [[(s >> r) & 1 for s in subsets] for r in range(self.width)], np.float32
        )
        hit = np.zeros((len(all_masks), len(subsets)), np.float32)
        for slot, mask in enumerate(all_masks):
            local = (mask >> first) & ((1 << self.width) - 1)
            for s in subsets:
                hit[slot, s] = 1.0 if local & s else 0.0
        self.hit = hit
        self.closure_array = np.array(closure, np.float32)

    def to(self, device):
        def t(x, dtype=torch.int64):
            return torch.as_tensor(x).to(device, dtype)

        self.t_closure = t(self.closure_array, torch.float32)
        self.t_subsets = t(self.subset_matrix, torch.float32)
        self.t_hit = t(self.hit, torch.float32)
        self.t_a = t(self.split_a)
        self.t_b = t(self.split_b)
        self.t_o = t(self.split_o)
        self.t_q = t(self.split_q)
        # The canonical key of every split for each pricing case: bit 2 the
        # left sells at 1, bit 1 the right sells at 1, bit 0 the left leads.
        keys = np.zeros((8, len(self.split_a)), np.int64)
        for case in range(8):
            coins_left = (1 if case & 4 else 2) * self.split_count_a
            coins_right = (1 if case & 2 else 2) * self.split_count_b
            lead = coins_left if case & 1 else coins_right
            keys[case] = (coins_left + coins_right) * KEY_SCALE + (KEY_SCALE - 1 - lead)
        assert keys.max() < KEY_NONE
        self.t_key = t(keys, torch.int32)

    def producible(self, fixed, choice):
        """[..., |closure|] bool: which sub-costs `fixed` + `choice` can make."""
        deficit = (self.t_closure - fixed.unsqueeze(-2)).clamp(min=0)
        need = deficit @ self.t_subsets
        supply = choice @ self.t_hit
        return (need <= supply.unsqueeze(-2)).all(-1)

    def best(self, own_ok, left_ok, right_ok, price_left, price_right, left_ahead):
        """[..., parts] int32 canonical key per part, KEY_NONE if no split works."""
        feasible = (
            left_ok.index_select(-1, self.t_a)
            & right_ok.index_select(-1, self.t_b)
            & own_ok.index_select(-1, self.t_o)
        )
        case = (price_left == 1) * 4 + (price_right == 1) * 2 + left_ahead
        key = self.t_key[case].masked_fill_(~feasible, KEY_NONE)
        out = torch.full(
            (*key.shape[:-1], len(self.parts)),
            KEY_NONE,
            dtype=key.dtype,
            device=key.device,
        )
        return out.scatter_reduce_(-1, self.t_q.expand_as(key), key, "amin")


@dataclass
class State:
    """Primitive state of T tables with N seats; everything else is derived.

    Integers are int64. `hand` holds card ids in Rust's hand order, -1 past
    `hand_len`; `pile` the discard pile in order, -1 past `pile_len`.
    `built` is the city as a one-hot over card ids.
    """

    phase: torch.Tensor  # [T] PHASE_*
    age: torch.Tensor  # [T] 0-2
    turn: torch.Tensor  # [T] 1-7
    retired: torch.Tensor  # [T] bool, a branch copy that stopped
    rng: torch.Tensor  # [T, 4] xoshiro words as int64 bits
    wonder: torch.Tensor  # [T, N] row of `Content`'s board tables
    stages: torch.Tensor  # [T, N]
    coins: torch.Tensor  # [T, N]
    tokens: torch.Tensor  # [T, N, 3] victory tokens per Age
    defeats: torch.Tensor  # [T, N]
    built_this_age: torch.Tensor  # [T, N] bool
    owed: torch.Tensor  # [T, N] discard-build bits
    hand: torch.Tensor  # [T, N, 7]
    hand_len: torch.Tensor  # [T, N]
    built: torch.Tensor  # [T, N, cards] float32 one-hot
    pile: torch.Tensor  # [T, PILE_MAX]
    pile_len: torch.Tensor  # [T]

    @property
    def tables(self) -> int:
        return self.phase.shape[0]

    @property
    def players(self) -> int:
        return self.wonder.shape[1]

    def select(self, index: torch.Tensor) -> State:
        return type(self)(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def assign(self, index: torch.Tensor, other: State) -> None:
        for f in fields(self):
            getattr(self, f.name)[index] = getattr(other, f.name)

    def clone(self) -> State:
        return type(self)(**{f.name: getattr(self, f.name).clone() for f in fields(self)})


# ---------------------------------------------------------------------------
# RNG: `engine::rng::RngState` on int64 bits.

_MASK32 = 0xFFFFFFFF


def _signed(value: int) -> int:
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= 1 << 63 else value


def _lsr(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift of int64 bits."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def _rotl(x: torch.Tensor, k: int) -> torch.Tensor:
    return (x << k) | _lsr(x, 64 - k)


_GOLDEN = _signed(0x9E3779B97F4A7C15)


def rng_from_seeds(seeds: list[int], device) -> torch.Tensor:
    """`RngState::from_seed` for each seed: [len, 4] int64 (computed on the host)."""
    out = []
    mask = (1 << 64) - 1
    for seed in seeds:
        z = seed & mask
        words = []
        for _ in range(4):
            z = (z + 0x9E3779B97F4A7C15) & mask
            t = z
            t = ((t ^ (t >> 30)) * 0xBF58476D1CE4E5B9) & mask
            t = ((t ^ (t >> 27)) * 0x94D049BB133111EB) & mask
            t = t ^ (t >> 31)
            words.append(_signed(t))
        out.append(words)
    return torch.tensor(out, dtype=torch.int64, device=device).reshape(len(seeds), 4)


def _next_u64(rng: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s0, s1, s2, s3 = rng.unbind(1)
    result = _rotl(s1 * 5, 7) * _GOLDEN
    t = s1 << 17
    s2 = s2 ^ s0
    s3 = s3 ^ s1
    s1 = s1 ^ s2
    s0 = s0 ^ s3
    s2 = s2 ^ t
    s3 = _rotl(s3, 45)
    return result, torch.stack([s0, s1, s2, s3], 1)


def _range(
    rng: torch.Tensor, n: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`RngState::range(n)` for n >= 2: (value, rng, retry needed).

    Lemire's method retries when the low word falls under (2^64 - n) % n,
    which has probability below n / 2^64; the caller asserts it never did.
    """
    assert 2 <= n < 1 << 16
    x, rng = _next_u64(rng)
    hi = _lsr(x, 32)
    lo = x & _MASK32
    low_product = lo * n
    high_product = hi * n
    value = _lsr(high_product + _lsr(low_product, 32), 32)
    low = (high_product << 32) + low_product
    threshold = ((1 << 64) - n) % n
    retry = (low >= 0) & (low < threshold)
    return value, rng, retry


def _shuffle(
    rng: torch.Tensor, deck: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fisher-Yates per row, as `RngState::shuffle`: (deck, rng, retry)."""
    deck = deck.clone()
    retry = torch.zeros(deck.shape[0], dtype=torch.bool, device=deck.device)
    rows = torch.arange(deck.shape[0], device=deck.device)
    for i in range(deck.shape[1] - 1, 0, -1):
        j, rng, r = _range(rng, i + 1)
        retry |= r
        at_i = deck[:, i].clone()
        deck[:, i] = deck[rows, j]
        deck[rows, j] = at_i
    return deck, rng, retry


# ---------------------------------------------------------------------------
# Setup and deals.


class Engine:
    """Batched base-game tables on one device; see the module docstring."""

    WILDCARDS_MAX = 2  # science wildcards one seat can score

    def __init__(self, content: Content, players: int, sides: str = "day", mode: str = "eager"):
        assert 3 <= players <= 7
        assert sides in SIDES
        assert mode in ENGINE_MODES
        self.c = content
        self.players = players
        self.sides = sides
        self.mode = mode
        self.device = content.device
        n = players
        offsets = [0]
        for k in range(1, n):
            for off in (k, -k):
                if (off % n) not in [o % n for o in offsets]:
                    offsets.append(off)
        assert len(offsets) == n
        # seat_order[p, slot] = the seat shown in observation slot `slot` to p.
        self.seat_order = torch.tensor(
            [[(p + off) % n for off in offsets] for p in range(n)], device=self.device
        )
        self.seat_ids = torch.arange(n, device=self.device)
        self.token_values = torch.tensor([1, 3, 5], device=self.device)
        options = [(0, 0, 0)]
        for w in range(1, self.WILDCARDS_MAX + 1):
            options += [
                o for o in itertools.product(range(w + 1), repeat=3) if sum(o) == w
            ]
        self.wild_options = torch.tensor(options, device=self.device)  # [10, 3] with two wildcards
        self.wild_count = self.wild_options.sum(1)
        self.decks = {}
        for age in range(3):
            deck, guilds = content._decks[(age, players)]
            self.decks[age] = (
                torch.tensor(deck, device=self.device),
                torch.tensor(guilds, device=self.device),
            )
        if ENGINE_MODES[mode] is not None:
            # Fusing the many small elementwise ops is what a GPU step needs.
            # `step` stays eager: it re-deals with host-side branches. A size
            # that changes (tables, players) turns dynamic on the second
            # compile, so a process compiles each function a few times, not
            # per batch size. Past dynamo's recompile limit (8) a function
            # silently runs eager, so the limit is raised.
            limit = torch._dynamo.config.recompile_limit
            torch._dynamo.config.recompile_limit = max(limit, COMPILED_SHAPES_MAX)
            for name in COMPILED:
                setattr(self, name, torch.compile(getattr(self, name), mode=ENGINE_MODES[mode], dynamic=None))

    # -- setup ---------------------------------------------------------------

    def setup(self, seeds: list[int]) -> State:
        """`rules::setup` for each seed, exactly as `VecEnv` deals it."""
        n = self.players
        t = len(seeds)
        dev = self.device
        rng = rng_from_seeds(seeds, dev)
        boards = torch.tensor(self.c.day_rows, device=dev).expand(t, -1)
        boards, rng, retry = _shuffle(rng, boards)
        boards = boards[:, :n].clone()
        if self.sides == "night":
            boards += 1
        elif self.sides == "random":
            for i in range(n):
                coin, rng, r = _range(rng, 2)
                retry |= r
                boards[:, i] += coin
        zeros = torch.zeros((t, n), dtype=torch.int64, device=dev)
        state = State(
            phase=torch.zeros(t, dtype=torch.int64, device=dev),
            age=torch.zeros(t, dtype=torch.int64, device=dev),
            turn=torch.ones(t, dtype=torch.int64, device=dev),
            retired=torch.zeros(t, dtype=torch.bool, device=dev),
            rng=rng,
            wonder=boards,
            stages=zeros.clone(),
            coins=zeros + STARTING_COINS,
            tokens=torch.zeros((t, n, 3), dtype=torch.int64, device=dev),
            defeats=zeros.clone(),
            built_this_age=torch.zeros((t, n), dtype=torch.bool, device=dev),
            owed=zeros.clone(),
            hand=torch.full((t, n, HAND_MAX), -1, dtype=torch.int64, device=dev),
            hand_len=zeros.clone(),
            built=torch.zeros(
                (t, n, self.c.num_cards), dtype=torch.float32, device=dev
            ),
            pile=torch.full((t, PILE_MAX), -1, dtype=torch.int64, device=dev),
            pile_len=torch.zeros(t, dtype=torch.int64, device=dev),
        )
        retry |= self._deal_age(state, torch.arange(t, device=dev), 0)
        assert not bool(retry.any()), "an RNG range retried (probability < 2^-56)"
        return state

    def _deal_age(self, state: State, tables: torch.Tensor, age: int) -> torch.Tensor:
        """`rules::deal_age` for `tables` (all entering `age`); returns retry flags."""
        n = self.players
        deck, guilds = self.decks[age]
        rng = state.rng[tables]
        m = tables.shape[0]
        retry = torch.zeros(m, dtype=torch.bool, device=self.device)
        full = deck.expand(m, -1)
        if age == 2:
            shuffled, rng, r = _shuffle(rng, guilds.expand(m, -1))
            retry |= r
            full = torch.cat([full, shuffled[:, : n + 2]], 1)
        full, rng, r = _shuffle(rng, full)
        retry |= r
        assert full.shape[1] == 7 * n
        # hand p = deck[p], deck[p + n], ... (seven cards).
        hands = full.reshape(m, HAND_MAX, n).transpose(1, 2)
        state.rng[tables] = rng
        state.hand[tables] = hands
        state.hand_len[tables] = HAND_MAX
        state.age[tables] = age
        state.turn[tables] = 1
        state.phase[tables] = PHASE_DRAFT
        state.built_this_age[tables] = False
        return retry

    def _deal_ages(self, state: State, age_end: torch.Tensor) -> None:
        """Deal the next age to the tables in `age_end` [T] that have one."""
        # Pick both sets before dealing: a table dealt Age II must not deal Age III too.
        entering = [(age, (age_end & (state.age == age - 1)).nonzero().squeeze(1)) for age in (1, 2)]
        retry = torch.cat([self._deal_age(state, tables, age) for age, tables in entering])
        assert not bool(retry.any()), "an RNG range retried (probability < 2^-56)"

    # -- Rust state words ------------------------------------------------------

    def from_words(self, words: torch.Tensor) -> State:
        """Import `VecEnv.export_states()` words ([T, state_words] int32)."""
        n = self.players
        dev = self.device
        w = words.to(dev, torch.int64)
        assert w.shape[1] == state_words(n)
        t = w.shape[0]
        lo = w[:, 5:13:2] & _MASK32
        hi = w[:, 6:13:2] & _MASK32
        rng = (hi << 32) | lo
        seats = w[:, HEADER_WORDS : HEADER_WORDS + n * SEAT_WORDS].reshape(
            t, n, SEAT_WORDS
        )
        built_ids = seats[:, :, 18:46]
        built = torch.zeros(
            (t, n, self.c.num_cards + 1), dtype=torch.float32, device=dev
        )
        built.scatter_(2, torch.where(built_ids >= 0, built_ids, self.c.num_cards), 1.0)
        built = built[:, :, : self.c.num_cards].contiguous()
        assert (built.sum(2).long() == seats[:, :, 17]).all(), "built ids are distinct"
        wonder = self.c.row_of[seats[:, :, 0], seats[:, :, 46]]
        assert (wonder >= 0).all(), "a board this content does not deal"
        state = State(
            phase=w[:, 0].clone(),
            age=w[:, 1].clone(),
            turn=w[:, 2].clone(),
            retired=w[:, 4] != 0,
            rng=rng,
            wonder=wonder,
            stages=seats[:, :, 1].clone(),
            coins=seats[:, :, 2].clone(),
            tokens=seats[:, :, 3:6].clone(),
            defeats=seats[:, :, 6].clone(),
            built_this_age=seats[:, :, 7] != 0,
            owed=seats[:, :, 8].clone(),
            hand=seats[:, :, 10:17].clone(),
            hand_len=seats[:, :, 9].clone(),
            built=built,
            pile=w[:, HEADER_WORDS + n * SEAT_WORDS :].clone(),
            pile_len=w[:, 3].clone(),
        )
        return state

    def to_words(self, state: State) -> torch.Tensor:
        """The same layout as `VecEnv.export_states()`, built ids ascending."""
        n = self.players
        t = state.tables
        dev = self.device
        out = torch.full((t, state_words(n)), -1, dtype=torch.int64, device=dev)
        out[:, 0] = state.phase
        out[:, 1] = state.age
        out[:, 2] = state.turn
        out[:, 3] = state.pile_len
        out[:, 4] = state.retired.long()
        out[:, 5:13:2] = _as_i32(state.rng & _MASK32)
        out[:, 6:13:2] = _as_i32(_lsr(state.rng, 32))
        seats = torch.full((t, n, SEAT_WORDS), -1, dtype=torch.int64, device=dev)
        seats[:, :, 0] = self.c.board_id[state.wonder]
        seats[:, :, 46] = self.c.board_second_mask[state.wonder]
        seats[:, :, 1] = state.stages
        seats[:, :, 2] = state.coins
        seats[:, :, 3:6] = state.tokens
        seats[:, :, 6] = state.defeats
        seats[:, :, 7] = state.built_this_age.long()
        seats[:, :, 8] = state.owed
        seats[:, :, 9] = state.hand_len
        seats[:, :, 10:17] = state.hand
        count = state.built.sum(2).long()
        seats[:, :, 17] = count
        ids = torch.arange(self.c.num_cards, device=dev).expand(t, n, -1)
        # Built ids first in ascending order, then -1.
        keyed = torch.where(state.built > 0, ids, self.c.num_cards + ids)
        ordered = keyed.sort(2).values[:, :, :28]
        seats[:, :, 18:46] = torch.where(ordered < self.c.num_cards, ordered, -1)
        out[:, HEADER_WORDS : HEADER_WORDS + n * SEAT_WORDS] = seats.reshape(t, -1)
        out[:, HEADER_WORDS + n * SEAT_WORDS :] = state.pile
        return out.to(torch.int32)

    # -- derived state ---------------------------------------------------------

    def derive(self, state: State) -> Derived:
        c = self.c
        t, n = state.tables, state.players
        a = c.acc
        queried = (state.built.reshape(t * n, -1) @ c.query).reshape(t, n, -1)
        queried = queried.round().long()
        acc = (
            queried[:, :, : a.width]
            + c.stage_acc[state.wonder * (STAGES_MAX + 1) + state.stages]
        )
        name_built = queried[:, :, a.width : a.width + c.num_names] > 0
        chain_free = queried[:, :, a.width + c.num_names :] > 0
        colors = acc[:, :, a["colors"]]
        counts = torch.cat(
            [colors, state.stages.unsqueeze(2), colors.sum(2, keepdim=True)], 2
        )
        around = torch.cat([counts, counts.roll(-1, 1), counts.roll(1, 1)], 2)
        complete = state.stages == c.stage_count[state.wonder]
        score = self._score(state, acc, around, complete)
        return Derived(acc, name_built, chain_free, counts, around, complete, score)

    def _score(self, state, acc, around, complete):
        a = self.c.acc
        military = (state.tokens * self.token_values).sum(2) - state.defeats
        science = self._science(
            acc[:, :, a["science"]], acc[:, :, a["wildcards"].start]
        )
        pending = (acc[:, :, a["points_per"]] * around).sum(2)
        pending = pending + acc[:, :, a["vp_if_complete"].start] * complete
        return (
            acc[:, :, a["vp"].start] + military + state.coins // 3 + science + pending
        )

    def _science(self, symbols, wildcards):
        counts = symbols.unsqueeze(2) + self.wild_options  # [T, N, options, 3]
        score = (counts * counts).sum(3) + 7 * counts.min(3).values
        allowed = self.wild_count == wildcards.unsqueeze(2)
        return torch.where(allowed, score, -1).max(2).values

    # -- legal actions ---------------------------------------------------------

    def legal(self, state: State, d: Derived) -> Legal:
        """Canonical legal drafting actions in `Content.slots` slots, and discard builds."""
        c = self.c
        a = c.acc
        t, n = state.tables, state.players
        drafting = (state.phase == PHASE_DRAFT) & ~state.retired
        hand = state.hand
        held = hand >= 0
        card = hand.clamp(min=0)
        # A later copy of a card already in the hand collapses onto the first.
        same = hand.unsqueeze(3) == hand.unsqueeze(2)  # [T, N, 7, 7]
        earlier = torch.ones(
            HAND_MAX, HAND_MAX, dtype=torch.bool, device=self.device
        ).tril(-1)
        duplicate = (same & earlier).any(3)
        position_ok = held & ~duplicate & drafting[:, None, None]

        left_ahead = d.score.roll(-1, 1) > d.score.roll(1, 1)
        discounts = d.acc[:, :, a["discounts"]] > 0
        price = torch.where(
            discounts, 1, 2
        )  # [left raw, left man, right raw, right man]
        fixed = d.acc[:, :, a["fixed"]].float()
        choice = d.acc[:, :, a["choice"]].float()
        trade_fixed = d.acc[:, :, a["trade_fixed"]].float()
        trade_choice = d.acc[:, :, a["trade_choice"]].float()
        best = []
        for pricing, columns, (pl, pr) in (
            (c.raw, slice(0, 4), (0, 2)),
            (c.man, slice(4, 7), (1, 3)),
        ):
            own = pricing.producible(fixed[:, :, columns], choice)
            trade = pricing.producible(trade_fixed[:, :, columns], trade_choice)
            best.append(
                pricing.best(
                    own,
                    trade.roll(-1, 1),
                    trade.roll(1, 1),
                    price[:, :, pl],
                    price[:, :, pr],
                    left_ahead,
                )
            )

        def pay(q_raw, q_man, cost_coins, category):
            return self._pay(state, d, best, left_ahead, q_raw, q_man, cost_coins, category)

        # Builds.
        build_ok, build_paid = pay(
            c.card_q_raw[card], c.card_q_man[card], c.card_cost_coins[card], c.card_color[card]
        )
        chain = d.chain_free.gather(2, card)
        flags = d.acc[:, :, a["flags"]] > 0
        color_count = d.counts[:, :, :COLORS].gather(2, c.card_color[card])
        power_free = (
            (flags[:, :, 2] & ~state.built_this_age).unsqueeze(2)
            | (flags[:, :, 3] & (state.turn == TURNS).unsqueeze(1)).unsqueeze(2)
            | (flags[:, :, 1].unsqueeze(2) & (color_count == 0))
            | self._leader_free(d, card)
        )
        wonder_free = ~chain & c.card_has_cost[card] & power_free
        free = chain | wonder_free
        named = d.name_built.gather(2, c.card_name[card])
        build_legal = position_ok & ~named & (free | build_ok)
        build_kind = torch.where(chain, 1, torch.where(wonder_free, 2, 0))
        # Coins, to the left, to the right, free kind, then what a subclass pays besides.
        build_paid = [torch.where(free, 0, paid) for paid in build_paid]
        build_pay = torch.stack([*build_paid[:3], build_kind, *build_paid[3:]], 3)

        # The next Wonder stage, the same for every card.
        stage = state.stages.clamp(max=STAGES_MAX)
        flat = state.wonder * (STAGES_MAX + 1) + stage
        stage_ok, stage_paid = pay(
            c.stage_q_raw.flatten()[flat],
            c.stage_q_man.flatten()[flat],
            torch.zeros_like(flat),
            None,
        )
        can_stage = (state.stages < c.stage_count[state.wonder]) & stage_ok
        wonder_legal = position_ok & can_stage.unsqueeze(2)
        stage_pay = torch.stack(
            [*stage_paid[:3], torch.zeros_like(flat), *stage_paid[3:]], 2
        )

        stages, stages_pay = self._stage_verbs(state, wonder_legal, stage_pay)
        mask = torch.stack([position_ok, build_legal, *stages], 3).reshape(t, n, c.slots)
        columns = stage_pay.shape[2]
        payment = torch.zeros(
            (t, n, HAND_MAX, c.verbs, columns), dtype=torch.int64, device=self.device
        )
        payment[:, :, :, VERB_BUILD] = build_pay
        payment[:, :, :, VERB_WONDER:] = stages_pay.unsqueeze(2)
        return Legal(mask, payment.reshape(t, n, c.slots, columns), left_ahead, can_stage, stage_pay)

    def _stage_verbs(self, state: State, wonder_legal: torch.Tensor, stage_pay: torch.Tensor):
        """Which hand cards each verb that builds a stage may bury (masks
        [T, N, 7]) and what it pays [T, N, verbs, columns], given both for
        the plain stage."""
        masks = [wonder_legal]
        if self.c.verbs > VERB_WONDER_SECOND:
            masks.append(wonder_legal & self._has_second(state).unsqueeze(2))
        return masks, stage_pay.unsqueeze(2).expand(-1, -1, len(masks), -1)

    def _second_row(self, state: State) -> torch.Tensor:
        """The board row [T, N] the next stage's second effect leads to; the
        seat's own row where that stage has none."""
        return self.c.stage_second[state.wonder, state.stages.clamp(max=STAGES_MAX)]

    def _has_second(self, state: State) -> torch.Tensor:
        """[T, N] bool: the next stage offers a second effect."""
        return self._second_row(state) != state.wonder

    def _stage_rows(self, state: State) -> list[tuple[int, torch.Tensor]]:
        """Each verb that builds a stage, with the board row [T, N] whose
        tables say what it gives."""
        rows = [(VERB_WONDER, state.wonder)]
        if self.c.verbs > VERB_WONDER_SECOND:
            rows.append((VERB_WONDER_SECOND, self._second_row(state)))
        return rows

    def _pay(self, state: State, d: Derived, best, left_ahead, q_raw, q_man, cost_coins, category):
        """The canonical payment of costs [T, N, ...] given as part indices
        `q_raw` and `q_man` and coins: (affordable, [total coins, to the
        left, to the right]). `category` is each card's colour, None for a
        Wonder stage; the base game charges all alike."""
        t, n = state.tables, state.players
        best_raw, best_man = best
        key_raw = best_raw.gather(2, q_raw.reshape(t, n, -1)).reshape(q_raw.shape)
        key_man = best_man.gather(2, q_man.reshape(t, n, -1)).reshape(q_man.shape)
        ok = (key_raw < KEY_NONE) & (key_man < KEY_NONE)
        key_raw = torch.where(ok, key_raw, 0)
        key_man = torch.where(ok, key_man, 0)
        trade = key_raw // KEY_SCALE + key_man // KEY_SCALE
        lead = (KEY_SCALE - 1 - key_raw % KEY_SCALE) + (KEY_SCALE - 1 - key_man % KEY_SCALE)
        other = trade - lead
        ahead = left_ahead.reshape(*left_ahead.shape, *([1] * (q_raw.dim() - 2)))
        total = cost_coins + trade
        budget = state.coins.reshape(*state.coins.shape, *([1] * (q_raw.dim() - 2)))
        return ok & (total <= budget), [total, torch.where(ahead, lead, other), torch.where(ahead, other, lead)]

    def _leader_free(self, d: Derived, card: torch.Tensor):
        """Which hand cards [T, N, 7] a leader makes free: none in the base game."""
        return False

    def special_rows(self, state: State, d: Derived, legal: Legal) -> list[tuple[torch.Tensor, ...]]:
        """The seats that act outside the drafting slots, in blocks
        `(rows [M] = table * N + seat, features [M, W, F], ids [M, W], mask
        [M, W])`: a choice there is a column of the block. In the base game,
        discard builds, whose columns are pile positions."""
        building = (state.phase == PHASE_DISCARD_BUILD) & ~state.retired
        if not bool(building.any()):
            return []
        tables = building.nonzero().squeeze(1)
        builder, mask = self.discard_builds(state, d, tables)
        features, ids = self.discard_build_features(state, d, tables, builder)
        return [(tables * state.players + builder, features, ids * mask, mask)]

    def discard_builds(self, state: State, d: Derived, tables: torch.Tensor):
        """(builder [M], pile mask [M, PILE_MAX]) for tables in the discard-build phase.

        One build per distinct card name in pile order, at its first copy,
        skipping names the builder has built (`discard_build_actions`).
        """
        owed = state.owed[tables]
        n = state.players
        # The power with the lowest bit resolves first (Solomon, Halikarnassos,
        # then Carthage), then the lowest seat.
        lowest = owed & -owed
        assert bool((owed < 2 * OWED_CARTHAGE).all()), "only Solomon and two boards build from the pile"
        assert bool((owed != 0).any(1).all()), "a discard-build table has a builder"
        builder = torch.where(owed != 0, lowest * n + self.seat_ids, 2 * OWED_CARTHAGE * n).min(1).values % n
        pile = state.pile[tables]
        in_pile = torch.arange(PILE_MAX, device=self.device) < state.pile_len[
            tables
        ].unsqueeze(1)
        names = torch.where(in_pile, self.c.card_name[pile.clamp(min=0)], -1)
        same = names.unsqueeze(2) == names.unsqueeze(1)
        earlier = torch.ones(
            PILE_MAX, PILE_MAX, dtype=torch.bool, device=self.device
        ).tril(-1)
        first = ~(same & earlier).any(2)
        built_names = d.name_built[tables, builder]  # [M, names]
        named = built_names.gather(1, names.clamp(min=0))
        return builder, in_pile & first & ~named

    # -- features ------------------------------------------------------------

    def observe(self, state: State, d: Derived) -> torch.Tensor:
        """Schema-v3 observation of every seat: [T, N, 309]."""
        c = self.c
        a = c.acc
        t, n = state.tables, state.players
        acc = d.acc
        flags = acc[:, :, a["flags"]] > 0
        supply = acc[:, :, a["choice"]].float() @ c.choice_supply_single
        military = (state.tokens * self.token_values).sum(2) - state.defeats
        remaining = c.stage_count[state.wonder] - state.stages
        f = torch.float32
        seat = torch.cat(
            [
                torch.ones((t, n, 1), dtype=f, device=self.device),
                _ratio(state.coins, 10).unsqueeze(2),
                _ratio(acc[:, :, a["shields"]], 5),
                _ratio(military, 10).unsqueeze(2),
                _ratio(acc[:, :, a["science"]], 4),
                _ratio(acc[:, :, a["wildcards"]], 2),
                _ratio(acc[:, :, a["colors"]], 5),
                _ratio(acc[:, :, a["fixed"]], 3),
                _ratio(supply, 3),
                (acc[:, :, a["discounts"]] > 0).to(f),
                _ratio(state.stages, 4).unsqueeze(2),
                _ratio(remaining, 4).unsqueeze(2),
                flags.to(f),
                state.built_this_age.to(f).unsqueeze(2),
                _ratio(d.score, 50).unsqueeze(2),
            ],
            2,
        )
        assert seat.shape[2] == SEAT_FEATURES
        seats = seat[:, self.seat_order]  # [T, N(viewer), N(slot), 42]
        seats = seats.reshape(t, n, n * SEAT_FEATURES)
        pad = torch.zeros((t, n, (7 - n) * SEAT_FEATURES), dtype=f, device=self.device)
        age = (
            torch.nn.functional.one_hot(state.age, 3).to(f).unsqueeze(1).expand(t, n, 3)
        )
        glob = torch.cat(
            [
                age,
                _ratio(state.turn, 6).view(t, 1, 1).expand(t, n, 1),
                torch.full((t, n, 1), float(_f32_div(n, 7)), dtype=f, device=self.device),
                _ratio(state.hand_len, 7).unsqueeze(2),
                _ratio(state.pile_len, 20).view(t, 1, 1).expand(t, n, 1),
            ],
            2,
        )
        held = state.hand >= 0
        colors = torch.nn.functional.one_hot(
            c.card_color[state.hand.clamp(min=0)], COLORS
        )
        colors = (colors * held.unsqueeze(3)).sum(2)
        out = torch.cat([glob, seats, pad, _ratio(colors, 3)], 2)
        assert out.shape[2] == OBSERVATION_SIZE
        return out

    def features(self, state: State, d: Derived, legal: Legal):
        """Action features [T, N, slots, 46 + ACTION_EXTRA] and card ids + 1 [T, N, slots] (0 = empty)."""
        c = self.c
        t, n = state.tables, state.players
        card = state.hand.clamp(min=0)  # [T, N, 7]
        feat = c.act_static[card].clone()  # [T, N, 7, verbs, 46]
        stage = state.stages.clamp(max=STAGES_MAX)
        for verb, wonder in self._stage_rows(state):
            feat[:, :, :, verb] += c.stage_feat[wonder, stage].unsqueeze(2)
        feat = feat.reshape(t, n, c.slots, ACTION_FEATURES)
        dynamic = self.action_dynamic(state, d, legal)
        # Building and staging overwrite their static value and coin columns;
        # a discard's dynamic columns are zero, as its static ones are.
        feat[:, :, :, COL_VP_CONDITIONAL] = dynamic[..., 0]
        feat[:, :, :, COL_COINS] = dynamic[..., 1]
        feat[:, :, :, COL_PAYMENT:] = dynamic[..., 2:DYNAMIC]
        if c.ACTION_EXTRA:
            feat = torch.cat([feat, dynamic[..., DYNAMIC:]], 3)
        feat = feat * legal.mask.unsqueeze(3)
        ids = (state.hand + 1).repeat_interleave(c.verbs, dim=2) * legal.mask
        return feat, ids

    def action_dynamic(self, state: State, d: Derived, legal: Legal) -> torch.Tensor:
        """The action features that depend on the table, [T, N, slots, 8]: value
        (column 16), coins (36) and payment (40-45), zero for discards. A
        subclass's own columns (`Content.ACTION_EXTRA`) follow."""
        c = self.c
        t, n = state.tables, state.players
        card = state.hand.clamp(min=0)  # [T, N, 7]
        stage = state.stages.clamp(max=STAGES_MAX)
        around = d.around.unsqueeze(2)  # [T, N, 1, 30]
        complete = d.complete.unsqueeze(2)
        build_points = (c.card_points_per[card] * around).sum(
            3
        ) + c.card_vp_if_complete[card] * complete
        build_coins = c.card_coins[card] + (c.card_coins_per[card] * around).sum(3)
        f = torch.float32
        out = torch.zeros((t, n, HAND_MAX, c.verbs, DYNAMIC), dtype=f, device=self.device)
        out[:, :, :, VERB_BUILD, 0] = _ratio(build_points, 5)
        out[:, :, :, VERB_BUILD, 1] = _ratio(build_coins, 5)
        for verb, wonder in self._stage_rows(state):
            stage_points = (c.stage_points_per[wonder, stage] * d.around).sum(2) + (
                c.stage_vp_if_complete[wonder, stage] * d.complete
            )
            stage_coins = c.stage_coins[wonder, stage] + (
                c.stage_coins_per[wonder, stage] * d.around
            ).sum(2)
            out[:, :, :, verb, 0] = _ratio(stage_points, 5).unsqueeze(2)
            out[:, :, :, verb, 1] = _ratio(stage_coins, 5).unsqueeze(2)
        pay = legal.payment.reshape(t, n, HAND_MAX, c.verbs, -1)[:, :, :, 1:]
        # Payment columns: to the left, to the right, total coins, then the kind.
        out[:, :, :, 1:, 2:5] = _ratio(pay[..., [1, 2, 0]], 5)
        out[:, :, :, 1:, 5:] = torch.nn.functional.one_hot(pay[..., 3], 3).to(f)
        return out.reshape(t, n, c.slots, DYNAMIC)

    def discard_build_features(self, state, d, tables, builder):
        """Features [M, PILE_MAX, 46] and ids for each pile card built by `builder`."""
        pile = state.pile[tables].clamp(min=0)
        feat = self.card_features(d, tables, builder, pile)
        feat[:, :, COL_PAYMENT + 5] = 1.0  # FreeReason::Discard
        return feat, pile + 1

    def card_features(self, d: Derived, tables, seats, card) -> torch.Tensor:
        """Features [M, P, 46] of building each of the cards `card` [M, P] at
        seat (`tables`, `seats`) [M], its payment left at zero."""
        c = self.c
        feat = c.act_static[card, VERB_BUILD].clone()
        around = d.around[tables, seats].unsqueeze(1)
        complete = d.complete[tables, seats].unsqueeze(1)
        points = (c.card_points_per[card] * around).sum(2) + c.card_vp_if_complete[card] * complete
        coins = c.card_coins[card] + (c.card_coins_per[card] * around).sum(2)
        feat[:, :, COL_VP_CONDITIONAL] = _ratio(points, 5)
        feat[:, :, COL_COINS] = _ratio(coins, 5)
        return feat

    # -- step ----------------------------------------------------------------

    def step(self, state: State, d: Derived, legal: Legal, choice: torch.Tensor):
        """Apply one choice per seat ([T, N]; -1 sits out) and advance.

        Drafting tables read a slot; discard-build tables read the
        builder's pile position. Returns (done [T] bool, rank_score [T, N],
        scores [T, N]), zero for tables still playing.
        """
        c = self.c
        a = c.acc
        t, n = state.tables, state.players
        live = ~state.retired
        drafting = (state.phase == PHASE_DRAFT) & live
        building = (state.phase == PHASE_DISCARD_BUILD) & live
        acting = (choice >= 0) & drafting.unsqueeze(1)
        # A discard-build choice is a pile position, not a slot.
        slot = torch.where(acting, choice, 0)
        pos = slot // c.verbs
        verb = torch.where(acting, slot % c.verbs, -1)
        card = state.hand.gather(2, pos.unsqueeze(2)).squeeze(2)
        payment = legal.payment.gather(
            2, slot.view(t, n, 1, 1).expand(t, n, 1, legal.payment.shape[3])
        ).squeeze(2)
        payment = payment * acting.unsqueeze(2)
        coins_total, coins_left, coins_right = (
            payment[:, :, 0],
            payment[:, :, 1],
            payment[:, :, 2],
        )
        coins = (
            state.coins - coins_total + coins_left.roll(1, 1) + coins_right.roll(-1, 1)
        )

        state.hand, state.hand_len = _remove_at(state.hand, state.hand_len, pos, acting)
        discarding = verb == VERB_DISCARD
        gained = 3 * discarding  # coins from the bank
        state.pile, state.pile_len = _append(
            state.pile, state.pile_len, card, discarding
        )

        # Discard builds: the builder takes the chosen pile card.
        builder_choice = torch.where(building.unsqueeze(1) & (choice >= 0), choice, -1)
        db_seat = builder_choice >= 0  # [T, N]
        db_pos = builder_choice.clamp(min=0).max(1).values  # one builder per table
        db_table = db_seat.any(1)
        db_card = state.pile.gather(1, db_pos.unsqueeze(1)).squeeze(1)
        state.pile, state.pile_len = _remove_pile(
            state.pile, state.pile_len, db_pos, db_table
        )
        state.owed = torch.where(db_seat, state.owed & (state.owed - 1), state.owed)

        builds = (verb == VERB_BUILD) | db_seat
        build_card = torch.where(db_seat, db_card.unsqueeze(1), card)
        build_card = torch.where(builds, build_card, 0)
        state.built = state.built.clone()
        state.built.scatter_add_(
            2, build_card.unsqueeze(2), builds.unsqueeze(2).float()
        )
        state.built_this_age = state.built_this_age | builds
        stage_built = verb >= VERB_WONDER
        old_stage = state.stages.clamp(max=STAGES_MAX)
        if c.verbs > VERB_WONDER_SECOND:
            # The row says which effect was taken, for everything read from here on.
            state.wonder = torch.where(takes_second(verb), self._second_row(state), state.wonder)
        gained = gained + torch.where(builds, c.card_coins[build_card], 0)
        gained = gained + torch.where(
            stage_built, c.stage_coins[state.wonder, old_stage], 0
        )
        state.owed = state.owed | torch.where(
            stage_built, c.stage_owe[state.wonder, old_stage], 0
        )
        state.stages = state.stages + stage_built
        gained = gained + self._stage_pawns(state, verb, old_stage)
        # Coins per counted item see every seat's build this turn.
        post = self.derive(state)
        per = torch.where(builds.unsqueeze(2), c.card_coins_per[build_card], 0)
        per = per + torch.where(
            stage_built.unsqueeze(2), c.stage_coins_per[state.wonder, old_stage], 0
        )
        gained = gained + (per * post.around).sum(2)
        turn = Turn(drafting, payment, builds, build_card, stage_built, old_stage)
        state.coins = coins + gained + self._turn_powers(state, d, turn, gained)

        # Hands pass after turns 1-5; after turn 6 each seat discards its
        # last card unless it may play it (Babylon), which turn 7 does.
        passing = drafting & (state.turn < TURNS)
        left = passing & (state.age != 1)
        right = passing & (state.age == 1)
        for mask, shift in ((left, 1), (right, -1)):
            m = mask.view(t, 1, 1)
            state.hand = torch.where(m, state.hand.roll(shift, 1), state.hand)
            state.hand_len = torch.where(
                mask.view(t, 1), state.hand_len.roll(shift, 1), state.hand_len
            )
        play_last = post.acc[:, :, a["flags"].start] > 0
        last = (
            drafting.unsqueeze(1)
            & (state.turn == TURNS).unsqueeze(1)
            & ~play_last
            & (state.hand_len > 0)
        )
        last_card = state.hand.gather(
            2, (state.hand_len - 1).clamp(min=0).unsqueeze(2)
        ).squeeze(2)
        state.pile, state.pile_len = _append(
            state.pile, state.pile_len, last_card, last
        )
        state.hand, state.hand_len = _remove_at(
            state.hand, state.hand_len, state.hand_len - 1, last
        )

        return self._after_step(state, post, drafting | building)

    def _stage_pawns(self, state: State, verb: torch.Tensor, old_stage: torch.Tensor):
        """Apply the Edifice pawns the stages built this turn bring, and
        return the coins [T, N] of their rewards. Nothing in the base game."""
        return 0

    def _penalties(self, state: State, age_end: torch.Tensor) -> torch.Tensor:
        """What stands between an Age's last turn and its conflicts: returns
        the tables of `age_end` [T] that go on to them at once."""
        return age_end

    def _turn_powers(self, state: State, d: Derived, turn: Turn, gained: torch.Tensor):
        """Apply what leaders and their boards add to a card step, and return
        the extra coins [T, N] on top of the `gained` ones. Nothing in the
        base game."""
        return 0

    def _conflicts(self, state: State, post: Derived, age_end: torch.Tensor) -> None:
        """Military conflicts against both neighbours where `age_end` [T]."""
        wins, losses = self._battles(post)
        age_token = torch.nn.functional.one_hot(state.age, 3)  # [T, 3]
        ending = age_end.unsqueeze(1)
        state.tokens = state.tokens + (wins * ending).unsqueeze(2) * age_token.unsqueeze(1)
        state.defeats = state.defeats + losses * ending

    def _battles(self, post: Derived) -> tuple[torch.Tensor, torch.Tensor]:
        """Conflicts won and lost per seat [T, N], were the Age to end now."""
        shields = post.acc[:, :, self.c.acc["shields"].start]
        left, right = shields.roll(-1, 1), shields.roll(1, 1)
        return (shields > left).long() + (shields > right).long(), (shields < left).long() + (shields < right).long()

    def _after_step(self, state: State, post: Derived, stepped: torch.Tensor):
        """Whatever the step opened comes first, then the next turn or the
        end of the Age, for the tables in `stepped` [T]."""
        t, n = state.tables, state.players
        dev = self.device
        # A seat with nothing to build from the pile loses its discard builds.
        owing = (state.owed != 0) & stepped.unsqueeze(1)
        in_pile = torch.arange(PILE_MAX, device=dev) < state.pile_len.unsqueeze(1)
        names = self.c.card_name[state.pile.clamp(min=0)]  # [T, P]
        unbuilt = ~post.name_built.gather(2, names.unsqueeze(1).expand(t, n, PILE_MAX))
        can_build = (unbuilt & in_pile.unsqueeze(1)).any(2)
        state.owed = torch.where(owing & ~can_build, 0, state.owed)
        to_build = stepped & (state.owed != 0).any(1)
        state.phase = torch.where(to_build, PHASE_DISCARD_BUILD, state.phase)

        moving = stepped & ~to_build
        extra = (state.turn == TURNS) & (state.hand_len > 0).any(1)
        next_turn = moving & ((state.turn < TURNS) | extra)
        state.turn = state.turn + next_turn
        state.phase = torch.where(next_turn, PHASE_DRAFT, state.phase)
        return self._finish_age(state, post, self._penalties(state, moving & ~next_turn))

    def _finish_age(self, state: State, post: Derived, age_end: torch.Tensor):
        """The conflicts, then the next Age or the final scores, for the tables in `age_end` [T]."""
        t, n = state.tables, state.players
        dev = self.device
        self._conflicts(state, post, age_end)
        over = age_end & (state.age == 2)
        # One host sync for the step's two rare branches: most steps end no age.
        dealing, finishing = torch.stack([(age_end & ~over).any(), over.any()]).tolist()
        if dealing:
            self._deal_ages(state, age_end)
        state.phase = torch.where(over, PHASE_OVER, state.phase)

        final = self.derive(state).score if finishing else None
        rank_score = torch.zeros((t, n), dtype=torch.float32, device=dev)
        scores = torch.zeros((t, n), dtype=torch.float32, device=dev)
        if final is not None:
            key = final * 1024 + state.coins
            above = (key.unsqueeze(1) > key.unsqueeze(2)).sum(2)  # seats ranked above
            rank = 1 + above
            beaten = (rank.unsqueeze(2) < rank.unsqueeze(1)).float().sum(2)
            tied = (rank.unsqueeze(2) == rank.unsqueeze(1)).float().sum(2) - 1
            share = _ratio(beaten + 0.5 * tied, n - 1)
            rank_score = torch.where(over.unsqueeze(1), share, rank_score)
            scores = torch.where(over.unsqueeze(1), final.float(), scores)
        return over, rank_score, scores


@dataclass
class Derived:
    acc: torch.Tensor  # [T, N, A] accumulated effects
    name_built: torch.Tensor  # [T, N, names] bool
    chain_free: torch.Tensor  # [T, N, cards] bool: a built card chains to it
    counts: torch.Tensor  # [T, N, 10] cards per colour, stages, all cards
    around: torch.Tensor  # [T, N, 30] counts of self, left, right
    complete: torch.Tensor  # [T, N] bool
    score: torch.Tensor  # [T, N] final_score now


@dataclass
class Legal:
    mask: torch.Tensor  # [T, N, slots] bool
    payment: torch.Tensor  # [T, N, slots, 4] coins, to left, to right, free kind (Leaders: and to the bank for a resource)
    left_ahead: torch.Tensor  # [T, N] bool
    can_stage: torch.Tensor  # [T, N] bool: the next Wonder stage is affordable, whatever the phase
    stage_pay: torch.Tensor  # [T, N, 4] its payment


@dataclass
class Turn:
    """One card step's moves, for `Engine._turn_powers`."""

    drafting: torch.Tensor  # [T] bool: a drafting turn (else a discard build)
    payment: torch.Tensor  # [T, N, 4] as `Legal.payment`, zero for a seat that did not act
    builds: torch.Tensor  # [T, N] bool
    build_card: torch.Tensor  # [T, N] card id, 0 without a build
    stage_built: torch.Tensor  # [T, N] bool
    old_stage: torch.Tensor  # [T, N] the stage it built


def _ratio(x: torch.Tensor, divisor: int) -> torch.Tensor:
    """`x as f32 / divisor as f32` as Rust rounds it (IEEE division), float32.

    CUDA divides a tensor by a Python scalar as a multiply by the scalar's
    f32 reciprocal, 1 ulp off for about a third of the values (3 / 7 gives
    0.42857146, Rust 0.42857143). In float64, even by reciprocal, the
    quotient of the small integers and halves divided here rounds to the
    correctly rounded f32 quotient (test_gpu_engine checks the ranges).
    """
    return (x.double() / divisor).float()


def _as_i32(x: torch.Tensor) -> torch.Tensor:
    """u32 values (in int64) reinterpreted as i32, as Rust's `as u32 as i32`."""
    return torch.where(x >= 1 << 31, x - (1 << 32), x)


def _remove_at(hand, hand_len, pos, mask):
    """Remove hand[pos] where `mask`, shifting later cards down (Vec::remove)."""
    width = hand.shape[2]
    j = torch.arange(width, device=hand.device)
    source = (j + (j >= pos.unsqueeze(2)).long()).clamp(max=width - 1)
    shifted = hand.gather(2, source)
    shifted = torch.where(j == width - 1, -1, shifted)
    hand = torch.where(mask.unsqueeze(2), shifted, hand)
    return hand, hand_len - mask.long()


def _append(pile, pile_len, card, mask):
    """Push `card[t, seat]` where `mask`, in seat order, onto each table's pile."""
    t, width = pile.shape
    count = mask.long()
    at = pile_len.unsqueeze(1) + count.cumsum(1) - count
    wide = torch.cat(
        [pile, torch.full((t, 1), -1, dtype=pile.dtype, device=pile.device)], 1
    )
    wide.scatter_(1, torch.where(mask, at, width), torch.where(mask, card, -1))
    return wide[:, :width].contiguous(), pile_len + count.sum(1)


def _remove_pile(pile, pile_len, pos, mask):
    j = torch.arange(PILE_MAX, device=pile.device)
    source = (j + (j >= pos.unsqueeze(1)).long()).clamp(max=PILE_MAX - 1)
    shifted = pile.gather(1, source)
    shifted = torch.where(j == PILE_MAX - 1, -1, shifted)
    return torch.where(mask.unsqueeze(1), shifted, pile), pile_len - mask.long()
