"""The Leaders expansion on the GPU engine (`gpu_engine`): the Standard and
Expert leaders, Roma and Abu Simbel.

Rust stays the reference; `tests/test_gpu_leaders.py` plays both in lockstep. A
card step is the base engine's, with hooks where a leader or its board adds
something. The leader phases (draft, recruitment, a board's leader power)
are rare, so their tables are cut out, stepped and put back; their actions
are `special_rows` of as many columns as a card step has slots, 21 (28 with
the additional wonders):

- draft: keep the leader at hand position 0-3;
- recruitment: recruit position 0-6, then per position sell it (7 + 2i) or
  bury it under the next Wonder stage (8 + 2i; with the additional wonders
  every third column, the last for the stage's second effect);
- power: entomb recruited leader 0-6, else recruit hand position 0-6.

Turn 0 stands for the steps a recruitment opens before the Age's first turn.
Tables come from Rust (`from_words`); this engine deals Ages, not games.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch

import py7wonders

from .action_net import ACTION_FEATURES_V3
from .gpu_engine import (
    CATEGORIES,
    COL_COINS,
    COL_PAYMENT,
    COL_STAGE,
    COL_VP_CONDITIONAL,
    HAND_MAX,
    KEY_NONE,
    KEY_SCALE,
    PHASE_DISCARD_BUILD,
    STAGES_MAX,
    VERB_WONDER_SECOND,
    Content,
    Derived,
    Engine,
    Legal,
    State,
    Turn,
    _MASK32,
    _append,
    _f32_div,
    _gain_row,
    _lsr,
    _next_u64,
    _ratio,
    _remove_at,
    state_words,
)

PHASE_LEADER_DRAFT, PHASE_RECRUIT, PHASE_POWER = 3, 4, 5
LEADERS = 55
HELD_MAX = 7  # leaders in a hand, or face up in a city (gpu_export's slots)
DRAFT_MAX = 4
SEAT_WORDS = 3 + 2 * HELD_MAX + DRAFT_MAX + 5
LEADER_FEATURES = 6  # action columns after the base game's
SEAT_COLUMNS = LEADERS + 4
OBSERVATION = 5 + 7 * SEAT_COLUMNS + 2 * LEADERS  # observation columns after the base game's
GAIN = slice(15, 40)  # an action's gain columns
SYMBOLS_MAX = 8  # science counts the score table covers
YELLOW, PURPLE = 3, 6
SOLOMON = 1  # DiscardBuild::Solomon's bit
SELL_COINS = 3


class LeadersContent(Content):
    """`Content` with the leaders and their two boards."""

    EXPANSIONS = ("", "leaders")
    STAGE_POWERS = ("draw_leaders", "recruit_leader", "entomb_leader")

    def __init__(self, device: torch.device | str = "cpu", additional_wonders: bool = False):
        super().__init__(device, additional_wonders)
        data = py7wonders.leader_content()
        leaders = data["leaders"]
        assert [leader["id"] for leader in leaders] == list(range(LEADERS)), "a column per leader"
        self.first_leader_id = data["first_id"]

        def t(array, dtype=torch.int64):
            return torch.as_tensor(np.ascontiguousarray(array)).to(self.device, dtype)

        acc = np.zeros((LEADERS, self.acc.width), np.int64)
        gain = np.zeros((LEADERS, 25), np.float32)
        coins = np.zeros(LEADERS, np.int64)
        points_per = np.zeros((LEADERS, CATEGORIES), np.int64)
        fewer = np.zeros((LEADERS, CATEGORIES), np.int64)
        self.power: dict[str, tuple[int, int]] = {}  # kind -> (leader, amount) for the one leader that has it
        self.sets: list[tuple[int, list[int], int]] = []  # leader, categories, points per set
        self.most: list[tuple[int, int, int]] = []  # leader, category, points
        for leader in leaders:
            i, (kind, x, y) = leader["id"], leader["power"]
            effects = leader["gains"]
            self._effects_into([e for e in effects if e[0] in ("vp", "military", "science")], acc[i], np.zeros(25, np.float32), False)
            _gain_row(effects, gain[i])
            coins[i] = sum(e[1] for e in effects if e[0] == "coins")
            gain[i, COL_COINS - GAIN.start] = _f32_div(coins[i], 5)
            if kind == "points_per":
                points_per[i, x] += y
            elif kind == "fewer":
                fewer[i, x] += 1
            elif kind == "points_per_set":
                self.sets.append((i, [category for category in range(CATEGORIES) if x >> category & 1], y))
            elif kind == "points_if_most":
                self.most.append((i, x, y))
            elif kind not in ("none", "cities"):
                assert kind not in self.power, f"two leaders with {kind}"
                self.power[kind] = (i, x)
        self.leader_acc = t(acc, torch.float32)
        self.leader_gain = t(gain, torch.float32)
        self.leader_coins = t(coins)
        self.leader_cost = t([leader["cost"] for leader in leaders])  # -1: the Age's number
        self.leader_entomb_points = t([leader["entomb_points"] for leader in leaders])
        self.leader_points_per = t(points_per.T, torch.float32)  # [categories, leaders]
        self.leader_fewer = t(fewer, torch.float32)
        self._boards(t)
        self._science_table(t)
        self.raw_less, self.man_less = (_less(pricing, self.device) for pricing in (self.raw, self.man))

    def _priced(self, parts: set[tuple[int, ...]]) -> list[tuple[int, ...]]:
        """Also every part with one or two resources fewer: one a leader
        waives, one bought from the bank."""
        priced = set(parts)
        for _ in range(2):
            priced |= {smaller for part in priced for smaller in _one_less(part)}
        return sorted(priced)

    def _boards(self, t) -> None:
        """Board powers per board row and leader effects per stage."""
        wonders = self._wonders
        free, own, neighbours = (np.zeros(len(wonders), np.int64) for _ in range(3))
        draws, recruits, entombs = (np.zeros((len(wonders), STAGES_MAX + 1), np.int64) for _ in range(3))
        for w in wonders:
            for kind, x, y, _ in w["power"]:
                if kind == "free_leaders":
                    free[w["row"]] = 1
                else:
                    assert kind == "leader_discount", f"board power {kind}"
                    own[w["row"]], neighbours[w["row"]] = x, y
            for s, (_, effects) in enumerate(w["stages"]):
                for kind, x, _, _ in effects:
                    draws[w["row"], s] += x if kind == "draw_leaders" else 0
                    recruits[w["row"], s] += kind == "recruit_leader"
                    entombs[w["row"], s] += kind == "entomb_leader"
        assert (draws > 0).any(1).sum() <= 1, "one board draws leaders, so draws need no seat order"
        self.board_free = t(free, torch.bool)
        self.board_discount = t(own)
        self.board_discount_around = t(neighbours)
        self.stage_draws, self.stage_recruits, self.stage_entombs = t(draws), t(recruits), t(entombs)
        # Recruitments the stages from `s` on still bring.
        self.recruits_ahead = t(recruits[:, ::-1].cumsum(1)[:, ::-1])

    def _science_table(self, t) -> None:
        """`science_score_with_powers` for every symbol count below
        `SYMBOLS_MAX`, 0-2 wildcards and set of the three powers (bit 0 the
        set bonus, bit 1 a swap, bit 2 a copy of the most owned)."""
        bonus = self.power["set_bonus"][1]
        most = max(int(self.query[:, self.acc["science"]].sum(0).max()), 0) + 1
        assert most < SYMBOLS_MAX, "science counts fit the table"
        table = np.zeros((SYMBOLS_MAX, SYMBOLS_MAX, SYMBOLS_MAX, 3, 8), np.int64)
        for a, b, c, w, powers in np.ndindex(table.shape):
            table[a, b, c, w, powers] = _science((a, b, c), w, bonus * (powers & 1), powers >> 1 & 1, powers >> 2 & 1)
        self.science_table = t(table.reshape(-1))


def _one_less(part: tuple[int, ...]) -> list[tuple[int, ...]]:
    """`part` with one unit fewer of each resource it has; itself if it has none."""
    smaller = [part[:r] + (n - 1,) + part[r + 1 :] for r, n in enumerate(part) if n]
    return smaller or [part]


def _less(pricing, device) -> list[torch.Tensor]:
    """For 0, 1 and 2 units fewer: [parts, variants] indices of the parts
    each part can become, repeated to fill the row."""
    reached = [{part} for part in pricing.parts]
    out = []
    for units in range(3):
        width = max(len(variants) for variants in reached)
        # A part with two units fewer may fall outside the priced ones; it is
        # then no printed cost, so nobody asks for it.
        rows = [[pricing.index.get(v, i) for v in sorted(variants)] for i, variants in enumerate(reached)]
        out.append(torch.tensor([row + [row[0]] * (width - len(row)) for row in rows], device=device))
        reached = [{smaller for v in variants for smaller in _one_less(v)} for variants in reached]
    return out


def _science(counts, wildcards: int, bonus: int, swaps: int, most_owned: int) -> int:
    """`science_score_with_powers` (science.rs) for one player."""
    best = 0
    for x in range(wildcards + 1):
        for y in range(wildcards - x + 1):
            z = wildcards - x - y
            best = max(best, _after_powers((counts[0] + x, counts[1] + y, counts[2] + z), bonus, swaps, most_owned))
    return best


def _after_powers(counts, bonus: int, swaps: int, most_owned: int) -> int:
    top, best = max(counts), 0
    for symbol in range(3):
        if counts[symbol] == top:
            copied = [n + (most_owned if s == symbol and top else 0) for s, n in enumerate(counts)]
            best = max(best, sum(n * n for n in copied) + (7 + bonus) * min(copied))
    if swaps:  # one swap at most: the deck holds one Aganice
        for source in range(3):
            for target in range(3):
                if source != target and counts[source]:
                    swapped = list(counts)
                    swapped[source] -= 1
                    swapped[target] += 1
                    best = max(best, _after_powers(swapped, bonus, 0, most_owned))
    return best


@dataclass
class LeadersState(State):
    """`State` plus the leaders. Lists hold ids in Rust's order, -1 past
    their length."""

    box: torch.Tensor  # [T, LEADERS]
    box_len: torch.Tensor  # [T]
    held: torch.Tensor  # [T, N, HELD_MAX] leaders in hand
    held_len: torch.Tensor  # [T, N]
    draft: torch.Tensor  # [T, N, DRAFT_MAX] the hand being drafted from
    draft_len: torch.Tensor  # [T, N]
    crew: torch.Tensor  # [T, N, HELD_MAX] recruited, face up
    crew_len: torch.Tensor  # [T, N]
    entombed: torch.Tensor  # [T, N] how many
    entombed_points: torch.Tensor  # [T, N]
    recruits_owed: torch.Tensor  # [T, N]
    entombs_owed: torch.Tensor  # [T, N]
    bank_used: torch.Tensor  # [T, N] bool: Berenice paid this turn


@dataclass
class LeadersDerived(Derived):
    crew_on: torch.Tensor  # [T, N, LEADERS] float32 one-hot of the recruited
    fewer: torch.Tensor  # [T, N, CATEGORIES] bool: a resource fewer for this category
    worth: torch.Tensor  # [T, N, LEADERS] points each leader brings now, by itself
    science: torch.Tensor  # [T, N, 8] science score per set of powers


class LeadersEngine(Engine):
    """`Engine` for Leaders tables; see the module docstring."""

    c: LeadersContent

    def setup(self, seeds):
        raise NotImplementedError("Leaders tables are dealt by Rust; use from_words")

    # -- Rust state words ------------------------------------------------------

    def from_words(self, words: torch.Tensor) -> LeadersState:
        n = self.players
        base_words = state_words(n)
        base = super().from_words(words[:, :base_words])
        w = words[:, base_words:].to(self.device, torch.int64)
        assert w.shape[1] == 1 + LEADERS + n * SEAT_WORDS, "words of a Leaders table"
        seats = w[:, 1 + LEADERS :].reshape(len(w), n, SEAT_WORDS)
        held, draft, crew, rest = seats.split([1 + HELD_MAX, 1 + DRAFT_MAX, 1 + HELD_MAX, 5], 2)
        return LeadersState(
            **{f.name: getattr(base, f.name) for f in fields(base)},
            box=w[:, 1 : 1 + LEADERS].clone(),
            box_len=w[:, 0].clone(),
            held=held[:, :, 1:].clone(),
            held_len=held[:, :, 0].clone(),
            draft=draft[:, :, 1:].clone(),
            draft_len=draft[:, :, 0].clone(),
            crew=crew[:, :, 1:].clone(),
            crew_len=crew[:, :, 0].clone(),
            entombed=rest[:, :, 0].clone(),
            entombed_points=rest[:, :, 1].clone(),
            recruits_owed=rest[:, :, 2].clone(),
            entombs_owed=rest[:, :, 3].clone(),
            bank_used=rest[:, :, 4] != 0,
        )

    def to_words(self, state: LeadersState) -> torch.Tensor:
        s = state
        lists = [torch.cat([length.unsqueeze(2), ids], 2) for ids, length in ((s.held, s.held_len), (s.draft, s.draft_len), (s.crew, s.crew_len))]
        rest = torch.stack([s.entombed, s.entombed_points, s.recruits_owed, s.entombs_owed, s.bank_used.long()], 2)
        seats = torch.cat([*lists, rest], 2).reshape(s.tables, -1)
        extra = torch.cat([s.box_len.unsqueeze(1), s.box, seats], 1)
        return torch.cat([super().to_words(state), extra.to(torch.int32)], 1)

    # -- derived state ---------------------------------------------------------

    def derive(self, state: LeadersState) -> LeadersDerived:
        c, a = self.c, self.c.acc
        d = super().derive(state)
        crew_on = _one_hot(state.crew)
        acc = d.acc + (crew_on @ c.leader_acc).round().long()
        fewer = (crew_on @ c.leader_fewer) > 0
        science = self._science_scores(acc[:, :, a["science"]], acc[:, :, a["wildcards"].start])
        worth = self._worth(state, d.counts)
        # The base score counted the cards' symbols, points and shields alone.
        flat = acc[:, :, a["vp"].start] - d.acc[:, :, a["vp"].start]
        cards_science = self._science_scores(d.acc[:, :, a["science"]], d.acc[:, :, a["wildcards"].start])[:, :, 0]
        score = d.score - cards_science + flat + self._crew_points(state, crew_on, worth, science)
        return LeadersDerived(
            acc, d.name_built, d.chain_free, d.counts, d.around, d.complete, score, crew_on, fewer, worth, science
        )

    def _science(self, symbols, wildcards):
        return self._science_scores(symbols, wildcards)[:, :, 0]

    def _science_scores(self, symbols, wildcards):
        """Science score [T, N, 8] with each set of the three powers."""
        at = ((symbols[:, :, 0] * SYMBOLS_MAX + symbols[:, :, 1]) * SYMBOLS_MAX + symbols[:, :, 2]) * 3 + wildcards
        powers = torch.arange(8, device=self.device)
        return self.c.science_table[at.unsqueeze(2) * 8 + powers]

    def _worth(self, state: LeadersState, counts: torch.Tensor) -> torch.Tensor:
        """Points [T, N, LEADERS] of each end-game leader whose points do not
        depend on the others."""
        c = self.c
        worth = (counts.float() @ c.leader_points_per).round().long()
        for leader, categories, points in c.sets:
            worth[:, :, leader] = points * counts[:, :, categories].min(2).values
        for leader, category, points in c.most:
            worth[:, :, leader] = points * _leads(counts[:, :, category])
        pairs = (state.tokens // 2 * self.token_values).sum(2)
        for kind, value in (
            ("points_per_token", state.tokens.sum(2)),
            ("points_per_3_coins", state.coins // 3),
            ("points_without_defeats", state.defeats == 0),
            ("points_if_richest", _leads(state.coins)),
        ):
            leader, points = c.power[kind]
            worth[:, :, leader] = points * value
        worth[:, :, c.power["points_per_token_pair"][0]] = pairs
        return worth

    def _powers(self, crew_on: torch.Tensor) -> torch.Tensor:
        """Each seat's set of science powers [T, N], an index into `science`."""
        return sum((crew_on[:, :, self.c.power[kind][0]] > 0).long() << bit for bit, kind in enumerate(("set_bonus", "swap", "most_owned")))

    def _crew_points(self, state, crew_on, worth, science) -> torch.Tensor:
        """`leader_score` plus the science score [T, N]."""
        only, points = self.c.power["points_if_only"]
        alone = points * ((crew_on[:, :, only] > 0) & (state.crew_len == 1))
        together = science.gather(2, self._powers(crew_on).unsqueeze(2)).squeeze(2)
        return (worth * crew_on.long()).sum(2) + alone + together + state.entombed_points

    def _points_now(self, state, d: LeadersDerived, leader: torch.Tensor) -> torch.Tensor:
        """`leader_points_now` for leaders [T, N, S]: what each adds to a crew
        without it."""
        c = self.c
        points = d.worth.gather(2, leader)
        inside = d.crew_on.gather(2, leader) > 0
        others = state.crew_len.unsqueeze(2) - inside.long()
        only, alone = c.power["points_if_only"]
        points = points + alone * ((leader == only) & (others == 0))
        points = points - alone * ((leader != only) & (d.crew_on[:, :, only] > 0).unsqueeze(2) & (others == 1))
        powers = self._powers(d.crew_on).unsqueeze(2).expand(leader.shape)
        for bit, kind in enumerate(("set_bonus", "swap", "most_owned")):
            with_it = d.science.gather(2, powers | 1 << bit)
            without = d.science.gather(2, powers & ~(1 << bit))
            points = points + torch.where(leader == c.power[kind][0], with_it - without, 0)
        return points

    # -- legal actions ---------------------------------------------------------

    def _pay(self, state, d: LeadersDerived, best, left_ahead, q_raw, q_man, cost_coins, category):
        """As the base engine's, but a leader may waive one resource
        (`fewer`) and Bilkis buys one from the bank for a coin. The cheapest
        way wins, then the most coins to the neighbour ahead, then the bank
        left out. The payment gains a column: resources bought from the bank."""
        t, n = state.tables, state.players
        if category is None:
            fewer = d.fewer[:, :, 8]
        else:
            fewer = d.fewer.gather(2, category)
        bilkis = d.crew_on[:, :, self.c.power["bank_purchase"][0]] > 0
        bilkis = bilkis.reshape(t, n, *([1] * (q_raw.dim() - 2)))
        raw, man = (
            torch.stack([_cheapest(keys, q, less) for less in tables])
            for keys, q, tables in ((best[0], q_raw, self.c.raw_less), (best[1], q_man, self.c.man_less))
        )
        # The key of k resources fewer in all, k = 0-2; a category that has
        # none left to waive counts as one that waives nothing.
        keys = [torch.stack([raw[i] + man[k - i] for i in range(k + 1)]).min(0).values for k in range(3)]
        own = torch.where(fewer, keys[1], keys[0])
        banked = torch.where(fewer, keys[2], keys[1]) + KEY_SCALE  # and a coin to the bank
        use_bank = bilkis & (banked < own)
        key = torch.where(use_bank, banked, own)
        ok = key < KEY_NONE
        key = torch.where(ok, key, 2 * (KEY_SCALE - 1))
        # Two keys summed: coins * KEY_SCALE + 2 * (KEY_SCALE - 1) - lead. A
        # lead is at most 14 coins (7 resources at 2).
        coins = (key - 2 * (KEY_SCALE - 1) + KEY_SCALE - 1) // KEY_SCALE
        lead = coins * KEY_SCALE + 2 * (KEY_SCALE - 1) - key
        bank = (use_bank & ok).long()
        other = coins - bank - lead
        ahead = left_ahead.reshape(t, n, *([1] * (q_raw.dim() - 2)))
        total = cost_coins + coins
        budget = state.coins.reshape(t, n, *([1] * (q_raw.dim() - 2)))
        paid = [total, torch.where(ahead, lead, other), torch.where(ahead, other, lead), bank]
        return ok & (total <= budget), paid

    def _leader_free(self, d: LeadersDerived, card):
        ramses = d.crew_on[:, :, self.c.power["free_purple"][0]] > 0
        return ramses.unsqueeze(2) & (self.c.card_color[card] == PURPLE)

    def leader_cost(self, state: LeadersState, d: LeadersDerived) -> torch.Tensor:
        """What each leader would cost each seat now [T, N, LEADERS]."""
        c = self.c
        maecenas = d.crew_on[:, :, c.power["free_leaders"][0]] > 0
        around = c.board_discount_around[state.wonder]
        discount = c.board_discount[state.wonder] + around.roll(1, 1) + around.roll(-1, 1)
        printed = torch.where(c.leader_cost >= 0, c.leader_cost, self._leader_age(state).unsqueeze(1) + 1)  # [T, LEADERS]
        cost = (printed.unsqueeze(1) - discount.unsqueeze(2)).clamp(min=0)
        return torch.where((maecenas | c.board_free[state.wonder]).unsqueeze(2), 0, cost)

    def _leader_age(self, state: LeadersState) -> torch.Tensor:
        """The Age [T] leaders are priced in: a recruitment's coming one."""
        before = (state.phase == PHASE_RECRUIT) & (state.turn > 1)  # turn 1: before Age I
        return state.age + before

    def special_rows(self, state, d, legal):
        blocks = [
            (rows, torch.nn.functional.pad(features, (0, LEADER_FEATURES)), ids, mask)
            for rows, features, ids, mask in super().special_rows(state, d, legal)
        ]
        tables = self._leader_tables(state)
        if len(tables):
            features, ids, mask = self._leader_rows(state.select(tables), _select(d, tables), _select(legal, tables))
            seats = tables.unsqueeze(1) * state.players + self.seat_ids
            blocks.append((seats.flatten(), features.flatten(0, 1), ids.flatten(0, 1), mask.flatten(0, 1)))
        return blocks

    def _leader_tables(self, state: LeadersState) -> torch.Tensor:
        return ((state.phase >= PHASE_LEADER_DRAFT) & ~state.retired).nonzero().squeeze(1)

    def _moves(self, state: LeadersState) -> Moves:
        """What each column of a leader row plays, whether or not it is legal."""
        t, n = state.tables, state.players
        drafting = (state.phase == PHASE_LEADER_DRAFT).view(t, 1, 1)
        recruiting = (state.phase == PHASE_RECRUIT).view(t, 1, 1)
        entombing = ((state.phase == PHASE_POWER).unsqueeze(1) & (state.entombs_owed > 0)).unsqueeze(2)
        columns = self.c.slots
        column = torch.arange(columns, device=self.device)
        early = column < HELD_MAX
        # Past the recruitments each position has a column to sell it and one per effect of the stage.
        ways = self.c.verbs - 1
        position = torch.where(early, column, (column - HELD_MAX) // ways).expand(t, n, columns)
        way = (column - HELD_MAX) % ways
        draft = torch.nn.functional.pad(state.draft, (0, HELD_MAX - DRAFT_MAX), value=-1)
        leader = torch.where(drafting, draft.gather(2, position), torch.where(entombing, state.crew.gather(2, position), state.held.gather(2, position)))
        late = recruiting & ~early
        return Moves(
            leader=leader,
            position=position,
            keep=drafting & early,
            recruit=~drafting & ~entombing & early,
            sell=late & (way == 0),
            stage=late & (way > 0),
            second=late & (way == 2),
            entomb=entombing & early,
        )

    def _leader_rows(self, state: LeadersState, d: LeadersDerived, legal: Legal):
        """Features [T, N, columns, F], ids and mask of tables in a leader phase."""
        c = self.c
        t, n, columns = state.tables, state.players, self.c.slots
        moves = self._moves(state)
        leader = moves.leader.clamp(min=0)
        cost = self.leader_cost(state, d).gather(2, leader)
        owed = (state.phase == PHASE_RECRUIT).unsqueeze(1) | (state.recruits_owed > 0)
        may = (
            moves.keep
            | moves.entomb
            | moves.sell
            | (moves.recruit & (cost <= state.coins.unsqueeze(2)) & owed.unsqueeze(2))
            | (moves.stage & legal.can_stage.unsqueeze(2))
        )
        mask = may & (moves.leader >= 0) & (~moves.second | self._has_second(state).unsqueeze(2))

        f = torch.float32
        out = torch.zeros((t, n, columns, ACTION_FEATURES_V3 + LEADER_FEATURES), dtype=f, device=self.device)
        out[..., 0] = moves.recruit.to(f)
        out[..., 1] = moves.stage.to(f)
        out[..., 2] = moves.sell.to(f)
        out[..., GAIN] = c.leader_gain[leader] * (moves.keep | moves.recruit).unsqueeze(3)
        out[..., GAIN.start] += _ratio(c.leader_entomb_points[leader], 5) * moves.entomb
        stage = state.stages.clamp(max=STAGES_MAX)
        # The gains and payment of a stage are the same whatever goes under it.
        all_dynamic = self.action_dynamic(state, d, legal)
        assert COL_STAGE == GAIN.start - 1
        for verb, wonder in self._stage_rows(state):
            buried = c.stage_feat[wonder, stage].clone()  # [T, N, 46]
            dynamic = all_dynamic[:, :, verb]
            buried[..., COL_VP_CONDITIONAL] = dynamic[..., 0]
            buried[..., COL_COINS] = dynamic[..., 1]
            buried[..., COL_PAYMENT : COL_PAYMENT + 3] = _ratio(legal.stage_pay[..., [1, 2, 0]], 5)
            buried[..., COL_PAYMENT + 3] = 1.0  # FreeReason::Paid
            here = moves.stage & (moves.second == (verb == VERB_WONDER_SECOND))
            out[..., COL_STAGE:ACTION_FEATURES_V3] += buried[..., COL_STAGE:].unsqueeze(2) * here.unsqueeze(3)
        extra = [torch.ones_like(cost, dtype=f), moves.keep.to(f), moves.recruit.to(f), moves.entomb.to(f)]
        extra += [_ratio(cost, 5), _ratio(self._points_now(state, d, leader), 5)]
        out[..., ACTION_FEATURES_V3:] = torch.stack([x.expand(t, n, columns) for x in extra], 3)
        return out * mask.unsqueeze(3), (c.first_leader_id + leader) * mask, mask

    # -- features ------------------------------------------------------------

    def observe(self, state: LeadersState, d: LeadersDerived) -> torch.Tensor:
        """The base observation with `schema_leaders`' block after it."""
        t, n = state.tables, state.players
        f = torch.float32
        # Turn 0 is Rust's turn 1, with a recruitment's steps still open.
        shown = LeadersState(**{**{x.name: getattr(state, x.name) for x in fields(state)}, "turn": state.turn.clamp(min=1)})
        base = super().observe(shown, d)
        drafting = state.phase == PHASE_LEADER_DRAFT
        kind = torch.stack([state.phase < PHASE_LEADER_DRAFT, drafting, state.phase == PHASE_RECRUIT, state.phase == PHASE_POWER], 1).to(f)
        round_ = _ratio((DRAFT_MAX - state.draft_len[:, 0]) * drafting, 3)
        table = torch.cat([kind, round_.unsqueeze(1)], 1).unsqueeze(1).expand(t, n, 5)
        c = self.c
        around = c.board_discount_around[state.wonder]
        discount = c.board_discount[state.wonder] + around.roll(1, 1) + around.roll(-1, 1)
        free = c.board_free[state.wonder] | (d.crew_on[:, :, c.power["free_leaders"][0]] > 0)
        numbers = torch.stack([_ratio(state.held_len, 4), state.entombed.to(f), _ratio(discount, 2), free.to(f)], 2)
        seat = torch.cat([d.crew_on, numbers], 2)
        seats = seat[:, self.seat_order].reshape(t, n, n * SEAT_COLUMNS)
        pad = torch.zeros((t, n, (7 - n) * SEAT_COLUMNS), dtype=f, device=self.device)
        out = torch.cat([base, table, seats, pad, _one_hot(state.held), _one_hot(state.draft)], 2)
        assert out.shape[2] == base.shape[2] + OBSERVATION
        return out

    def features(self, state, d, legal):
        features, ids = super().features(state, d, legal)
        return torch.nn.functional.pad(features, (0, LEADER_FEATURES)), ids

    # -- step ----------------------------------------------------------------

    def step(self, state: LeadersState, d: LeadersDerived, legal: Legal, choice: torch.Tensor):
        tables = self._leader_tables(state)
        if not len(tables):
            return super().step(state, d, legal, choice)
        # Cut out before the card step, which may bring other tables to a leader phase.
        cut = state.select(tables)
        parts = _select(d, tables), _select(legal, tables), choice[tables]
        results = super().step(state, d, legal, choice)
        for whole, part in zip(results, self._leader_step(cut, *parts)):
            whole[tables] = part
        state.assign(tables, cut)
        return results

    def _turn_powers(self, state: LeadersState, d: LeadersDerived, turn: Turn, gained: torch.Tensor):
        state.bank_used = state.bank_used & ~turn.drafting.unsqueeze(1)
        chained = turn.builds & (turn.payment[:, :, 3] == 1)
        yellow = turn.builds & (self.c.card_color[turn.build_card] == YELLOW)
        extra = (
            self._refund(d, turn.payment)
            + self._amount(d, "coins_per_chain") * chained
            + self._amount(d, "coins_per_yellow") * yellow
        )
        extra = extra + self._bank_bonus(state, d, gained + extra)
        self._stage_powers(state, turn.stage_built, turn.old_stage)
        return extra

    def _amount(self, d: LeadersDerived, kind: str) -> torch.Tensor:
        """The amount of `kind` a seat's leaders give [T, N], 0 without one."""
        leader, amount = self.c.power[kind]
        return amount * (d.crew_on[:, :, leader] > 0)

    def _refund(self, d: LeadersDerived, payment: torch.Tensor) -> torch.Tensor:
        """Hatshepsut's coins: 1 per seller paid, the bank included."""
        sellers = (payment[:, :, [1, 2, 4]] > 0).sum(2)
        return sellers * (d.crew_on[:, :, self.c.power["trade_refund"][0]] > 0)

    def _bank_bonus(self, state: LeadersState, d: LeadersDerived, gained: torch.Tensor) -> torch.Tensor:
        """Berenice's coin on the first `gained` coins of the turn."""
        berenice = d.crew_on[:, :, self.c.power["bank_bonus"][0]] > 0
        pays = berenice & (gained > 0) & ~state.bank_used
        state.bank_used = state.bank_used | pays
        return self.c.power["bank_bonus"][1] * pays

    def _stage_powers(self, state: LeadersState, built: torch.Tensor, stage: torch.Tensor) -> None:
        """What the leader boards' stages owe or draw where `built` [T, N]."""
        c = self.c
        state.recruits_owed = state.recruits_owed + c.stage_recruits[state.wonder, stage] * built
        state.entombs_owed = state.entombs_owed + c.stage_entombs[state.wonder, stage] * built
        draws = c.stage_draws[state.wonder, stage] * built
        tables = draws.any(1).nonzero().squeeze(1)
        if not len(tables):
            return
        seat = draws[tables].argmax(1)
        count = draws[tables, seat]
        assert bool((state.box_len[tables] > count).all()), "the box outlasts the draw"
        for k in range(int(count.max())):
            due = k < count
            at, rows = tables[due], seat[due]
            size = state.box_len[at]
            index, state.rng[at], retry = _range_each(state.rng[at], size)
            assert not bool(retry.any()), "an RNG range retried (probability < 2^-56)"
            leader = state.box[at, index]
            state.box[at, index] = state.box[at, size - 1]
            state.box[at, size - 1] = -1
            state.box_len[at] = size - 1
            state.held[at, rows, state.held_len[at, rows]] = leader
            state.held_len[at, rows] += 1

    def _conflicts(self, state: LeadersState, post: LeadersDerived, age_end: torch.Tensor) -> None:
        shields = post.acc[:, :, self.c.acc["shields"].start]
        ending = age_end.unsqueeze(1)
        wins, losses = self._battles(post)
        tokens = torch.nn.functional.one_hot(state.age, 3).unsqueeze(1)
        state.tokens = state.tokens + (wins * ending).unsqueeze(2) * tokens
        # Tomyris hands her defeats to the winner.
        deflects = post.crew_on[:, :, self.c.power["deflect_defeats"][0]] > 0
        handed = ((shields.roll(-1, 1) < shields) & deflects.roll(-1, 1)).long()
        handed = handed + ((shields.roll(1, 1) < shields) & deflects.roll(1, 1)).long()
        state.defeats = state.defeats + (torch.where(deflects, 0, losses) + handed) * ending
        paid = self._amount(post, "coins_per_token") * wins * ending
        state.coins = state.coins + paid + self._bank_bonus(state, post, paid)

    def _deal_ages(self, state: LeadersState, age_end: torch.Tensor) -> None:
        # A recruitment comes before the next Age's cards.
        state.phase = torch.where(age_end & (state.age < 2), PHASE_RECRUIT, state.phase)

    def _after_step(self, state: LeadersState, post: LeadersDerived, stepped: torch.Tensor):
        """Leader powers a board's stage owes come first; one with nothing to
        act on is lost."""
        # A card Solomon builds at turn 0 is not the Age's first (Olympia Night).
        state.built_this_age = state.built_this_age & (state.turn > 0).unsqueeze(1)
        cost = self.leader_cost(state, post).gather(2, state.held.clamp(min=0))
        affordable = ((state.held >= 0) & (cost <= state.coins.unsqueeze(2))).any(2)
        entomb = (state.entombs_owed > 0) & (state.crew_len > 0)
        recruit = (state.recruits_owed > 0) & affordable
        here = stepped.unsqueeze(1)
        state.entombs_owed = torch.where(here & ~entomb, 0, state.entombs_owed)
        state.recruits_owed = torch.where(here & ~recruit, 0, state.recruits_owed)
        powered = stepped & (entomb | recruit).any(1)
        state.phase = torch.where(powered, PHASE_POWER, state.phase)
        return super()._after_step(state, post, stepped & ~powered)

    def _leader_step(self, state: LeadersState, d: LeadersDerived, legal: Legal, choice: torch.Tensor):
        """`advance_leader_recruitment` for tables all in a leader phase."""
        c = self.c
        t, n = state.tables, state.players
        drafting, recruiting = state.phase == PHASE_LEADER_DRAFT, state.phase == PHASE_RECRUIT
        age = self._leader_age(state)
        acting = choice >= 0
        column = choice.clamp(min=0).unsqueeze(2)
        moves = self._moves(state)
        leader = torch.where(acting, moves.leader.gather(2, column).squeeze(2), 0)
        position = moves.position.gather(2, column).squeeze(2)
        keep, recruit, sell, stage, second, entomb = (
            move.expand(t, n, c.slots).gather(2, column).squeeze(2) & acting
            for move in (moves.keep, moves.recruit, moves.sell, moves.stage, moves.second, moves.entomb)
        )
        cost = self.leader_cost(state, d).gather(2, leader.unsqueeze(2)).squeeze(2)
        power = (state.phase == PHASE_POWER).unsqueeze(1)

        # Leaders leave their hands and every cost is paid.
        state.draft, state.draft_len = _remove_at(state.draft, state.draft_len, position, keep)
        state.held, state.held_len = _remove_at(state.held, state.held_len, position, recruit | sell | stage)
        state.crew, state.crew_len = _remove_at(state.crew, state.crew_len, position, entomb)
        state.held, state.held_len = _push(state.held, state.held_len, leader, keep)
        state.crew, state.crew_len = _push(state.crew, state.crew_len, leader, recruit)
        payment = legal.stage_pay * stage.unsqueeze(2)
        paid = -cost * recruit - payment[:, :, 0] + payment[:, :, 1].roll(1, 1) + payment[:, :, 2].roll(-1, 1)
        state.recruits_owed = state.recruits_owed - (recruit & power).long()
        state.entombs_owed = state.entombs_owed - entomb.long()
        state.entombed = state.entombed + entomb
        state.entombed_points = state.entombed_points + c.leader_entomb_points[leader] * entomb

        # Effects.
        solomon = recruit & (leader == c.power["solomon"][0])
        old_stage = state.stages.clamp(max=STAGES_MAX)
        state.wonder = torch.where(second, self._second_row(state), state.wonder)
        state.owed = state.owed | SOLOMON * solomon | c.stage_owe[state.wonder, old_stage] * stage
        state.stages = state.stages + stage
        gained_token = self._tokens_now(state, leader, recruit, age)
        post = self.derive(state)
        per = (c.stage_coins_per[state.wonder, old_stage] * post.around).sum(2)
        gained = (
            SELL_COINS * sell
            + self._refund(d, payment)
            + c.leader_coins[leader] * recruit
            + (c.stage_coins[state.wonder, old_stage] + per) * stage
            + self._amount(d, "coins_per_token") * gained_token
        )
        state.coins = state.coins + paid + gained + self._bank_bonus(state, d, gained)
        self._stage_powers(state, stage, old_stage)

        # Hands pass right; the last round leads to the first recruitment.
        passed = drafting.view(t, 1, 1)
        state.draft = torch.where(passed, state.draft.roll(-1, 1), state.draft)
        state.phase = torch.where(drafting & (state.draft_len[:, 0] == 0), PHASE_RECRUIT, state.phase)
        self._open_age(state, recruiting, age)
        return self._after_step(state, post, ~drafting)

    def _tokens_now(self, state: LeadersState, leader, recruit, age) -> torch.Tensor:
        """Nitocris takes a victory token and Telesilla clears her defeats
        and costs every other seat their least valuable token, in seat order.
        Returns who took a token [T, N]."""
        taking = recruit & (leader == self.c.power["token_now"][0])
        clearing = recruit & (leader == self.c.power["clear_defeats"][0])
        state.defeats = torch.where(clearing, 0, state.defeats)
        token = torch.nn.functional.one_hot(age, 3).unsqueeze(1) * taking.unsqueeze(2)
        first = ((taking * self.seat_ids).sum(1) < (clearing * self.seat_ids).sum(1)).view(-1, 1, 1)
        tokens = state.tokens + token * first
        loses = (clearing.any(1, keepdim=True) & ~clearing).unsqueeze(2)
        lowest = (tokens > 0) & ((tokens > 0).long().cumsum(2) == 1)
        state.tokens = tokens - (lowest & loses).long() + token * ~first
        return taking

    def _open_age(self, state: LeadersState, recruiting: torch.Tensor, age: torch.Tensor) -> None:
        """After a recruitment: before Age III, leaders nobody can recruit
        any more go back to the box. Then the Age's cards are dealt."""
        t, n = state.tables, state.players
        later = (state.recruits_owed > 0) | (self.c.recruits_ahead[state.wonder, state.stages.clamp(max=STAGES_MAX)] > 0)
        returns = (recruiting & (age == 2)).unsqueeze(1) & ~later
        back = returns.unsqueeze(2) & (state.held >= 0)
        state.box, state.box_len = _append(state.box, state.box_len, state.held.reshape(t, -1), back.reshape(t, -1))
        state.held = torch.where(returns.unsqueeze(2), -1, state.held)
        state.held_len = torch.where(returns, 0, state.held_len)
        for coming in range(3):
            tables = (recruiting & (age == coming)).nonzero().squeeze(1)
            if len(tables):
                retry = self._deal_age(state, tables, coming)
                assert not bool(retry.any()), "an RNG range retried (probability < 2^-56)"
                state.turn[tables] = 0


@dataclass
class Moves:
    """The columns of a leader row, all [T, N, columns] or broadcast to it."""

    leader: torch.Tensor  # -1 for an empty position
    position: torch.Tensor  # in the hand, draft hand or crew it is taken from
    keep: torch.Tensor
    recruit: torch.Tensor
    sell: torch.Tensor
    stage: torch.Tensor
    second: torch.Tensor  # those of `stage` that take its second effect
    entomb: torch.Tensor


def _select(record, index: torch.Tensor):
    """A dataclass of per-table tensors at the tables `index`."""
    return type(record)(**{f.name: getattr(record, f.name)[index] for f in fields(record)})


def _one_hot(ids: torch.Tensor) -> torch.Tensor:
    """[..., LEADERS] float32: 1 for each id in `ids` [..., S], -1 being none."""
    out = torch.zeros((*ids.shape[:-1], LEADERS + 1), dtype=torch.float32, device=ids.device)
    return out.scatter_(-1, torch.where(ids >= 0, ids, LEADERS), 1.0)[..., :LEADERS]


def _leads(count: torch.Tensor) -> torch.Tensor:
    """[T, N] bool: more than each neighbour."""
    return (count > count.roll(-1, 1)) & (count > count.roll(1, 1))


def _cheapest(keys: torch.Tensor, q: torch.Tensor, less: torch.Tensor) -> torch.Tensor:
    """The smallest key among the variants `less` [parts, V] of each cost
    part `q` [T, N, ...], from `keys` [T, N, parts]; int64."""
    t, n = q.shape[:2]
    variants = less[q]  # [T, N, ..., V]
    return keys.gather(2, variants.reshape(t, n, -1)).reshape(variants.shape).min(-1).values.long()


def _push(ids, length, leader, mask):
    """Append `leader` [T, N] to the lists `ids` [T, N, S] where `mask`."""
    assert bool((length + mask.long() <= ids.shape[2]).all()), "a list outgrew its slots"
    at = length.clamp(max=ids.shape[2] - 1).unsqueeze(2)
    pushed = ids.scatter(2, at, leader.unsqueeze(2))
    return torch.where(mask.unsqueeze(2), pushed, ids), length + mask.long()


def _range_each(rng: torch.Tensor, n: torch.Tensor):
    """`RngState::range(n)` with each row's own n [M] >= 2; see `_range`."""
    assert bool(((n >= 2) & (n < 1 << 16)).all())
    x, rng = _next_u64(rng)
    low_product = (x & _MASK32) * n
    high_product = _lsr(x, 32) * n
    value = _lsr(high_product + _lsr(low_product, 32), 32)
    low = (high_product << 32) + low_product
    threshold = (1 << 32) % n * ((1 << 32) % n) % n  # 2^64 mod n
    return value, rng, (low >= 0) & (low < threshold)


assert HELD_MAX == HAND_MAX, "a leader row is as wide as a drafting one"
assert PHASE_DISCARD_BUILD < PHASE_LEADER_DRAFT
