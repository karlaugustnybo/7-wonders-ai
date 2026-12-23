"""The Edifice expansion on the GPU engine (`gpu_engine`), with Ur and
Carthage among the boards.

Rust stays the reference; `tests/test_gpu_edifice.py` plays both in lockstep.
A card step is the base engine's, with two verbs more per hand position: the
next stage, by either of its effects, joining the Age's Edifice too.

What a pawn brings follows from the pawns a seat holds and which Edifices
stand, so shields, resources and points are derived from those each step.
Coins, victory tokens and cleared defeats come once, on the step that takes
the pawn or finishes the Edifice.

The steps where seats pick (the Age of a pawn, a card or tokens to give back)
are rare, so their tables are cut out, stepped and put back. A pick is a
column of `special_rows`: Age 0-2, the k-th card a seat may give back in id
order, or one of the six ways to give back two tokens.

Tables come from Rust (`from_words`); this engine deals Ages, not games. It
does not play Leaders and Edifice together.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch

import py7wonders

from .gpu_engine import (
    ACTION_FEATURES,
    CATEGORIES,
    COLORS,
    COL_COINS,
    COL_VP_CONDITIONAL,
    DYNAMIC,
    HAND_MAX,
    PURPLE,
    STAGES_MAX,
    VERB_JOIN,
    VERB_WONDER,
    Content,
    Derived,
    Engine,
    Legal,
    State,
    _append,
    _gain_row,
    _ratio,
    _seat_weights,
    state_words,
)

PHASE_CHOICE, PHASE_PENALTY = 6, 7
EDIFICES, AGES = 15, 3
TABLE_WORDS = 2 * AGES
SEAT_WORDS = 3 * AGES + 1
SEAT_COLUMNS = 4 * AGES
OBSERVATION = EDIFICES + 2 * AGES + 7 + 3 + 7 * SEAT_COLUMNS  # observation columns after the base game's
GAIN = 25
GAIN_AT = slice(15, 15 + GAIN)  # an action's gain columns in the base game's
# Columns of the action block after the base game's (`schema_edifice`).
JOINS, COST, LAST, PAWNS_LEFT, PICKS, PAWNS, CERTAIN = 0, 1, 2, 3, 4, 7, 10
REWARD, ESCAPED, TOKENS_LOST = slice(11, 37), slice(37, 40), slice(40, 43)
ACTION_EXTRA = 43
# `EdificeState.pick`.
PICK_NONE, PICK_AGE, PICK_CARD, PICK_TOKENS = 0, 1, 2, 3
PAWN_COUNT = {3: 2, 4: 3, 5: 3, 6: 4, 7: 5}
DEBT_POINTS = (2, 3, 5)
TOKEN_POINTS = (1, 3, 5)
TOKENS_LOST_COUNT = 2  # what the one Edifice that takes victory tokens takes
# In the order Rust lists them.
TOKEN_COMBOS = ((0, 0, 2), (0, 1, 1), (0, 2, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0))
BROWN, GREY = 0, 1
# What a gain column's count is divided by (`_gain_row`): flat and conditional
# points, shields, symbols and resources, coins, discounts, special effects.
GAIN_DIVISORS = (5, 5, 2, *[1] * 18, 5, 2, 2, 1)


class EdificeContent(Content):
    """`Content` with the Edifices and the boards dealt with them."""

    EXPANSIONS = ("", "edifice")
    STAGE_POWERS = ("edifice_pawn",)
    JOINS = True
    ACTION_EXTRA = ACTION_EXTRA

    def __init__(self, device: torch.device | str = "cpu"):
        super().__init__(device, additional_wonders=True)  # Edifice tables deal Carthage too.
        data = py7wonders.edifice_content()
        edifices = data["edifices"]
        assert [e["id"] for e in edifices] == list(range(EDIFICES)), "a column per Edifice"
        self.first_removed_id = data["first_removed_id"]
        self.pick_id = data["pick_id"]

        def t(array, dtype=torch.int64):
            return torch.as_tensor(np.ascontiguousarray(array)).to(self.device, dtype)

        acc = np.zeros((EDIFICES, self.acc.width), np.int64)
        gain = np.zeros((EDIFICES, GAIN), np.int64)
        points_per = np.zeros((EDIFICES, 3 * CATEGORIES), np.int64)
        tokens = np.zeros((EDIFICES, AGES), np.int64)
        coins, sets, colors, copies, clears = (np.zeros(EDIFICES, np.int64) for _ in range(5))
        takes_coins, takes_tokens = np.zeros(EDIFICES, np.int64), np.zeros(EDIFICES, np.int64)
        takes_color = np.full(EDIFICES, -1, np.int64)
        for e in edifices:
            i = e["id"]
            for kind, x, y, z in e["reward"]:
                if kind in ("military", "choice"):
                    self._effects_into([(kind, x, y, z)], acc[i], np.zeros(GAIN, np.float32), tradeable=False)
                elif kind == "coins":
                    coins[i] += x
                elif kind == "points_per":
                    points_per[i] += _seat_weights(x, y, z)
                elif kind == "victory_token":
                    tokens[i, x] += 1
                elif kind == "clear_defeats":
                    clears[i] = 1
                elif kind == "points_per_brown_grey_set":
                    sets[i] += x
                elif kind == "points_per_color":
                    colors[i] += x
                else:
                    assert kind == "copy_guild", f"Edifice reward {kind}"
                    copies[i] = 1
            row = np.zeros(GAIN, np.float32)
            _gain_row(e["reward"], row)
            gain[i] = np.rint(row * np.array(GAIN_DIVISORS))
            gain[i, COL_COINS - GAIN_AT.start] = coins[i]
            kind, amount = e["penalty"]
            if kind == "coins":
                takes_coins[i] = amount
            elif kind == "card":
                takes_color[i] = amount
            else:
                assert kind == "tokens" and amount == TOKENS_LOST_COUNT, f"Edifice penalty {e['penalty']}"
                takes_tokens[i] = amount
        self.edifice_cost = t([e["cost"] for e in edifices])
        self.edifice_acc = t(acc, torch.float32)
        self.edifice_gain = t(gain, torch.float32)
        self.edifice_points_per = t(points_per, torch.float32)
        self.edifice_tokens = t(tokens)
        self.edifice_coins, self.edifice_clears = t(coins), t(clears)
        self.edifice_sets, self.edifice_colors, self.edifice_copies = t(sets), t(colors), t(copies)
        self.edifice_takes_coins, self.edifice_takes_tokens = t(takes_coins), t(takes_tokens)
        self.edifice_takes_color = t(takes_color)  # -1: no card
        # What joining escapes, as the observation and the actions show it.
        self.edifice_penalty = torch.stack(
            [_ratio(self.edifice_takes_coins, 5), (self.edifice_takes_color >= 0).float(), _ratio(self.edifice_takes_tokens, 2)], 1
        )
        self.gain_divisors = t([*GAIN_DIVISORS, 5])  # and the points a reward is worth now
        self._stages(t)
        self._guilds(t)
        # Names of the colour an Edifice takes, dealt by its Age: a city holds at most one card of each.
        cards = self._cards
        self.removable_max = max(
            len({c["name"] for c in cards if c["color"] == takes_color[e["id"]] and c["age"] <= e["age"]}) for e in edifices
        )

    def _stages(self, t) -> None:
        """The pawns each Wonder stage takes from the box, per board row."""
        pawns = np.zeros((self.num_wonders, STAGES_MAX + 1, AGES), np.int64)
        picks = np.zeros((self.num_wonders, STAGES_MAX + 1), bool)
        for w in self._wonders:
            assert w["power"] == [], "no board of these has a power beyond its stages"
            for s, (_, effects) in enumerate(w["stages"]):
                for kind, age, _, _ in effects:
                    if kind == "edifice_pawn" and age >= 0:
                        pawns[w["row"], s, age] += 1
                    elif kind == "edifice_pawn":
                        picks[w["row"], s] = True
        self.stage_pawns, self.stage_picks = t(pawns), t(picks, torch.bool)

    def _guilds(self, t) -> None:
        """The Purple cards, for the Edifice that scores the best one again."""
        guilds = [c for c in self._cards if c["color"] == PURPLE]
        for c in guilds:
            assert {e[0] for e in c["effects"]} <= {"points_per", "vp_if_complete", "wildcard"}, f"guild {c['name']}"
        self.guilds = t([c["id"] for c in guilds])
        self.guild_wildcard = t([any(e[0] == "wildcard" for e in c["effects"]) for c in guilds])


@dataclass
class EdificeState(State):
    """`State` plus the Edifices, one per Age."""

    edifices: torch.Tensor  # [T, 3] ids
    pawns_left: torch.Tensor  # [T, 3]
    pawns: torch.Tensor  # [T, N, 3] held, per Age
    joined: torch.Tensor  # [T, N, 3] bool: paid to take part, once per Age
    debts: torch.Tensor  # [T, N, 3]
    pick: torch.Tensor  # [T, N] PICK_*


@dataclass
class EdificeDerived(Derived):
    conditional: torch.Tensor  # [T, N, 3] the counted points of one pawn's reward, per Age
    worth: torch.Tensor  # [T, N, 3] points one pawn's reward adds now, were its Edifice to stand


class EdificeEngine(Engine):
    """`Engine` for Edifice tables; see the module docstring."""

    c: EdificeContent
    WILDCARDS_MAX = 3  # a Scientists Guild copied beside the two of the base game

    def __init__(self, content: EdificeContent, players: int, sides: str = "day", mode: str = "eager"):
        super().__init__(content, players, sides, mode)
        self.debt_points = torch.tensor(DEBT_POINTS, device=self.device)
        self.token_points = torch.tensor(TOKEN_POINTS, device=self.device)
        self.token_combos = torch.tensor(TOKEN_COMBOS, device=self.device)
        self.each_age = torch.eye(AGES, dtype=torch.int64, device=self.device)

    def setup(self, seeds):
        raise NotImplementedError("Edifice tables are dealt by Rust; use from_words")

    # -- Rust state words ------------------------------------------------------

    def from_words(self, words: torch.Tensor) -> EdificeState:
        n = self.players
        base_words = state_words(n)
        base = super().from_words(words[:, :base_words])
        w = words[:, base_words:].to(self.device, torch.int64)
        assert w.shape[1] == TABLE_WORDS + n * SEAT_WORDS, "words of an Edifice table"
        seats = w[:, TABLE_WORDS:].reshape(len(w), n, SEAT_WORDS)
        return EdificeState(
            **{f.name: getattr(base, f.name) for f in fields(base)},
            edifices=w[:, :AGES].clone(),
            pawns_left=w[:, AGES:TABLE_WORDS].clone(),
            pawns=seats[:, :, :AGES].clone(),
            joined=seats[:, :, AGES : 2 * AGES] != 0,
            debts=seats[:, :, 2 * AGES : 3 * AGES].clone(),
            pick=seats[:, :, 3 * AGES].clone(),
        )

    def to_words(self, state: EdificeState) -> torch.Tensor:
        s = state
        seats = torch.cat([s.pawns, s.joined.long(), s.debts, s.pick.unsqueeze(2)], 2).reshape(s.tables, -1)
        extra = torch.cat([s.edifices, s.pawns_left, seats], 1)
        return torch.cat([super().to_words(state), extra.to(torch.int32)], 1)

    # -- derived state ---------------------------------------------------------

    def derive(self, state: EdificeState) -> EdificeDerived:
        c = self.c
        d = super().derive(state)
        rewarded = self._rewarded(state)
        acc = d.acc + (rewarded.float() @ c.edifice_acc[state.edifices]).round().long()
        conditional, scored = self._scored(state, d)
        worth = (
            scored
            + (c.edifice_tokens[state.edifices] * self.token_points).sum(2).unsqueeze(1)
            + c.edifice_clears[state.edifices].unsqueeze(1) * state.defeats.unsqueeze(2)
        )
        # Tokens and cleared defeats are in the base score already.
        score = d.score + (rewarded * scored).sum(2) - (state.debts * self.debt_points).sum(2)
        return EdificeDerived(acc, d.name_built, d.chain_free, d.counts, d.around, d.complete, score, conditional, worth)

    def _rewarded(self, state: EdificeState) -> torch.Tensor:
        """The pawns [T, N, 3] whose Edifice stands: each brings its reward."""
        return state.pawns * (state.pawns_left == 0).unsqueeze(1)

    def _scored(self, state: EdificeState, d: Derived) -> tuple[torch.Tensor, torch.Tensor]:
        """The points one pawn's reward scores at the game's end, per Age
        [T, N, 3]: those of its counted effects, and all of them."""
        c, ids = self.c, state.edifices
        conditional = (d.around.float() @ c.edifice_points_per[ids].transpose(1, 2)).round().long()
        sets = d.counts[:, :, [BROWN, GREY]].min(2).values
        colors = (d.counts[:, :, :COLORS] > 0).sum(2)
        scored = conditional
        for per, count in ((c.edifice_sets, sets), (c.edifice_colors, colors), (c.edifice_copies, self._best_guild(state, d))):
            scored = scored + per[ids].unsqueeze(1) * count.unsqueeze(2)
        return conditional, scored

    def _best_guild(self, state: EdificeState, d: Derived) -> torch.Tensor:
        """The points [T, N] of each seat's best Purple card, 0 without one.
        A wildcard counts for what another one would add."""
        c, a = self.c, self.c.acc
        symbols, wildcards = d.acc[:, :, a["science"]], d.acc[:, :, a["wildcards"].start]
        wildcard = self._science(symbols, wildcards + 1) - self._science(symbols, wildcards)
        points = (d.around.float() @ c.card_points_per[c.guilds].float().T).round().long()
        points = points + c.card_vp_if_complete[c.guilds] * d.complete.unsqueeze(2) + c.guild_wildcard * wildcard.unsqueeze(2)
        return (points * (state.built[:, :, c.guilds] > 0)).max(2).values

    # -- legal actions ---------------------------------------------------------

    def _current(self, state: EdificeState) -> torch.Tensor:
        """The id [T] of the Age's Edifice."""
        return state.edifices.gather(1, state.age.unsqueeze(1)).squeeze(1)

    def _at_age(self, state: EdificeState, per_age: torch.Tensor) -> torch.Tensor:
        """`per_age` [T, N, 3] at each table's Age: [T, N]."""
        return per_age.gather(2, state.age.view(-1, 1, 1).expand(-1, per_age.shape[1], 1)).squeeze(2)

    def _stage_verbs(self, state: EdificeState, wonder_legal, stage_pay):
        masks, pay = super()._stage_verbs(state, wonder_legal, stage_pay)
        cost = self.c.edifice_cost[self._current(state)].unsqueeze(1)
        left = state.pawns_left.gather(1, state.age.unsqueeze(1))
        joins = (left > 0) & ~self._at_age(state, state.joined) & (stage_pay[:, :, 0] + cost <= state.coins)
        joined_pay = pay.clone()
        joined_pay[..., 0] += cost.unsqueeze(2)
        return masks + [mask & joins.unsqueeze(2) for mask in masks], torch.cat([pay, joined_pay], 2)

    def _stage_rows(self, state: EdificeState):
        rows = super()._stage_rows(state)
        return rows + [(verb + VERB_JOIN - VERB_WONDER, wonder) for verb, wonder in rows]

    def action_dynamic(self, state: EdificeState, d: EdificeDerived, legal: Legal) -> torch.Tensor:
        t, n = state.tables, state.players
        base = super().action_dynamic(state, d, legal).reshape(t, n, HAND_MAX, self.c.verbs, DYNAMIC)
        # The same whatever card goes under the stage.
        stages = self._stage_features(state, d).unsqueeze(2).expand(t, n, HAND_MAX, -1, ACTION_EXTRA)
        extra = torch.nn.functional.pad(stages, (0, 0, VERB_WONDER, 0))
        return torch.cat([base, extra], 4).reshape(t, n, self.c.slots, DYNAMIC + ACTION_EXTRA)

    def _stage_features(self, state: EdificeState, d: EdificeDerived) -> torch.Tensor:
        """The Edifice columns [T, N, stage verbs, 43] of building the next stage."""
        c = self.c
        t, n = state.tables, state.players
        stage = state.stages.clamp(max=STAGES_MAX)
        rows = self._stage_rows(state)
        pawns = torch.stack([c.stage_pawns[wonder, stage] for _, wonder in rows], 2)  # [T, N, verbs, 3]
        stands = (state.pawns_left == 0).view(t, 1, 1, AGES)
        certain = ((pawns > 0) & stands).any(3)
        edifice = self._current(state)
        left = state.pawns_left.gather(1, state.age.unsqueeze(1))  # [T, 1]
        last = left == 1
        held = self._at_age(state, state.pawns)
        # The last pawn pays the ones held before it too.
        taken = torch.where(last, 1 + held, 1).unsqueeze(2) * torch.nn.functional.one_hot(state.age, AGES).unsqueeze(1)
        joins = torch.tensor([verb >= VERB_JOIN for verb, _ in rows], device=self.device)
        pawns = pawns + taken.unsqueeze(2) * joins.view(1, 1, -1, 1)
        certain = certain | (last.unsqueeze(2) & joins)
        out = self._pawn_features(state, d, pawns, certain)
        f = torch.float32
        out[:, :, joins, JOINS] = 1.0
        out[:, :, joins, COST] = _ratio(c.edifice_cost[edifice], 5).view(t, 1, 1)
        out[:, :, joins, LAST] = last.to(f).unsqueeze(2)
        out[:, :, joins, PAWNS_LEFT] = _ratio(left, PAWN_COUNT[n]).unsqueeze(2)
        escaped = c.edifice_penalty[edifice].view(t, 1, 1, 3) * (held == 0).view(t, n, 1, 1)
        out[..., ESCAPED] = escaped * joins.view(1, 1, -1, 1)
        return out

    def _pawn_features(self, state: EdificeState, d: EdificeDerived, pawns: torch.Tensor, certain: torch.Tensor) -> torch.Tensor:
        """Action blocks [T, N, K, 43] with what the pawns `pawns` [T, N, K, 3]
        bring; `certain` [T, N, K] where an Edifice of theirs stands or will."""
        f = torch.float32
        taken = pawns.to(f)
        gain = taken @ self.c.edifice_gain[state.edifices].unsqueeze(1)  # [T, N, K, 25]
        gain[..., COL_VP_CONDITIONAL - GAIN_AT.start] += (taken @ d.conditional.to(f).unsqueeze(3)).squeeze(3)
        points = taken @ d.worth.to(f).unsqueeze(3)
        out = torch.zeros((*pawns.shape[:3], ACTION_EXTRA), dtype=f, device=self.device)
        out[..., PAWNS : PAWNS + AGES] = taken
        out[..., CERTAIN] = certain.to(f)
        out[..., REWARD] = _ratio(torch.cat([gain, points], 3), self.c.gain_divisors)
        return out

    # -- picks -----------------------------------------------------------------

    def _pick_tables(self, state: EdificeState, phase: int) -> torch.Tensor:
        return ((state.phase == phase) & ~state.retired).nonzero().squeeze(1)

    def _removable(self, state: EdificeState) -> torch.Tensor:
        """The built cards the Age's Edifice may take [T, N, removable_max],
        in id order, then ids past the last card."""
        c = self.c
        color = c.edifice_takes_color[self._current(state)]
        takes = (c.card_color == color.unsqueeze(1)).unsqueeze(1) & (state.built > 0)
        ids = torch.arange(c.num_cards, device=self.device)
        return torch.where(takes, ids, c.num_cards).topk(c.removable_max, 2, largest=False, sorted=True).values

    def special_rows(self, state: EdificeState, d: EdificeDerived, legal: Legal):
        blocks = [
            (rows, torch.nn.functional.pad(features, (0, ACTION_EXTRA)), ids, mask)
            for rows, features, ids, mask in super().special_rows(state, d, legal)
        ]
        for phase in (PHASE_CHOICE, PHASE_PENALTY):
            tables = self._pick_tables(state, phase)
            if len(tables):
                features, ids, mask = self._pick_rows(state.select(tables), _select(d, tables))
                seats = tables.unsqueeze(1) * state.players + self.seat_ids
                blocks.append((seats.flatten(), features.flatten(0, 1), ids.flatten(0, 1), mask.flatten(0, 1)))
        return blocks

    def _pick_rows(self, state: EdificeState, d: EdificeDerived):
        """Features [T, N, columns, F], ids and mask of tables where seats pick."""
        c = self.c
        t, n = state.tables, state.players
        width = max(AGES, len(TOKEN_COMBOS), c.removable_max)
        features = torch.zeros((t, n, width, ACTION_FEATURES + ACTION_EXTRA), dtype=torch.float32, device=self.device)
        ids = torch.zeros((t, n, width), dtype=torch.int64, device=self.device)
        mask = torch.zeros((t, n, width), dtype=torch.bool, device=self.device)
        base, extra = features[..., :ACTION_FEATURES], features[..., ACTION_FEATURES:]

        ages = (state.pick == PICK_AGE).unsqueeze(2)
        stands = (state.pawns_left == 0).unsqueeze(1).expand(t, n, AGES)
        extra[:, :, :AGES] = self._pawn_features(state, d, self.each_age.expand(t, n, AGES, AGES), stands) * ages.unsqueeze(3)
        extra[:, :, :AGES, PICKS] = ages.float()
        ids[:, :, :AGES] = c.pick_id * ages
        mask[:, :, :AGES] = ages

        # A card given back shows as the card built, its gains negated.
        card = self._removable(state)
        gives = (card < c.num_cards) & (state.pick == PICK_CARD).unsqueeze(2)
        card = torch.where(gives, card, 0)
        tables = torch.arange(t, device=self.device).repeat_interleave(n)
        shown = self.card_features(d, tables, self.seat_ids.repeat(t), card.flatten(0, 1)).reshape(t, n, c.removable_max, ACTION_FEATURES)
        shown[..., GAIN_AT] = -shown[..., GAIN_AT]
        shown[..., : 4 + COLORS] = 0.0  # neither a kind of play nor a colour gained
        here = gives.unsqueeze(3)
        base[:, :, : c.removable_max] = torch.where(here, shown, base[:, :, : c.removable_max])
        extra[:, :, : c.removable_max, PICKS + 1] = gives.float()
        ids[:, :, : c.removable_max] += (c.first_removed_id + card) * gives
        mask[:, :, : c.removable_max] |= gives

        combos = len(TOKEN_COMBOS)
        pays = (self.token_combos <= state.tokens.unsqueeze(2)).all(3) & (state.pick == PICK_TOKENS).unsqueeze(2)
        extra[:, :, :combos, PICKS + 2] = pays.float()
        extra[:, :, :combos, TOKENS_LOST] = self.token_combos * pays.unsqueeze(3).float()
        ids[:, :, :combos] += c.pick_id * pays
        mask[:, :, :combos] |= pays
        return features, ids, mask

    # -- features ------------------------------------------------------------

    def observe(self, state: EdificeState, d: EdificeDerived) -> torch.Tensor:
        """The base observation with `schema_edifice`'s block after it."""
        c = self.c
        t, n = state.tables, state.players
        f = torch.float32
        base = super().observe(state, d)
        stands = state.pawns_left == 0
        edifice = self._current(state)
        in_play = torch.zeros((t, EDIFICES), dtype=f, device=self.device).scatter_(1, state.edifices, 1.0)
        price = torch.cat([_ratio(c.edifice_cost[edifice], 5).unsqueeze(1), c.edifice_penalty[edifice], _ratio(self.debt_points[state.age], 5).unsqueeze(1)], 1)
        table = torch.cat([in_play, _ratio(state.pawns_left, PAWN_COUNT[n]), stands.to(f), price], 1)
        spared = stands.gather(1, state.age.unsqueeze(1)) | (self._at_age(state, state.pawns) > 0)
        mine = torch.stack([~spared, self._can_pay(state, d), *(state.pick == kind for kind in (PICK_AGE, PICK_CARD, PICK_TOKENS))], 2)
        seat = torch.cat([state.pawns.to(f), state.joined.to(f), state.debts.to(f), _ratio(state.tokens, 2)], 2)
        seats = seat[:, self.seat_order].reshape(t, n, n * SEAT_COLUMNS)
        pad = torch.zeros((t, n, (7 - n) * SEAT_COLUMNS), dtype=f, device=self.device)
        out = torch.cat([base, table.unsqueeze(1).expand(t, n, -1), mine.to(f), seats, pad], 2)
        assert out.shape[2] == base.shape[2] + OBSERVATION
        return out

    def _can_pay(self, state: EdificeState, d: Derived) -> torch.Tensor:
        """[T, N] bool: the seat can pay the penalty of the Age's Edifice in full."""
        c = self.c
        edifice = self._current(state).unsqueeze(1)
        color = c.edifice_takes_color[edifice]
        held = d.counts.gather(2, color.clamp(min=0).expand(-1, state.players).unsqueeze(2)).squeeze(2)
        return (
            (state.coins >= c.edifice_takes_coins[edifice])
            & ((color < 0) | (held > 0))
            & (state.tokens.sum(2) >= c.edifice_takes_tokens[edifice])
        )

    # -- step ----------------------------------------------------------------

    def step(self, state: EdificeState, d: EdificeDerived, legal: Legal, choice: torch.Tensor):
        # Cut out before the card step, which may bring other tables to a pick.
        cuts = []
        for phase in (PHASE_CHOICE, PHASE_PENALTY):
            tables = self._pick_tables(state, phase)
            if len(tables):
                cuts.append((phase, tables, state.select(tables)))
        results = super().step(state, d, legal, choice)
        for phase, tables, cut in cuts:
            for whole, part in zip(results, self._pick_step(cut, choice[tables], phase)):
                whole[tables] = part
            state.assign(tables, cut)
        return results

    def _pick_step(self, state: EdificeState, choice: torch.Tensor, phase: int):
        """Apply the picks [T, N] of tables all in `phase` and play on."""
        acting = choice >= 0
        assert bool((acting == (state.pick != PICK_NONE)).all()), "every seat that owes a pick makes it"
        column = choice.clamp(min=0)
        if phase == PHASE_CHOICE:
            pawns = self.each_age[column.clamp(max=AGES - 1)] * acting.unsqueeze(2)
            state.coins = state.coins + self._take(state, pawns, None)
        else:
            given = acting & (state.pick == PICK_CARD)
            card = self._removable(state).gather(2, column.clamp(max=self.c.removable_max - 1).unsqueeze(2)).squeeze(2)
            card = torch.where(given, card, 0)
            state.built = state.built.scatter_add(2, card.unsqueeze(2), -given.unsqueeze(2).float())
            state.pile, state.pile_len = _append(state.pile, state.pile_len, card, given)
            lost = acting & (state.pick == PICK_TOKENS)
            state.tokens = state.tokens - self.token_combos[column.clamp(max=len(TOKEN_COMBOS) - 1)] * lost.unsqueeze(2)
        state.pick = torch.zeros_like(state.pick)
        post = self.derive(state)
        everyone = torch.ones_like(state.retired)
        if phase == PHASE_CHOICE:
            return self._after_step(state, post, everyone)
        return self._finish_age(state, post, everyone)

    def _stage_pawns(self, state: EdificeState, verb: torch.Tensor, old_stage: torch.Tensor):
        c = self.c
        built = verb >= VERB_WONDER
        pawns = c.stage_pawns[state.wonder, old_stage] * built.unsqueeze(2)
        state.pick = torch.where(built & c.stage_picks[state.wonder, old_stage], PICK_AGE, state.pick)
        return self._take(state, pawns, verb >= VERB_JOIN)

    def _take(self, state: EdificeState, pawns: torch.Tensor, joins: torch.Tensor | None) -> torch.Tensor:
        """Give each seat the pawns `pawns` [T, N, 3] from the box and, where
        `joins` [T, N], one of the Age's Edifice, which stands once its last
        is gone. Returns the coins [T, N] of the rewards this brings; the
        victory tokens and cleared defeats land in `state`."""
        c = self.c
        before = self._rewarded(state)
        if joins is not None:
            joined = joins.unsqueeze(2) & (state.age.unsqueeze(1) == torch.arange(AGES, device=self.device)).unsqueeze(1)
            pawns = pawns + joined
            state.joined = state.joined | joined
            # More may join at once than pawns are left: the rest come from the box.
            state.pawns_left = (state.pawns_left - joined.sum(1)).clamp(min=0)
        state.pawns = state.pawns + pawns
        rewards = self._rewarded(state) - before  # [T, N, 3] pawns paid now
        ids = state.edifices
        state.tokens = state.tokens + (rewards.unsqueeze(3) * c.edifice_tokens[ids].unsqueeze(1)).sum(2)
        cleared = (rewards * c.edifice_clears[ids].unsqueeze(1)).sum(2) > 0
        state.defeats = torch.where(cleared, 0, state.defeats)
        return (rewards * c.edifice_coins[ids].unsqueeze(1)).sum(2)

    def _after_step(self, state: EdificeState, post: EdificeDerived, stepped: torch.Tensor):
        """A pawn whose Age its owner picks comes first."""
        picking = stepped & (state.pick != PICK_NONE).any(1)
        state.phase = torch.where(picking, PHASE_CHOICE, state.phase)
        return super()._after_step(state, post, stepped & ~picking)

    def _penalties(self, state: EdificeState, age_end: torch.Tensor) -> torch.Tensor:
        """An unfinished Edifice takes from every seat without a pawn of it:
        coins at once, a card or tokens by a pick, and a seat that cannot pay
        in full gets a debt instead."""
        c = self.c
        edifice = self._current(state)
        stands = state.pawns_left.gather(1, state.age.unsqueeze(1)) == 0
        faces = age_end.unsqueeze(1) & ~stands & (self._at_age(state, state.pawns) == 0)
        color = c.edifice_takes_color[edifice].unsqueeze(1)
        held = ((c.card_color == color).unsqueeze(1) & (state.built > 0)).any(2)
        able = (
            (state.coins >= c.edifice_takes_coins[edifice].unsqueeze(1))
            & ((color < 0) | held)
            & (state.tokens.sum(2) >= c.edifice_takes_tokens[edifice].unsqueeze(1))
        )
        debt = (faces & ~able).unsqueeze(2) & (state.age.unsqueeze(1) == torch.arange(AGES, device=self.device)).unsqueeze(1)
        state.debts = state.debts + debt
        pays = faces & able
        state.coins = state.coins - c.edifice_takes_coins[edifice].unsqueeze(1) * pays
        kind = torch.where(color >= 0, PICK_CARD, torch.where(c.edifice_takes_tokens[edifice].unsqueeze(1) > 0, PICK_TOKENS, PICK_NONE))
        state.pick = torch.where(pays, kind, state.pick)
        picking = (state.pick != PICK_NONE).any(1) & age_end
        state.phase = torch.where(picking, PHASE_PENALTY, state.phase)
        return age_end & ~picking


def _select(record, index: torch.Tensor):
    """A dataclass of per-table tensors at the tables `index`."""
    return type(record)(**{f.name: getattr(record, f.name)[index] for f in fields(record)})
