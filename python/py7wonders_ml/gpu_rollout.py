"""Search rollouts on the GPU: a persona network plays every seat of every
table to the end, with the engine (`gpu_engine`) and the network on one device.

The network is an `ActionScoringNet` without hand inputs (y5-heavy-forks,
pf2-a-e120, ...). It scores the engine's dense slots per seat, the illegal
ones masked, so a step has fixed shapes and needs no ragged packing. A
discard build scores its pile positions instead (`Engine.special_rows`). Greedy play takes the
first best slot, which is the first best action in `VecEnv`'s order, as
`trainer.greedy_act` does.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

import py7wonders

from .action_net import ActionScoringNet
from .gpu_edifice import EdificeContent, EdificeEngine
from .gpu_engine import (
    ACTION_FEATURES,
    COL_COINS,
    COL_PAYMENT,
    COL_VP_CONDITIONAL,
    PHASE_OVER,
    PILE_MAX,
    STAGES_MAX,
    VERB_DISCARD,
    VERB_WONDER,
    Content,
    Engine,
    Legal,
    State,
    takes_second,
)
from .gpu_leaders import LeadersContent, LeadersEngine

STEPS_MAX = 64  # a base game takes 18-24 steps from the start, Leaders up to ~35, Edifice up to 9 more to pick; the bound only guards a stall
# Legal (seat, slot) pairs scored per network pass. A 32768-table batch has
# about 2M; scored at once, each [pairs, hidden] float32 tensor took 1 GiB and
# a process peaked near 10 GB, which the caching allocator then keeps, so a
# few search arenas sharing one GPU ran it out of memory. Blocks of 2^18
# keep a pass's tensors near 128 MiB each, still large enough to fill the GPU.
# Blocking changes only how BLAS splits the rows, which can move a logit's
# last bits (by about 2e-6 at most on the CPU), never which move is best.
PAIRS_MAX = 1 << 18
# The share of a CUDA device a search arena or labelling run may hold
# (`share_device`). They share molab's 96 GB GPU with each other and a PPO
# run, four at once. A round of 32768 tables peaks at a few GB, and at just
# over 14 GB with a 512-wide root network (nw-x512-47); past this share
# something is wrong, and failing here beats running the others out of memory.
GPU_MEMORY_SHARE_MAX = 0.22


class GreedyPolicy:
    """`ActionScoringNet`'s greedy move on dense slots, inference only.

    The same function as `action_net.flat_heads`, laid out for padded rows:
    the card embedding goes through the action encoder's first layer as a
    [vocab, H] table, and the scorer's first layer runs as three blocks, so
    the state block is computed once per seat, not once per slot.

    `dtype` applies to the per-slot layers, nearly all the work. The state
    encoder (once per seat) and the last scorer layer stay float32: logits
    rounded to bfloat16 tie often, and argmax would break the ties by slot.
    """

    def __init__(self, model: ActionScoringNet, content: Content, dtype: torch.dtype = torch.float32, extra: np.ndarray | None = None):
        """`extra` is a persona's constant observation columns
        (`Persona.extra_columns`); being the same for every seat, they fold
        into the state encoder's first bias. Columns left off read as zero,
        as in `action_net._encode_state`."""
        assert type(model) is ActionScoringNet, "GreedyPolicy reads ActionScoringNet weights"
        config = model.config
        plain = config["obs_size"]
        extra_width = model.state_encoder[0][0].in_features - plain
        columns = np.zeros(0, np.float32) if extra is None else np.asarray(extra, np.float32)
        assert len(columns) <= extra_width, "more extra columns than this network reads"
        assert model.memory_encoder is None, "GreedyPolicy reads no hands"
        self.dtype = dtype
        self.width = config["action_size"]
        with torch.no_grad():
            first = model.action_encoder[0][0]
            weight_features, weight_cards = first.weight[:, : self.width], first.weight[:, self.width :]
            self.card_table = torch.addmm(first.bias, model.card_embedding.weight, weight_cards.T).to(dtype)
            self.weight_features = weight_features.T.contiguous().to(dtype)
            self.action_rest = _layers(model.action_encoder[0][1:], dtype)
            self.state_layers = _layers(model.state_encoder[0], torch.float32)
            if extra_width:
                weight, bias = self.state_layers[0]  # weight [in, H]
                folded = torch.from_numpy(columns).to(weight.device) @ weight[plain : plain + len(columns)]
                self.state_layers[0] = (weight[:plain].contiguous(), bias + folded)
            scorer_first = model.scorer[0]
            hidden = config["hidden"]
            w_h, w_a, w_ha = scorer_first.weight.split(hidden, dim=1)
            self.scorer_bias = scorer_first.bias.float()
            self.w_h = w_h.T.contiguous().float()
            self.w_a, self.w_ha = (w.T.contiguous().to(dtype) for w in (w_a, w_ha))
            self.scorer_rest = _layers(model.scorer[1:], torch.float32)
            self._fold(content)

    def _fold(self, content: Content) -> None:
        """Fold the action encoder's first layer over the static features.

        A drafting action's features are its card and verb's static row, the
        stage's row for a Wonder stage, and the columns that depend on the
        table (`Engine.action_dynamic`): 8, then an expansion's own. The first
        layer is linear, so it is a table lookup per (card, verb) and per
        (Wonder, stage) plus a small product, and no feature tensor is built.
        """
        dynamic = [COL_VP_CONDITIONAL, COL_COINS, *range(COL_PAYMENT, COL_PAYMENT + 6)]
        assert COL_PAYMENT + 6 <= self.width, "payment columns close the card features"
        assert content.ACTION_EXTRA in (0, self.width - ACTION_FEATURES), "the network reads this game's own columns"
        # A Leaders network's columns past these are zero for cards.
        weight, weight_extra = self.weight_features.float().split([ACTION_FEATURES, self.width - ACTION_FEATURES])
        static = content.act_static.clone()  # [cards, verbs, 46]
        stages = content.stage_feat.clone()  # [board rows, stages, 46]
        self.verbs, self.slots, self.stage_second = content.verbs, content.slots, content.stage_second
        # These columns are overwritten per table, never added to.
        static[:, 1:, dynamic] = 0.0
        stages[..., dynamic] = 0.0
        assert bool((static[:, VERB_DISCARD, dynamic] == 0).all()), "discards have no dynamic columns"
        weight = weight.to(static.device)
        card_table = self.card_table.float().to(static.device)
        # Ids are card + 1; the vocabulary also covers expansion cards.
        assert card_table.shape[0] > content.num_cards, "the vocabulary covers the base cards"
        self.slot_table = (card_table[1 : 1 + content.num_cards].unsqueeze(1) + static @ weight).to(self.dtype)
        self.stage_table = (stages @ weight).to(self.dtype)
        self.weight_dynamic = torch.cat([weight[dynamic], weight_extra[: content.ACTION_EXTRA].to(weight.device)]).to(self.dtype)

    def state(self, obs: torch.Tensor) -> torch.Tensor:
        """The state encoding [B, H] (float32) of observations [B, D]."""
        return _run(self.state_layers, obs.float()).relu_()

    def logits(self, h: torch.Tensor, features: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Logits [B, S] for states [B, H], features [B, S, F] and card ids [B, S]."""
        b, s, _ = features.shape
        a = torch.addmm(
            self.card_table[ids.reshape(-1)],
            features.reshape(b * s, -1)[:, : self.width].to(self.dtype),
            self.weight_features,
        )
        a = _run(self.action_rest, a).relu_().reshape(b, s, -1)
        state_part = torch.addmm(self.scorer_bias, h, self.w_h).to(self.dtype)
        z = state_part.unsqueeze(1) + a @ self.w_a
        z = z + (h.to(self.dtype).unsqueeze(1) * a) @ self.w_ha
        return _run(self.scorer_rest, z.reshape(b * s, -1).float()).reshape(b, s)

    def act_draft(self, h: torch.Tensor, state: State, legal: Legal, dynamic: torch.Tensor) -> torch.Tensor:
        """The first best legal drafting slot per seat [T * N]; -1 for none."""
        logits = self.draft_logits(h, state, legal, dynamic)
        return torch.where(legal.mask.reshape(len(logits), self.slots).any(1), logits.argmax(1), -1)

    def draft_logits(self, h: torch.Tensor, state: State, legal: Legal, dynamic: torch.Tensor, seats: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [T * N, slots] of the legal drafting slots, -inf elsewhere
        and at seats outside the mask `seats` [T * N] when given.

        Only legal slots are scored: about half of them, and the costly
        part of the network runs per slot, `PAIRS_MAX` pairs at a time.
        Costs one host sync (`nonzero`).
        """
        b = state.tables * state.players
        mask = legal.mask.reshape(b, self.slots)
        if seats is not None:
            mask = mask & seats.unsqueeze(1)
        rows, slots = mask.nonzero(as_tuple=True)
        state_part = torch.addmm(self.scorer_bias, h, self.w_h).to(self.dtype)
        logits = torch.full((b, self.slots), -torch.inf, dtype=torch.float32, device=h.device)
        for start in range(0, len(rows), PAIRS_MAX):
            row, slot = rows[start : start + PAIRS_MAX], slots[start : start + PAIRS_MAX]
            logits[row, slot] = self._pair_logits(h, state_part, state, dynamic, row, slot)
        return logits

    def _pair_logits(
        self, h: torch.Tensor, state_part: torch.Tensor, state: State, dynamic: torch.Tensor, row: torch.Tensor, slot: torch.Tensor
    ) -> torch.Tensor:
        """`draft_logits` for one block of (seat `row`, slot `slot`) pairs [P]."""
        b = state.tables * state.players
        verb = slot % self.verbs
        card = state.hand.reshape(b, -1)[row, slot // self.verbs]
        stage = state.stages.clamp(max=STAGES_MAX).reshape(b)[row]
        wonder = state.wonder.reshape(b)[row]
        if self.verbs > VERB_WONDER + 1:  # some boards here have a stage with two effects
            wonder = torch.where(takes_second(verb), self.stage_second[wonder, stage], wonder)
        a = torch.addmm(self.slot_table[card, verb], dynamic.reshape(b, self.slots, -1)[row, slot].to(self.dtype), self.weight_dynamic)
        a = torch.where((verb >= VERB_WONDER).unsqueeze(1), a + self.stage_table[wonder, stage], a)
        a = _run(self.action_rest, a).relu_()
        z = torch.addmm(state_part[row], a, self.w_a)
        z = torch.addmm(z, h.to(self.dtype)[row] * a, self.w_ha)
        return _run(self.scorer_rest, z.float()).squeeze(1)

    def act(self, h: torch.Tensor, features: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The first best legal slot per row [B]; -1 where no slot is legal."""
        logits = self.logits(h, features, ids).float().masked_fill(~mask, -torch.inf)
        return torch.where(mask.any(1), logits.argmax(1), -1)

    def choose(self, engine: Engine, state: State, d, legal: Legal) -> torch.Tensor:
        """`play_out`'s move per seat [T, N]: this network in every seat."""
        return choose(engine, state, d, legal, self)


class MixedPolicy:
    """Personas sharing one batch, as `trainer.rollout_values` seats them:
    seat (t, s) plays persona `who[t, s]`. A persona's logits are its
    networks' logits summed at their weights (`personas.Persona`: its
    network at 1, its anchor at the anchor weight); it plays their first
    best move at temperature 0, else draws one from softmax(logits / T) by
    Gumbel-max with `generator`. Each network scores only the seats of the
    personas that use it, so a mix costs what its seats ask for.

    With `bury` (an index into `policies`), sampled persona seats keep their
    own odds of discarding, staging and building, but which card a discard
    or a stage buries is drawn from that network's softmax among the moves
    of that kind: people models never learn it, since BGA hides the card.
    """

    def __init__(
        self,
        policies: list[GreedyPolicy],
        weights: torch.Tensor,
        temperature: torch.Tensor,
        who: torch.Tensor,
        generator: torch.Generator,
        bury: int | None = None,
    ):
        assert weights.shape == (len(temperature), len(policies)), "one weight per (persona, network)"
        assert bool((weights >= 0).all()), "networks add to a persona's logits"
        assert bool((weights > 0).any(1).all()), "every persona plays some network"
        assert bool((temperature >= 0).all()), "a temperature is not negative"
        assert bool(((0 <= who) & (who < len(temperature))).all()), "every seat plays a persona"
        self.policies = policies
        self.weights = weights
        self.temperature = temperature
        self.who = who
        self.generator = generator
        assert bury is None or 0 <= bury < len(policies), "the bury network is one of the policies"
        self.bury = bury

    def choose(self, engine: Engine, state: State, d, legal: Legal) -> torch.Tensor:
        """`play_out`'s move per seat [T, N]: a slot while drafting, the
        builder's pile position in a discard build, -1 for a seat that sits out."""
        t, n = state.tables, state.players
        b = t * n
        persona = self.who.reshape(b)
        weight = self.weights[persona]  # [T * N, networks]
        obs = engine.observe(state, d).reshape(b, -1)
        dynamic = engine.action_dynamic(state, d, legal)
        states = [policy.state(obs) for policy in self.policies]
        logits = torch.zeros((b, engine.c.slots), dtype=torch.float32, device=obs.device)
        for k, policy in enumerate(self.policies):
            uses = weight[:, k] > 0
            # A seat whose persona skips this network adds nothing (its weight is 0, its logits -inf).
            logits += torch.where(uses.unsqueeze(1), weight[:, k, None] * policy.draft_logits(states[k], state, legal, dynamic, uses), 0.0)
        mask = legal.mask.reshape(b, engine.c.slots)
        if self.bury is not None:
            logits = self.buried(logits, mask, persona, states[self.bury], state, legal, dynamic)
        choice = self.pick(logits, mask, persona).reshape(t, n)
        for rows, features, ids, special in engine.special_rows(state, d, legal):
            special_logits = torch.zeros(special.shape, dtype=torch.float32, device=obs.device)
            for k, policy in enumerate(self.policies):
                w = weight[rows, k, None]
                special_logits += torch.where(w > 0, w * policy.logits(states[k][rows], features, ids).float(), 0.0)
            choice[rows // n, rows % n] = self.pick(special_logits, special, persona[rows])
        return choice

    def buried(self, logits, mask, persona, h, state: State, legal: Legal, dynamic) -> torch.Tensor:
        """`logits` [B, S] with each sampled persona seat's discards and
        stages re-weighted: P(kind) from its own softmax, the card within the
        kind from the bury network's. Scaled by the seat's temperature, so
        `pick` draws exactly that distribution."""
        temperature = self.temperature[persona]
        seats = (persona > 0) & (temperature > 0)  # persona 0 is the root, greedy
        if not bool(seats.any()):
            return logits
        scale = temperature.clamp_min(1e-6).unsqueeze(1)
        own = torch.log_softmax((logits / scale).masked_fill(~mask, -torch.inf), 1)
        other = self.policies[self.bury].draft_logits(h, state, legal, dynamic, seats).float()
        verbs = self.policies[self.bury].verbs
        verb = torch.arange(logits.shape[1], device=logits.device) % verbs
        # A stage is one kind of move whichever of its effects it takes, and another when it joins an Edifice.
        verb = torch.where(takes_second(verb), verb - 1, verb)
        mixed = own
        for kind in (VERB_DISCARD, *range(VERB_WONDER, verbs, 2)):
            inside = mask & (verb == kind)
            # A row with no move of this kind selects nothing here, so its NaNs never land.
            share = torch.logsumexp(own.masked_fill(~inside, -torch.inf), 1, keepdim=True)
            within = torch.log_softmax(other.masked_fill(~inside, -torch.inf), 1)
            mixed = torch.where(inside, share + within, mixed)
        return torch.where(seats.unsqueeze(1), mixed * scale, logits)

    def pick(self, logits: torch.Tensor, mask: torch.Tensor, persona: torch.Tensor) -> torch.Tensor:
        """A legal slot per row of `logits` [B, S] for row `i`'s persona; -1 where none is legal."""
        temperature = self.temperature[persona].unsqueeze(1)
        gumbel = -torch.empty_like(logits).exponential_(generator=self.generator).log()
        scores = torch.where(temperature > 0, logits / temperature + gumbel, logits).masked_fill(~mask, -torch.inf)
        return torch.where(mask.any(1), scores.argmax(1), -1)


def _layers(sequence: nn.Sequential, dtype) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Linear layers as (weight^T, bias) in `dtype`; None for a ReLU."""
    out = []
    for layer in sequence:
        if isinstance(layer, nn.ReLU):
            out.append(None)
        else:
            assert isinstance(layer, nn.Linear), f"unexpected layer {layer}"
            out.append((layer.weight.T.contiguous().to(dtype), layer.bias.to(dtype)))
    return out


def _run(layers, x: torch.Tensor) -> torch.Tensor:
    for layer in layers:
        x = x.relu_() if layer is None else torch.addmm(layer[1], x, layer[0])
    return x


@dataclass
class Rollout:
    rank_score: torch.Tensor  # [T, N] float32, each seat's final rank score
    points: torch.Tensor  # [T, N] float32, each seat's final points
    decisions: int  # seat decisions played (acting seats summed over steps)
    steps: int


def play_out(engine: Engine, state: State, policy: GreedyPolicy | MixedPolicy, forced: torch.Tensor | None = None) -> Rollout:
    """Play every table of `state` to the end with `policy` in every seat.

    `forced` [T, N] (slot or pile position, -1 = the network decides) fixes
    the first step's moves, as a search plays its candidate at the root.
    Tables already over keep their zero result; retired ones sit out.
    """
    t, n = state.tables, state.players
    dev = engine.device
    rank_score = torch.zeros((t, n), dtype=torch.float32, device=dev)
    points = torch.zeros((t, n), dtype=torch.float32, device=dev)
    pending = (state.phase != PHASE_OVER) & ~state.retired
    decisions = torch.zeros((), dtype=torch.int64, device=dev)
    for step in range(STEPS_MAX):
        if not bool(pending.any()):
            return Rollout(rank_score, points, int(decisions), step)
        d = engine.derive(state)
        legal = engine.legal(state, d)
        choice = policy.choose(engine, state, d, legal)
        if step == 0 and forced is not None:
            choice = torch.where(forced >= 0, forced, choice)
        decisions += (choice >= 0).sum()
        done, rank, scores = engine.step(state, d, legal, choice)
        rank_score = torch.where(done.unsqueeze(1), rank, rank_score)
        points = torch.where(done.unsqueeze(1), scores.float(), points)
        pending &= ~done
    raise AssertionError(f"rollouts did not finish in {STEPS_MAX} steps")


def choose(engine: Engine, state: State, d, legal, policy: GreedyPolicy) -> torch.Tensor:
    """`policy`'s move per seat [T, N]: a slot while drafting, the builder's
    pile position in a discard build, -1 for a seat that sits out."""
    t, n = state.tables, state.players
    obs = engine.observe(state, d)
    h = policy.state(obs.reshape(t * n, -1))
    choice = policy.act_draft(h, state, legal, engine.action_dynamic(state, d, legal)).reshape(t, n)
    for rows, features, ids, special in engine.special_rows(state, d, legal):
        choice[rows // n, rows % n] = policy.act(h[rows], features, ids, special)
    return choice


# -- search backend ------------------------------------------------------------

class Expansions(NamedTuple):
    """What a table plays beside the base game."""

    leaders: bool = False
    additional_wonders: bool = False
    edifice: bool = False

    @classmethod
    def of(cls, venv: py7wonders.VecEnv) -> Expansions:
        return cls(venv.leaders, venv.additional_wonders, venv.edifice)


# Card content per device and expansions, engines per those and the player
# count, and policies per network, its extra columns and the expansions, built
# on first use.
_CONTENTS: dict[tuple[str, Expansions], Content] = {}
_ENGINES: dict[tuple[str, int, Expansions], Engine] = {}
_POLICIES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def rollout_values(
    model: ActionScoringNet,
    branches: list[py7wonders.VecEnv],
    seats: np.ndarray,
    forced: np.ndarray,
    counts: np.ndarray,
    personas: list | None = None,
    continuation: np.ndarray | None = None,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
    own: ActionScoringNet | None = None,
    bury: ActionScoringNet | None = None,
    soft: float = 0.0,
) -> np.ndarray:
    """`trainer.rollout_values` for network rollouts played to the end, on
    the network's device. The branches' tables play as one batch, in order:
    table `i`'s root seat `seats[i]` plays its move `forced[i]` of
    `counts[i]` (in `VecEnv`'s action order), then `model` plays it
    greedily. The other seats play `model` greedily, or sample it at
    `temperature`, or play `personas` (`personas.Persona`s), seat `s` of
    table `i` persona `continuation[i, s]`. `own`, when given, plays the
    roots' later moves greedily in place of `model`. Sampling draws its
    seed from `rng`. `bury` picks the cards persona seats bury
    (`MixedPolicy`). With `soft` > 0 a root's value is its soft pairwise
    score (`soft_score`) in place of its rank score. Returns the roots'
    values [tables]."""
    return rollout_results(model, branches, seats, forced, counts, personas, continuation, temperature, rng, own, bury=bury, soft=soft)[0]


def rollout_results(
    model: ActionScoringNet,
    branches: list[py7wonders.VecEnv],
    seats: np.ndarray,
    forced: np.ndarray,
    counts: np.ndarray,
    personas: list | None = None,
    continuation: np.ndarray | None = None,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
    own: ActionScoringNet | None = None,
    roots_persona: bool = False,
    bury: ActionScoringNet | None = None,
    soft: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """`rollout_values` with the roots' final points as well: (rank scores,
    points) [tables]. With `roots_persona` the roots play on as their
    `continuation` persona does (a person going on playing, `real_regret`'s
    people continuation) in place of `model` greedy."""
    assert not roots_persona or personas is not None, "roots play a persona only among personas"
    assert not roots_persona or own is None, "roots play either their persona or own"
    assert bury is None or personas is not None, "the bury network picks persona seats' buried cards"
    assert soft >= 0, "a soft score's noise is not negative"
    players = branches[0].players
    expansions = Expansions.of(branches[0])
    assert all(branch.players == players for branch in branches), "one batch has one player count"
    assert all(Expansions.of(branch) == expansions for branch in branches), "one batch plays one game"
    # concatenate copies, so torch gets a writable array.
    words = np.concatenate([np.frombuffer(branch.export_states(), np.int32).reshape(branch.num_envs, -1) for branch in branches])
    assert len(words) == len(seats), "one root seat per table"
    device = next(model.parameters()).device
    engine = _engine(device, players, expansions)
    with torch.no_grad():
        state = engine.from_words(torch.from_numpy(words))
        roots = torch.as_tensor(seats, dtype=torch.int64, device=device)
        choice = forced_choices(engine, state, roots, torch.as_tensor(forced, device=device), torch.as_tensor(counts, device=device))
        if personas is None and temperature == 0 and own is None:
            policy = _policy(model, None, expansions)
        else:
            assert rng is not None, "sampled seats draw their seed from a generator"
            policy = mixed_policy(model, personas, continuation, temperature, roots, players, int(rng.integers(2**62)), own, roots_persona, bury, expansions)
        # Read before play_out moves the state on.
        turns_left = (2 - state.age) * 6 + (7 - state.turn).clamp_min(1)
        result = play_out(engine, state, policy, choice)
        at = torch.arange(state.tables, device=device)
        if soft > 0:
            value = soft_score(result.points, roots, soft * turns_left.double().sqrt()).cpu().numpy()
        else:
            value = result.rank_score[at, roots].cpu().numpy()
        points = result.points[at, roots].cpu().numpy()
    if device.type == "cuda":
        # Hand this round's peak back: runs sharing the GPU rarely peak at once,
        # but each one's caching allocator would otherwise hold its peak forever.
        del state, result, choice, roots, policy, at, turns_left
        torch.cuda.empty_cache()
    return value, points


def soft_score(points: torch.Tensor, roots: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Each root's expected share of opponents it beats [T] when every final
    margin carries normal noise of SD `sigma` [T]: the rank score's pairwise
    wins, smoothed, so a one-point simulated win counts about half. The
    noise stands for what the rollouts get wrong about real play, which
    grows with the turns left (EXPERIMENTS 2026-12-22, soft margins)."""
    t, n = points.shape
    at = torch.arange(t, device=points.device)
    margin = points[at, roots].unsqueeze(1).double() - points.double()
    win = torch.special.ndtr(margin / sigma.unsqueeze(1))
    return ((win.sum(1) - 0.5) / (n - 1)).float()  # the root's own column, margin 0, adds 0.5


def mixed_policy(
    model: ActionScoringNet,
    personas: list | None,
    continuation: np.ndarray | None,
    temperature: float,
    roots: torch.Tensor,
    players: int,
    seed: int,
    own: ActionScoringNet | None = None,
    roots_persona: bool = False,
    bury: ActionScoringNet | None = None,
    expansions: Expansions = Expansions(),
) -> MixedPolicy:
    """`rollout_values`' seats as a `MixedPolicy`: persona 0, `own` (or
    `model`) greedy, at the roots, unless `roots_persona`; persona 1 +
    `continuation[i, s]` elsewhere, or `model` at `temperature` without
    personas."""
    tables = len(roots)
    device = roots.device
    if personas is None:
        assert continuation is None, "a continuation picks among personas"
        mixes = [([((model, None), 1.0)], temperature)]
        who = torch.ones((tables, players), dtype=torch.int64, device=device)
    else:
        assert temperature == 0, "personas carry their own temperatures"
        assert continuation is not None and continuation.shape == (tables, players), "one persona per seat of each table"
        mixes = []
        for persona in personas:
            # The GPU policy adds no move biases; extra columns fold into a policy of their own.
            assert not persona.bias.any(), "GPU rollout personas have no move biases"
            anchor = [] if persona.anchor is None else [((persona.anchor, None), persona.anchor_weight)]
            mixes.append(([((persona.model, persona.extra_columns()), 1.0), *anchor], persona.temperature))
        who = 1 + torch.as_tensor(continuation, dtype=torch.int64, device=device)
    if not roots_persona:
        who[torch.arange(tables, device=device), roots] = 0
    mixes.insert(0, ([((model if own is None else own, None), 1.0)], 0.0))
    # Each (network, extra columns) once: personas sharing one share its forward pass.
    networks = list({_policy_key(*network): network for parts, _ in mixes for network, _ in parts}.values())
    if bury is not None and _policy_key(bury, None) not in {_policy_key(*network) for network in networks}:
        networks.append((bury, None))  # no persona adds its logits: weight 0 throughout
    index = {_policy_key(*network): k for k, network in enumerate(networks)}
    weights = torch.zeros((len(mixes), len(networks)), dtype=torch.float32)
    for p, (parts, _) in enumerate(mixes):
        for network, weight in parts:
            weights[p, index[_policy_key(*network)]] += weight
    temperatures = torch.tensor([t for _, t in mixes], dtype=torch.float32)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    bury_index = None if bury is None else index_of(networks, bury)
    return MixedPolicy([_policy(network, extra, expansions) for network, extra in networks], weights.to(device), temperatures.to(device), who, generator, bury_index)


def index_of(networks: list, model: ActionScoringNet) -> int:
    """Where `model`, without extra columns, sits in `mixed_policy`'s networks."""
    keys = [_policy_key(*network) for network in networks]
    return keys.index(_policy_key(model, None))


def share_device(device: str | torch.device) -> None:
    """Cap this process at `GPU_MEMORY_SHARE_MAX` of a CUDA `device`, for an
    entry point whose rollouts share the GPU with other runs. Benchmarks
    that time larger batches alone don't call it."""
    device = torch.device(device)
    if device.type == "cuda":
        # The cap is per device index, and torch rejects a bare "cuda".
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_SHARE_MAX, index)


def _engine(device: torch.device, players: int, expansions: Expansions) -> Engine:
    key = (str(device), players, expansions)
    if key not in _ENGINES:
        # Sides only pick the deal; branch copies arrive dealt and never re-deal.
        # A search's chunks are small for a GPU (32768 tables at most), so
        # there fused kernels matter most; compiling on the CPU only costs time.
        engine = EdificeEngine if expansions.edifice else LeadersEngine if expansions.leaders else Engine
        _ENGINES[key] = engine(_content(device, expansions), players, "day", "compiled" if device.type == "cuda" else "eager")
    return _ENGINES[key]


def _content(device: torch.device, expansions: Expansions) -> Content:
    key = (str(device), expansions)
    if key not in _CONTENTS:
        if expansions.edifice:
            assert not expansions.leaders, "the GPU engine does not play Leaders and Edifice together"
            _CONTENTS[key] = EdificeContent(device)  # which deals the additional wonders too
        else:
            _CONTENTS[key] = (LeadersContent if expansions.leaders else Content)(device, expansions.additional_wonders)
    return _CONTENTS[key]


def _policy(model: ActionScoringNet, extra: np.ndarray | None, expansions: Expansions) -> GreedyPolicy:
    """The cached policy of `model` reading the constant columns `extra`."""
    policies = _POLICIES.setdefault(model, {})
    key = (_policy_key(model, extra)[1], expansions)
    if key not in policies:
        policies[key] = GreedyPolicy(model, _content(next(model.parameters()).device, expansions), extra=extra)
    return policies[key]


def _policy_key(model: ActionScoringNet, extra: np.ndarray | None) -> tuple[int, bytes | None]:
    return id(model), None if extra is None else np.asarray(extra, np.float32).tobytes()


def forced_choices(engine: Engine, state: State, roots: torch.Tensor, forced: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """[T, N] choices for `play_out`: each table's root plays action
    `forced` (its rank among the legal actions, `VecEnv`'s order: the k-th
    legal slot, or in a discard build the k-th pile card on offer); every
    other seat is -1, the network's to decide."""
    t = state.tables
    at = torch.arange(t, device=engine.device)
    d = engine.derive(state)
    legal = engine.legal(state, d)
    offered = torch.zeros((t, max(engine.c.slots, PILE_MAX)), dtype=torch.bool, device=engine.device)
    offered[:, : engine.c.slots] = legal.mask[at, roots]
    for rows, _, _, special in engine.special_rows(state, d, legal):
        mine = rows % state.players == roots[rows // state.players]
        offered[rows[mine] // state.players, : special.shape[1]] = special[mine]
    assert bool((offered.sum(1) == counts).all()), "the root's legal actions match VecEnv's"
    assert bool(((0 <= forced) & (forced < counts)).all()), "a forced move is one of the root's actions"
    rank = offered.long().cumsum(1) - 1
    position = (offered & (rank == forced.unsqueeze(1))).long().argmax(1)
    choice = torch.full((t, state.players), -1, dtype=torch.int64, device=engine.device)
    choice[at, roots] = position
    return choice
