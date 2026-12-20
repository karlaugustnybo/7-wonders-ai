"""Search rollouts on the GPU: a persona network plays every seat of every
table to the end, with the engine (`gpu_engine`) and the network on one device.

The network is an `ActionScoringNet` without hand inputs (y5-heavy-forks,
pf2-a-e120, ...). It scores the engine's 21 dense slots per seat, the illegal
ones masked, so a step has fixed shapes and needs no ragged packing. A
discard-build seat scores its pile positions instead. Greedy play takes the
first best slot, which is the first best action in `VecEnv`'s order, as
`trainer.greedy_act` does.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

import py7wonders

from .action_net import ActionScoringNet
from .gpu_engine import (
    PHASE_DRAFT,
    COL_COINS,
    COL_PAYMENT,
    COL_VP_CONDITIONAL,
    PHASE_DISCARD_BUILD,
    PHASE_OVER,
    PILE_MAX,
    SLOTS,
    STAGES_MAX,
    VERB_DISCARD,
    VERB_WONDER,
    Content,
    Engine,
    Legal,
    State,
)

STEPS_MAX = 64  # a base game takes 18-24 steps from the start; the bound only guards a stall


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

    def __init__(self, model: ActionScoringNet, content: Content, dtype: torch.dtype = torch.float32):
        assert type(model) is ActionScoringNet, "GreedyPolicy reads ActionScoringNet weights"
        config = model.config
        for key in ("style", "rating", "latent"):
            assert not config.get(key), f"GreedyPolicy has no {key} input"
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
        stage's row for a Wonder stage, and 8 columns that depend on the
        table (`Engine.action_dynamic`). The first layer is linear, so it is
        a table lookup per (card, verb) and per (Wonder, stage) plus an
        [8, H] product, and no [.., 46] feature tensor is built.
        """
        dynamic = [COL_VP_CONDITIONAL, COL_COINS, *range(COL_PAYMENT, COL_PAYMENT + 6)]
        assert COL_PAYMENT + 6 == self.width, "payment columns close the action features"
        weight = self.weight_features.float()  # [46, H]
        static = content.act_static.clone()  # [cards, 3, 46]
        stages = content.stage_feat.clone()  # [wonders, stages, 46]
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
        self.weight_dynamic = weight[dynamic].contiguous().to(self.dtype)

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
        """The first best legal drafting slot per seat [T * N]; -1 for none.

        Only legal slots are scored: about half of the 21, and the costly
        part of the network runs per slot. Costs one host sync (`nonzero`).
        """
        b = state.tables * state.players
        mask = legal.mask.reshape(b, SLOTS)
        row, slot = mask.nonzero(as_tuple=True)
        verb = slot % 3
        card = state.hand.reshape(b, -1)[row, slot // 3]
        stage = state.stages.clamp(max=STAGES_MAX).reshape(b)[row]
        wonder = state.wonder.reshape(b)[row]
        a = torch.addmm(self.slot_table[card, verb], dynamic.reshape(b, SLOTS, -1)[row, slot].to(self.dtype), self.weight_dynamic)
        a = torch.where((verb == VERB_WONDER).unsqueeze(1), a + self.stage_table[wonder, stage], a)
        a = _run(self.action_rest, a).relu_()
        state_part = torch.addmm(self.scorer_bias, h, self.w_h).to(self.dtype)
        z = torch.addmm(state_part[row], a, self.w_a)
        z = torch.addmm(z, h.to(self.dtype)[row] * a, self.w_ha)
        logit = _run(self.scorer_rest, z.float()).squeeze(1)
        logits = torch.full((b, SLOTS), -torch.inf, dtype=torch.float32, device=h.device)
        logits[row, slot] = logit
        return torch.where(mask.any(1), logits.argmax(1), -1)

    def act(self, h: torch.Tensor, features: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The first best legal slot per row [B]; -1 where no slot is legal."""
        logits = self.logits(h, features, ids).float().masked_fill(~mask, -torch.inf)
        return torch.where(mask.any(1), logits.argmax(1), -1)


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
    decisions: int  # seat decisions played (acting seats summed over steps)
    steps: int


def play_out(engine: Engine, state: State, policy: GreedyPolicy, forced: torch.Tensor | None = None) -> Rollout:
    """Play every table of `state` to the end with `policy` in every seat.

    `forced` [T, N] (slot or pile position, -1 = the network decides) fixes
    the first step's moves, as a search plays its candidate at the root.
    Tables already over keep their zero result; retired ones sit out.
    """
    t, n = state.tables, state.players
    dev = engine.device
    rank_score = torch.zeros((t, n), dtype=torch.float32, device=dev)
    pending = (state.phase != PHASE_OVER) & ~state.retired
    decisions = torch.zeros((), dtype=torch.int64, device=dev)
    for step in range(STEPS_MAX):
        if not bool(pending.any()):
            return Rollout(rank_score, int(decisions), step)
        d = engine.derive(state)
        legal = engine.legal(state, d)
        choice = choose(engine, state, d, legal, policy)
        if step == 0 and forced is not None:
            choice = torch.where(forced >= 0, forced, choice)
        decisions += (choice >= 0).sum()
        done, rank, _ = engine.step(state, d, legal, choice)
        rank_score = torch.where(done.unsqueeze(1), rank, rank_score)
        pending &= ~done
    raise AssertionError(f"rollouts did not finish in {STEPS_MAX} steps")


def choose(engine: Engine, state: State, d, legal, policy: GreedyPolicy) -> torch.Tensor:
    """`policy`'s move per seat [T, N]: a slot while drafting, the builder's
    pile position in a discard build, -1 for a seat that sits out."""
    t, n = state.tables, state.players
    obs = engine.observe(state, d)
    h = policy.state(obs.reshape(t * n, -1))
    choice = policy.act_draft(h, state, legal, engine.action_dynamic(state, d, legal)).reshape(t, n)
    building = (state.phase == PHASE_DISCARD_BUILD) & ~state.retired
    if bool(building.any()):
        tables = building.nonzero().squeeze(1)
        builder, pile_mask = engine.discard_builds(state, d, tables)
        pile_features, pile_ids = engine.discard_build_features(state, d, tables, builder)
        rows = tables * n + builder
        choice[tables, builder] = policy.act(h[rows], pile_features, pile_ids * pile_mask, pile_mask)
    return choice


# -- search backend ------------------------------------------------------------

# One engine and policy per (network, player count), built on first use.
_BACKENDS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def rollout_values(model: ActionScoringNet, branches: list[py7wonders.VecEnv], seats: np.ndarray, forced: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """`trainer.rollout_values` for greedy network rollouts played to the
    end, on the network's device. The branches' tables play as one batch,
    in order: table `i`'s root seat `seats[i]` plays its move `forced[i]` of
    `counts[i]` (in `VecEnv`'s action order), then the network plays every
    seat. Returns the roots' rank scores [tables]."""
    players = branches[0].players
    assert all(branch.players == players for branch in branches), "one batch has one player count"
    # concatenate copies, so torch gets a writable array.
    words = np.concatenate([np.frombuffer(branch.export_states(), np.int32).reshape(branch.num_envs, -1) for branch in branches])
    assert len(words) == len(seats), "one root seat per table"
    engine, policy = _backend(model, players)
    with torch.no_grad():
        state = engine.from_words(torch.from_numpy(words))
        roots = torch.as_tensor(seats, dtype=torch.int64, device=engine.device)
        choice = forced_choices(engine, state, roots, torch.as_tensor(forced, device=engine.device), torch.as_tensor(counts, device=engine.device))
        result = play_out(engine, state, policy, choice)
        value = result.rank_score[torch.arange(state.tables, device=engine.device), roots]
    return value.cpu().numpy()


def _backend(model: ActionScoringNet, players: int) -> tuple[Engine, GreedyPolicy]:
    per_model = _BACKENDS.setdefault(model, {})
    if players not in per_model:
        device = next(model.parameters()).device
        content = Content(device)
        # Sides only pick the deal; branch copies arrive dealt and never re-deal.
        # A search's chunks are small for a GPU (VecEnv.branch makes at most
        # 8192 copies), so there fused kernels matter most; compiling on the
        # CPU only costs time.
        engine = Engine(content, players, "day", "compiled" if device.type == "cuda" else "eager")
        per_model[players] = (engine, GreedyPolicy(model, content))
    return per_model[players]


def forced_choices(engine: Engine, state: State, roots: torch.Tensor, forced: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """[T, N] choices for `play_out`: each table's root plays action
    `forced` (its rank among the legal actions, `VecEnv`'s order: the k-th
    legal slot, or in a discard build the k-th pile card on offer); every
    other seat is -1, the network's to decide."""
    t = state.tables
    at = torch.arange(t, device=engine.device)
    d = engine.derive(state)
    legal = engine.legal(state, d)
    offered = torch.zeros((t, max(SLOTS, PILE_MAX)), dtype=torch.bool, device=engine.device)
    offered[:, :SLOTS] = legal.mask[at, roots]
    drafting = state.phase[at] == PHASE_DRAFT
    building = state.phase[at] == PHASE_DISCARD_BUILD
    assert bool((drafting | building).all()), "a root decides in a drafting step or a discard build"
    if bool(building.any()):
        tables = building.nonzero().squeeze(1)
        builder, pile_mask = engine.discard_builds(state, d, tables)
        assert bool((builder == roots[tables]).all()), "a discard build's root is its builder"
        offered[tables] = False
        offered[tables, :PILE_MAX] = pile_mask
    assert bool((offered.sum(1) == counts).all()), "the root's legal actions match VecEnv's"
    assert bool(((0 <= forced) & (forced < counts)).all()), "a forced move is one of the root's actions"
    rank = offered.long().cumsum(1) - 1
    position = (offered & (rank == forced.unsqueeze(1))).long().argmax(1)
    choice = torch.full((t, state.players), -1, dtype=torch.int64, device=engine.device)
    choice[at, roots] = position
    return choice
