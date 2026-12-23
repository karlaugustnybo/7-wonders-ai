"""Action-scoring policy/value network over schema v3.

Instead of a fixed head with one logit per action *slot* (whose meaning shifts
with the legal-action order), the network scores each legal action from its own
features:

    h      = state_encoder(observation)                 # [B, H]
    a_i    = action_encoder(features_i, card_embed[id_i])  # [B, A, H]
    logit_i = scorer([h, a_i, h * a_i])                 # [B, A]
    value  = sigmoid(value_head(h))                     # predicted rank score

Padding slots (card id 0) are masked out. ``EntityNet`` is the attention
variant with the same inputs and outputs. Checkpoints record which one they
hold (``architecture``) and load through ``load``.

Either network can also read the other seats' hands as card ids
(``VecEnv.hands``): ``memory`` adds the hands the viewer held this age (what
a player remembers), ``oracle`` adds every hand to the value path only, a
critic that sees hidden cards while training (PerfectDou's oracle critic).
Acting never passes the oracle block, so the policy stays honest; its value
estimate is then the plain one, so do not search with an oracle model's value.

An ``ActionScoringNet`` can also read a style (``add_style_input``):
weights on the final points of each category, appended to the observation.
Self-play trains each seat for rank plus its own weighted points, so one
network plays many personas. A zero style is the plain objective, and an
observation without the style columns counts as zero, so a styled network
plays anywhere a plain one does.

A people model can also read the player's BGA rating (``add_rating_input``):
one column after the style's, ``rating_column`` of the rating. A missing
column counts as zero, which is a player rated ``RATING_CENTER``, so one
model plays a 1400 or a 1700 table and still plays anywhere a plain one does.

A people model can also read a style latent (``add_latent_input``): a few
columns after the rating, one learned vector per player and game that
holds what the rating misses (a science player, a coin hoarder). The fit
keeps a bank of the fitted vectors (``latent_bank``); a simulated seat
draws one for its whole game. Missing columns again count as zero.

Either network can carry an auxiliary head (``aux_outputs``) that predicts
final points of the viewer and both neighbours. It only shapes training
(points are a denser signal than rank); acting ignores it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

import py7wonders

ARCHITECTURE = "action-scoring"
MASKED_LOGIT = -1e9
AUX_OUTPUTS = 3  # final points / 50 of the viewer, its left and its right neighbour
OBSERVATION_FEATURES_V3 = 309  # schema v3's floats per decision
ACTION_FEATURES_V3 = 46  # schema v3's per-action floats
# The column that is 1 for each kind of leader move, named as ``bga_leaders``
# logs them (schema_leaders.rs).
LEADER_COLUMNS = {"wonder": 1, "discard": 2, "keep": 47, "recruit": 48, "entomb": 49}
LEADERS_FEATURES = (528, 6)  # what VecEnv(leaders=...) appends to a decision and to an action
PASS_GAIN_FEATURES = 25  # VecEnv(pass_gain=True) appends these: the card's gain to the next holder
HAND_SEATS = 6  # other seats per hand block, as VecEnv.hands orders them
HAND_CARDS = 7  # card slots per hand
# A style's columns: weights on these final points, then on the margin over
# the two neighbours. The categories are VecEnv.finished_breakdowns' first six.
STYLE_TERMS = ("civilian", "military", "treasury", "science", "commercial", "wonder", "margin")
# The rating column is (rating - RATING_CENTER) / RATING_SCALE, clipped to
# RATING_CLIP; BGA ratings mostly sit between 1300 and 1800.
RATING_CENTER = 1500.0
RATING_SCALE = 200.0
RATING_CLIP = 3.0


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ActionScoringNet(nn.Module):
    def __init__(
        self,
        obs_size: int,
        action_size: int,
        card_vocab: int,
        hidden: int = 128,
        card_dim: int = 32,
        depth: int = 2,
        canonical_payments: bool = False,
        aux_outputs: int = 0,
        memory: bool = False,
        oracle: bool = False,
        belief: bool = False,
        style: int = 0,
        rating: int = 0,
        latent: int = 0,
        latent_bank: int = 0,
    ):
        super().__init__()
        # ``canonical_payments``: the policy is offered one payment per play
        # (``legal_actions(p, canonical=True)``), and must be in the arena too.
        self.config = {
            "obs_size": obs_size,
            "action_size": action_size,
            "card_vocab": card_vocab,
            "hidden": hidden,
            "card_dim": card_dim,
            "depth": depth,
            "canonical_payments": canonical_payments,
            "aux_outputs": aux_outputs,
            "style": style,
            "rating": rating,
            "latent": latent,
            "latent_bank": latent_bank,
        }
        assert depth >= 1
        # ``depth`` linear layers per encoder. Checkpoints from before the
        # option have no "depth" key and load as the default 2.
        self.state_encoder = nn.Sequential(_mlp([obs_size + style + rating + latent] + [hidden] * depth), nn.ReLU())
        if latent_bank:
            self.register_buffer("latent_bank", torch.zeros(latent_bank, latent))
        self.card_embedding = nn.Embedding(card_vocab, card_dim, padding_idx=0)
        self.action_encoder = nn.Sequential(_mlp([action_size + card_dim] + [hidden] * depth), nn.ReLU())
        self.scorer = _mlp([3 * hidden, hidden, 1])
        self.value_head = _mlp([hidden, hidden // 2, 1])
        self.aux_head = _mlp([hidden, hidden // 2, aux_outputs]) if aux_outputs else None
        self.memory_encoder = self.oracle_encoder = None
        add_hand_inputs(self, memory, oracle)
        self.belief_head = None
        if belief:
            add_belief_head(self)

    def forward(
        self, obs: torch.Tensor, features: torch.Tensor, card_ids: torch.Tensor, hands: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """obs [B, D], features [B, A, F], card_ids [B, A] (0 = padding),
        hands [B, S, HAND_CARDS] card ids (see ``add_hand_inputs``; ignored
        by a model without hand inputs).

        Returns masked logits [B, A] and value [B] in (0, 1).
        """
        logits, value, _ = self.heads(obs, features, card_ids, hands)
        return logits, value

    def heads(
        self, obs: torch.Tensor, features: torch.Tensor, card_ids: torch.Tensor, hands: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``forward`` plus the aux prediction [B, aux_outputs] (None without the head)."""
        h = self.state(obs, hands)
        # Tables may encode more action columns than this model reads (pass gain).
        features = features[..., : self.config["action_size"]]
        a = self.action_encoder(torch.cat([features, self.card_embedding(card_ids)], dim=-1))
        return _score(self, h, a, card_ids, _oracle_value_input(self, h, hands))


    def state(self, obs: torch.Tensor, hands: torch.Tensor | None = None) -> torch.Tensor:
        """The state encoding [B, H] that the scorer and the value head read."""
        h = _encode_state(self, obs)
        if self.memory_encoder is not None:
            h = h + self.memory_encoder(_pool_hands(self, hands, 0).flatten(1))
        return h

    def belief(self, obs: torch.Tensor, hands: torch.Tensor | None = None) -> torch.Tensor:
        """Belief head: logits [B, HAND_SEATS, card_vocab] that each other
        seat holds each card now. Training-only; acting never reads it."""
        assert self.belief_head is not None, "this model has no belief head; see add_belief_head"
        logits = self.belief_head(self.state(obs, hands))
        return logits.reshape(len(obs), HAND_SEATS, self.config["card_vocab"])


def flat_heads(
    model: ActionScoringNet, obs: torch.Tensor, features: torch.Tensor, card_ids: torch.Tensor, counts: torch.Tensor, hands: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``heads`` for ragged rows, for acting: obs [B, D], features [M, F] and
    card_ids [M] for every row's actions back to back, counts [B]. Returns
    logits [M] and value [B].

    The same function as ``heads``, laid out for inference. Nothing is padded,
    so the action encoder sees M rows instead of B x widest. The scorer's
    first layer reads cat([h, a, h * a]); it is applied as three blocks, so
    the h block runs once per row, not once per action, and nothing is
    concatenated. The card embedding goes through the action encoder's first
    layer as a [vocab, H] table, gathered per action. Logits match ``heads``
    up to float summation order. Inference only: it works in place.
    """
    assert not torch.is_grad_enabled(), "flat_heads works in place; call it under torch.no_grad()"
    h = model.state(obs, hands)
    width = model.config["action_size"]
    first = model.action_encoder[0][0]
    weight_features, weight_cards = first.weight[:, :width], first.weight[:, width:]
    # Sums go in as addmm's input and ReLUs run in place: at ~300k actions a
    # rollout step is bound by memory traffic, not by the matmuls.
    card_table = torch.addmm(first.bias, model.card_embedding.weight, weight_cards.T)
    a = torch.addmm(card_table[card_ids], features[:, :width], weight_features.T)
    a = _linear_relu_chain(model.action_encoder[0][1:], a).relu_()
    scorer_first = model.scorer[0]
    w_h, w_a, w_ha = scorer_first.weight.split(h.shape[1], dim=1)
    # output_size spares a read back of counts.sum(), which would stall the device.
    row = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts, output_size=len(card_ids))
    z = torch.addmm(torch.addmm(scorer_first.bias, h, w_h.T)[row], a, w_a.T)
    z.addmm_(h[row].mul_(a), w_ha.T)
    logits = _linear_relu_chain(model.scorer[1:], z).squeeze(-1)
    value = torch.sigmoid(model.value_head(_oracle_value_input(model, h, hands))).squeeze(-1)
    return logits, value


def _encode_state(model, obs: torch.Tensor) -> torch.Tensor:
    """``state_encoder`` on ``obs`` [B, D], which may leave off the last
    column groups, latent, rating and style in that order (see
    ``add_style_input``, ``add_rating_input`` and ``add_latent_input``):
    missing ones count as zero."""
    first = model.state_encoder[0][0]
    width = obs.shape[1]
    if width == first.in_features:
        return model.state_encoder(obs)
    plain = model.config["obs_size"]
    styled = plain + model.config.get("style", 0)
    assert width in (plain, styled, styled + model.config.get("rating", 0)), "obs is not a width this network reads"
    x = nn.functional.linear(obs, first.weight[:, :width], first.bias)
    for layer in model.state_encoder[0][1:]:
        x = layer(x)
    return model.state_encoder[1](x)


def add_style_input(model) -> None:
    """Widen ``model``'s observation by the style columns (``STYLE_TERMS``),
    with zero weights, so a trained checkpoint plays exactly as before until
    they learn."""
    assert isinstance(model, ActionScoringNet), "only ActionScoringNet reads a style"
    if model.config.get("style"):
        assert model.config["style"] == len(STYLE_TERMS), "unexpected style width"
        return
    old = model.state_encoder[0][0]
    assert old.in_features == model.config["obs_size"], "unexpected observation width"
    grown = nn.Linear(old.in_features + len(STYLE_TERMS), old.out_features)
    with torch.no_grad():
        grown.weight.zero_()
        grown.weight[:, : old.in_features] = old.weight
        grown.bias.copy_(old.bias)
    model.state_encoder[0][0] = grown
    model.config["style"] = len(STYLE_TERMS)


def add_rating_input(model) -> None:
    """Widen ``model``'s observation by the rating column, after any style
    columns, with zero weights, so a trained checkpoint plays exactly as
    before until it learns."""
    assert isinstance(model, ActionScoringNet), "only ActionScoringNet reads a rating"
    if model.config.get("rating"):
        return
    assert not model.config.get("latent"), "add the rating before the latent"
    old = model.state_encoder[0][0]
    assert old.in_features == model.config["obs_size"] + model.config.get("style", 0), "unexpected observation width"
    grown = nn.Linear(old.in_features + 1, old.out_features)
    with torch.no_grad():
        grown.weight.zero_()
        grown.weight[:, : old.in_features] = old.weight
        grown.bias.copy_(old.bias)
    model.state_encoder[0][0] = grown.to(old.weight.device)
    model.config["rating"] = 1


def add_latent_input(model, size: int) -> None:
    """Widen ``model``'s observation by ``size`` latent columns, after any
    style and rating columns, with zero weights, so a trained checkpoint
    plays exactly as before until they learn."""
    assert isinstance(model, ActionScoringNet), "only ActionScoringNet reads a latent"
    assert size > 0, "a latent has columns"
    assert not model.config.get("latent"), "this network already reads a latent"
    old = model.state_encoder[0][0]
    assert old.in_features == model.config["obs_size"] + model.config.get("style", 0) + model.config.get("rating", 0), "unexpected observation width"
    grown = nn.Linear(old.in_features + size, old.out_features)
    with torch.no_grad():
        grown.weight.zero_()
        grown.weight[:, : old.in_features] = old.weight
        grown.bias.copy_(old.bias)
    model.state_encoder[0][0] = grown.to(old.weight.device)
    model.config["latent"] = size


def set_latent_bank(model, bank: torch.Tensor) -> None:
    """Keep ``bank`` [M, latent], fitted vectors of real players, in the
    checkpoint, for ``Persona`` to draw a seat's latent from."""
    assert model.config.get("latent"), "this network reads no latent"
    assert bank.ndim == 2 and bank.shape[1] == model.config["latent"], "one latent per bank row"
    assert len(bank) > 0, "an empty bank"
    model.config["latent_bank"] = len(bank)
    model.register_buffer("latent_bank", bank.detach().float().to(model.state_encoder[0][0].weight.device).clone())


def rating_column(rating: np.ndarray) -> np.ndarray:
    """The rating input [N, 1] float32 for BGA ratings [N]; a missing
    rating (negative) reads as ``RATING_CENTER``."""
    rating = np.asarray(rating, np.float64)
    column = np.where(rating < 0, 0.0, (rating - RATING_CENTER) / RATING_SCALE)
    return np.clip(column, -RATING_CLIP, RATING_CLIP).astype(np.float32)[:, None]


def _linear_relu_chain(layers: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """Run ``_mlp`` layers on ``x``, ReLUs in place (inference only)."""
    for layer in layers:
        x = x.relu_() if isinstance(layer, nn.ReLU) else layer(x)
    return x


def add_belief_head(model) -> None:
    """Give an ``ActionScoringNet`` the belief head (fresh weights)."""
    assert isinstance(model, ActionScoringNet), "the belief head reads ActionScoringNet's state encoding"
    if model.belief_head is None:
        model.belief_head = nn.Linear(model.config["hidden"], HAND_SEATS * model.config["card_vocab"])
    model.config["belief"] = True


def _score(model, h: torch.Tensor, a: torch.Tensor, card_ids: torch.Tensor, value_h: torch.Tensor):
    """Shared output layer: logits from state ``h`` [B, H] and actions ``a``
    [B, A, H]; the value from ``value_h`` (``h``, plus the oracle's view)."""
    hb = h.unsqueeze(1).expand_as(a)
    logits = model.scorer(torch.cat([hb, a, hb * a], dim=-1)).squeeze(-1)
    logits = logits.masked_fill(card_ids == 0, MASKED_LOGIT)
    value = torch.sigmoid(model.value_head(value_h)).squeeze(-1)
    aux = model.aux_head(h) if model.aux_head is not None else None
    return logits, value, aux


def _pool_hands(model, hands: torch.Tensor | None, block: int) -> torch.Tensor:
    """Hand block ``block`` (0: remembered, 1: oracle) of ``hands`` as one
    summed card embedding per seat: [B, HAND_SEATS, card_dim]."""
    assert hands is not None, "this model reads hands; pass VecEnv.hands"
    assert hands.shape[1] >= (block + 1) * HAND_SEATS, "hands lacks the requested block"
    ids = hands[:, block * HAND_SEATS : (block + 1) * HAND_SEATS]
    return model.card_embedding(ids).sum(2)


def _oracle_value_input(model, h: torch.Tensor, hands: torch.Tensor | None) -> torch.Tensor:
    """``h`` plus the oracle's view of every hand when this model has one and
    ``hands`` carries the oracle block (training); else ``h`` (acting)."""
    if model.oracle_encoder is None or hands is None or hands.shape[1] < 2 * HAND_SEATS:
        return h
    return h + model.oracle_encoder(_pool_hands(model, hands, 1).flatten(1))


def hand_slots(model) -> int:
    """Hand rows ``model`` reads per decision: 0, HAND_SEATS (memory) or
    2 * HAND_SEATS (an oracle critic or a belief head, while training)."""
    if model.config.get("oracle") or model.config.get("belief"):
        return 2 * HAND_SEATS
    return HAND_SEATS if model.config.get("memory") else 0


def add_hand_inputs(model, memory: bool, oracle: bool) -> None:
    """Give ``model`` the hand inputs it lacks. New layers start at zero, so
    a trained checkpoint plays exactly as before until they learn."""
    hidden, card_dim = model.config["hidden"], model.config["card_dim"]
    # The entity network adds a seat's hand to that seat's token.
    width = card_dim if isinstance(model, EntityNet) else HAND_SEATS * card_dim
    if memory and model.memory_encoder is None:
        model.memory_encoder = _zero_linear(width, hidden)
    if oracle and model.oracle_encoder is None:
        model.oracle_encoder = _zero_linear(HAND_SEATS * card_dim, hidden)
    model.config["memory"] = model.memory_encoder is not None
    model.config["oracle"] = model.oracle_encoder is not None


def uses_pass_gain(model) -> bool:
    """Whether ``model`` reads the pass-gain action columns."""
    return model.config["action_size"] == ACTION_FEATURES_V3 + PASS_GAIN_FEATURES


def add_pass_gain(model) -> None:
    """Widen ``model``'s action input by the pass-gain columns, which sit
    between the v3 features and the card embedding. The new weights start at
    zero, so a trained checkpoint plays exactly as before until they learn."""
    if uses_pass_gain(model):
        return
    assert model.config["action_size"] == ACTION_FEATURES_V3, "unexpected action width"
    model.action_encoder[0][0] = _insert_inputs(model.action_encoder[0][0], ACTION_FEATURES_V3, ACTION_FEATURES_V3 + PASS_GAIN_FEATURES)
    model.config["action_size"] = ACTION_FEATURES_V3 + PASS_GAIN_FEATURES


def fit_to_tables(model, venv: py7wonders.VecEnv) -> None:
    """Widen ``model`` to an expansion ``venv``'s inputs: its columns after
    the observation's and the actions' own, and its ids after the cards'. The
    new weights and embeddings start at zero, so a checkpoint plays cards as
    before and sees a leader, or an Edifice, only through what it gives. The
    columns stack base, Leaders, Edifice: a base-game network fits any table,
    a Leaders one those with Leaders and Edifice too. A base-game ``venv``
    leaves the model as it is."""
    config = model.config
    if config["obs_size"] == venv.observation_size or venv.observation_size == OBSERVATION_FEATURES_V3:
        return
    assert isinstance(model, ActionScoringNet), "only ActionScoringNet reads expansions"
    widths = [(OBSERVATION_FEATURES_V3, ACTION_FEATURES_V3)]
    if venv.leaders:
        widths.append((OBSERVATION_FEATURES_V3 + LEADERS_FEATURES[0], ACTION_FEATURES_V3 + LEADERS_FEATURES[1]))
    assert (config["obs_size"], config["action_size"]) in widths, "a network trained with an expansion this table does not play"
    assert model.belief_head is None, "the belief head's outputs are cards"
    model.state_encoder[0][0] = _insert_inputs(model.state_encoder[0][0], config["obs_size"], venv.observation_size)
    model.action_encoder[0][0] = _insert_inputs(model.action_encoder[0][0], config["action_size"], venv.action_size)
    old = model.card_embedding
    grown = nn.Embedding(venv.card_vocab_size, old.embedding_dim, padding_idx=0).to(old.weight.device)
    with torch.no_grad():
        grown.weight.zero_()
        grown.weight[: old.num_embeddings] = old.weight
    model.card_embedding = grown
    config.update(obs_size=venv.observation_size, action_size=venv.action_size, card_vocab=venv.card_vocab_size)


def _insert_inputs(old: nn.Linear, start: int, end: int) -> nn.Linear:
    """``old`` with new inputs ``start:end``, their weights zero; the inputs
    it had from ``start`` on follow them."""
    grown = nn.Linear(old.in_features + end - start, old.out_features).to(old.weight.device)
    with torch.no_grad():
        grown.weight.zero_()
        grown.weight[:, :start] = old.weight[:, :start]
        grown.weight[:, end:] = old.weight[:, start:]
        grown.bias.copy_(old.bias)
    return grown


def _zero_linear(a: int, b: int) -> nn.Linear:
    layer = nn.Linear(a, b)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class EntityNet(nn.Module):
    """Attention over the table instead of one flat observation vector.

    Each seat is a token: its 42 features plus a learned embedding of where
    it sits relative to the viewer (left, right, two to the left, …), so
    "my left neighbour" is one identity at every table size and absent seats
    are masked out instead of read as zeros. A global token carries the age,
    turn and hand colours. ``depth`` transformer layers mix the seats.

    Actions are encoded as in ``ActionScoringNet``, then one decoder layer
    lets each action attend to the other actions (what else could I do with
    this card?) and to the seats (who sells me this, whom does it block?).
    Logits and value come from the global token, as in ``ActionScoringNet``.
    """

    ARCHITECTURE = "entity"

    def __init__(
        self,
        obs_size: int,
        action_size: int,
        card_vocab: int,
        hidden: int = 128,
        card_dim: int = 32,
        depth: int = 2,
        canonical_payments: bool = False,
        aux_outputs: int = 0,
        attention_heads: int = 4,
        memory: bool = False,
        oracle: bool = False,
    ):
        super().__init__()
        self.config = {
            "obs_size": obs_size,
            "action_size": action_size,
            "card_vocab": card_vocab,
            "hidden": hidden,
            "card_dim": card_dim,
            "depth": depth,
            "canonical_payments": canonical_payments,
            "aux_outputs": aux_outputs,
            "attention_heads": attention_heads,
        }
        # Schema v3: global, then seats in viewer order, then hand colours.
        self.global_size, self.seats, self.seat_size, hand_size = 7, 7, 42, 8
        assert obs_size == self.global_size + self.seats * self.seat_size + hand_size, "EntityNet reads schema v3"
        self.global_token = nn.Linear(self.global_size + hand_size, hidden)
        self.seat_token = nn.Linear(self.seat_size, hidden)
        self.seat_position = nn.Parameter(torch.zeros(self.seats, hidden))
        nn.init.normal_(self.seat_position, std=0.02)

        def layer(cls):
            return cls(hidden, attention_heads, 2 * hidden, dropout=0.0, batch_first=True, norm_first=True)

        self.table = nn.TransformerEncoder(layer(nn.TransformerEncoderLayer), depth, enable_nested_tensor=False)
        self.card_embedding = nn.Embedding(card_vocab, card_dim, padding_idx=0)
        self.action_encoder = nn.Sequential(_mlp([action_size + card_dim, hidden, hidden]), nn.ReLU())
        self.actions = layer(nn.TransformerDecoderLayer)
        self.norm = nn.LayerNorm(hidden)
        self.scorer = _mlp([3 * hidden, hidden, 1])
        self.value_head = _mlp([hidden, hidden // 2, 1])
        self.aux_head = _mlp([hidden, hidden // 2, aux_outputs]) if aux_outputs else None
        self.memory_encoder = self.oracle_encoder = None
        add_hand_inputs(self, memory, oracle)

    def forward(
        self, obs: torch.Tensor, features: torch.Tensor, card_ids: torch.Tensor, hands: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value, _ = self.heads(obs, features, card_ids, hands)
        return logits, value

    def heads(self, obs: torch.Tensor, features: torch.Tensor, card_ids: torch.Tensor, hands: torch.Tensor | None = None):
        b = obs.shape[0]
        g, s = self.global_size, self.seat_size
        seats = obs[:, g : g + self.seats * s].reshape(b, self.seats, s)
        hand = obs[:, g + self.seats * s :]
        seat_tokens = self.seat_token(seats) + self.seat_position
        if self.memory_encoder is not None:
            # Seat 0 is the viewer; hands cover the other seats in the same order.
            remembered = self.memory_encoder(_pool_hands(self, hands, 0))
            seat_tokens = seat_tokens + torch.cat([torch.zeros_like(remembered[:, :1]), remembered], dim=1)
        tokens = torch.cat(
            [self.global_token(torch.cat([obs[:, :g], hand], dim=-1)).unsqueeze(1), seat_tokens],
            dim=1,
        )
        # Seat feature 0 is "present"; the global token is always kept.
        absent = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=obs.device), seats[..., 0] == 0], dim=1)
        table = self.norm(self.table(tokens, src_key_padding_mask=absent))
        # Tables may encode more action columns than this model reads (pass gain).
        features = features[..., : self.config["action_size"]]
        a = self.action_encoder(torch.cat([features, self.card_embedding(card_ids)], dim=-1))
        a = self.norm(
            self.actions(a, table, tgt_key_padding_mask=card_ids == 0, memory_key_padding_mask=absent)
        )
        return _score(self, table[:, 0], a, card_ids, _oracle_value_input(self, table[:, 0], hands))


ARCHITECTURES = {ARCHITECTURE: ActionScoringNet, EntityNet.ARCHITECTURE: EntityNet}


def is_action_model(model) -> bool:
    """Whether ``model`` is one of this module's action-scoring networks."""
    return isinstance(model, tuple(ARCHITECTURES.values()))


def add_aux_head(model) -> None:
    """Give a network loaded without one the aux head (fresh weights)."""
    if model.aux_head is not None:
        return
    hidden = model.config["hidden"]
    model.aux_head = _mlp([hidden, hidden // 2, AUX_OUTPUTS])
    model.config["aux_outputs"] = AUX_OUTPUTS


def save(model, path: Path, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename: a training server can die mid-save, and a torn file
    # would replace the last good checkpoint.
    partial = path.with_name(path.name + ".partial")
    torch.save(
        {
            "architecture": getattr(model, "ARCHITECTURE", ARCHITECTURE),
            "schema": "v3",
            "config": model.config,
            "model_state_dict": model.state_dict(),
            **extra,
        },
        partial,
    )
    partial.replace(path)


def load(path: str | Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("architecture") not in ARCHITECTURES:
        raise ValueError(f"{path} is not one of {sorted(ARCHITECTURES)}")
    return from_checkpoint(ckpt)


def from_checkpoint(ckpt: dict):
    model = ARCHITECTURES[ckpt["architecture"]](**ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.value_shaping = value_shaping(ckpt)
    return model.eval()


def value_shaping(ckpt: dict) -> float:
    """The ``--shaping`` coefficient this checkpoint's value head learned
    under: only selfplay shapes its return. A run from a shaped ``--init`` in
    another mode keeps an inherited head that this misses, so search with
    such a checkpoint should be judged in the arena, not trusted."""
    args = ckpt.get("args") or {}
    if ckpt.get("mode") != "selfplay":
        return 0.0
    return float(args.get("shaping", 0.0))


def grow_card_vocab(model, card_vocab: int) -> None:
    """Extend the card embedding to ``card_vocab`` rows, keeping the trained ones.

    Base-game card ids stay fixed as cards are added after them, so a
    checkpoint trained on the base game keeps its card meanings; the new
    rows start untrained. Expansion ids can move, so this is not safe for a
    checkpoint trained with expansions.
    """
    old = model.card_embedding
    assert card_vocab >= old.num_embeddings, "a checkpoint cannot lose cards"
    if card_vocab == old.num_embeddings:
        return
    grown = nn.Embedding(card_vocab, old.embedding_dim, padding_idx=0)
    with torch.no_grad():
        grown.weight[: old.num_embeddings] = old.weight
    model.card_embedding = grown
    model.config["card_vocab"] = card_vocab


class ActionScoringAgent:
    """Greedy arena agent: argmax over the network's action scores."""

    def __init__(self, model):
        self.model = model.eval()
        self.action_size = model.config["action_size"]

    def act(self, env: py7wonders.SevenWondersEnv, player: int) -> int:
        """Index into the full ``env.legal_actions(player)``."""
        canonical = plays_canonical(self.model)
        features, ids = env.action_features_v3(player, canonical=canonical, pass_gain=uses_pass_gain(self.model))
        choice = 0 if len(ids) <= 1 else int(self._logits(env, player, features, ids).argmax())
        if not canonical:
            return choice
        return env.legal_actions(player).index(env.legal_actions(player, canonical=True)[choice])

    def scores(self, env: py7wonders.SevenWondersEnv, player: int) -> np.ndarray:
        """The network's logit for each of ``env.legal_actions(player, canonical=plays_canonical(model))``."""
        canonical = plays_canonical(self.model)
        features, ids = env.action_features_v3(player, canonical=canonical, pass_gain=uses_pass_gain(self.model))
        return self._logits(env, player, features, ids)

    def _logits(self, env: py7wonders.SevenWondersEnv, player: int, features: list[float], ids: list[int]) -> np.ndarray:
        obs = torch.tensor(env.observation_tensor_v3(player)).unsqueeze(0)
        feats = torch.tensor(np.asarray(features, np.float32).reshape(1, len(ids), self.action_size))
        card_ids = torch.tensor(np.asarray(ids, np.int64)).unsqueeze(0)
        hands = None
        if hand_slots(self.model):
            # Acting reads only what the seat remembers, never the oracle block.
            hands = torch.tensor(env.hands_v3(player), dtype=torch.int64).reshape(1, HAND_SEATS, HAND_CARDS)
        with torch.no_grad():
            logits, _ = self.model(obs, feats, card_ids, hands)
        return logits[0].numpy()


def plays_canonical(model: torch.nn.Module) -> bool:
    """Whether ``model`` chooses among one payment per play (see ActionScoringNet)."""
    return bool(model.config.get("canonical_payments", False))
