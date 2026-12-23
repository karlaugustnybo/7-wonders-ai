//! Edifice expansion: one Edifice per Age that players build together
//! (Edifice rulebook and effects sheet).
//!
//! Building a Wonder stage, a player may also pay the Age's Edifice
//! participation cost and take one of its Participation pawns. Taking the
//! last pawn constructs the Edifice: every holder of a pawn of that Age
//! gains its reward, once per pawn. An Edifice still unfinished at the end
//! of its Age punishes every player without a pawn of that Age.

use crate::effects::Effect;
use crate::state::{Decision, GameState};
use crate::types::{Age, CardColor, PlayerId};

/// What an unfinished Edifice costs the players without a pawn.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Penalty {
    /// Lose this many coins.
    Coins(u16),
    /// Return one built card of this colour to the discard pile.
    RemoveCard(CardColor),
    /// Return this many Military Victory tokens.
    LoseVictoryTokens(u8),
}

/// An Edifice card.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EdificeDefinition {
    pub id: u8,
    pub name: &'static str,
    pub age: Age,
    /// Participation cost, in coins.
    pub cost: u16,
    /// Gained per pawn when the Edifice is constructed.
    pub reward: Vec<Effect>,
    pub penalty: Penalty,
}

/// Every Edifice card, indexed by id.
#[derive(Clone, Debug, Default)]
pub struct EdificeRegistry {
    defs: Vec<EdificeDefinition>,
}

impl EdificeRegistry {
    pub fn new() -> EdificeRegistry {
        EdificeRegistry::default()
    }

    /// Register `def`; ids must be dense and registered in order.
    pub fn register(&mut self, def: EdificeDefinition) {
        assert_eq!(def.id as usize, self.defs.len(), "edifice ids are dense");
        self.defs.push(def);
    }

    pub fn get(&self, id: u8) -> &EdificeDefinition {
        &self.defs[id as usize]
    }

    /// All Edifice ids of `age`, in registration order.
    pub fn for_age(&self, age: Age) -> Vec<u8> {
        self.defs
            .iter()
            .filter(|d| d.age == age)
            .map(|d| d.id)
            .collect()
    }

    pub fn count(&self) -> usize {
        self.defs.len()
    }
}

/// Participation pawns per Edifice, by player count 3..=7.
const PAWNS: [u8; 5] = [2, 3, 3, 4, 5];

/// Victory points one Edifice Debt token of each Age costs.
pub const DEBT_POINTS: [i16; 3] = [2, 3, 5];

pub fn pawn_count(players: u8) -> u8 {
    assert!((3..=7).contains(&players), "Edifice seats 3 to 7 players");
    PAWNS[players as usize - 3]
}

/// A player's Edifice state.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct EdificeState {
    /// Participation pawns held, per Age.
    pub pawns: [u8; 3],
    /// Whether the player paid to participate, per Age (once per Age).
    pub participated: [bool; 3],
    /// Edifice Debt tokens, per Age.
    pub debts: [u8; 3],
    /// Rewards scored at game end on the Edifice line.
    pub scoring: Vec<Effect>,
}

/// Whether `age`'s Edifice has been constructed.
pub fn is_constructed(state: &GameState, age: Age) -> bool {
    state.edifice_cards[age.index()].is_some() && state.edifice_pawns_remaining[age.index()] == 0
}

/// Whether `player` may participate in `age`'s Edifice with a Wonder stage.
pub fn can_participate(state: &GameState, player: PlayerId, age: Age) -> bool {
    state.config.expansions.edifice
        && state.edifice_cards[age.index()].is_some()
        && state.edifice_pawns_remaining[age.index()] > 0
        && !state.player(player).edifice.participated[age.index()]
}

/// The participation cost of `age`'s Edifice.
pub fn participation_cost(state: &GameState, age: Age) -> u16 {
    let id = state.edifice_cards[age.index()].expect("the Age has an Edifice");
    state.edifice.get(id).cost
}

/// `players`, who paid this step, each take a pawn of `age`. When more
/// players participate at once than pawns are left, the extra pawns come
/// from the box. Taking the last pawn constructs the Edifice.
pub fn participate(state: &mut GameState, players: &[PlayerId], age: Age) {
    if players.is_empty() {
        return;
    }
    for &player in players {
        assert!(
            can_participate(state, player, age),
            "validated participation"
        );
        let edifice = &mut state.player_mut(player).edifice;
        edifice.participated[age.index()] = true;
        edifice.pawns[age.index()] += 1;
    }
    let remaining = &mut state.edifice_pawns_remaining[age.index()];
    *remaining = remaining.saturating_sub(players.len() as u8);
    if *remaining == 0 {
        for player in 0..state.num_players() as PlayerId {
            for _ in 0..state.player(player).edifice.pawns[age.index()] {
                reward(state, player, age);
            }
        }
    }
}

/// Ur: take a pawn of `age` from the box. If that Edifice already stands,
/// its reward comes at once.
pub fn gain_pawn(state: &mut GameState, player: PlayerId, age: Age) {
    state.player_mut(player).edifice.pawns[age.index()] += 1;
    if is_constructed(state, age) {
        reward(state, player, age);
    }
}

/// Give `player` one pawn's reward of `age`'s Edifice.
fn reward(state: &mut GameState, player: PlayerId, age: Age) {
    let id = state.edifice_cards[age.index()].expect("the Age has an Edifice");
    let registry = std::sync::Arc::clone(&state.edifice);
    for effect in &registry.get(id).reward {
        if is_scoring(effect) {
            state
                .player_mut(player)
                .edifice
                .scoring
                .push(effect.clone());
            continue;
        }
        let deferred = crate::apply::apply_immediate(state, player, effect);
        assert!(deferred.is_none(), "Edifice reward {effect:?} is deferred");
    }
}

/// Rewards scored at game end.
fn is_scoring(effect: &Effect) -> bool {
    matches!(
        effect,
        Effect::VictoryPoints(_)
            | Effect::PointsPer { .. }
            | Effect::PointsPerBrownGreySet(_)
            | Effect::PointsPerDistinctColor(_)
            | Effect::CopyGuild
    )
}

/// Whether `player` can pay `penalty` in full; if not they take a Debt token.
pub fn can_pay_penalty(state: &GameState, player: PlayerId, penalty: Penalty) -> bool {
    let p = state.player(player);
    match penalty {
        Penalty::Coins(coins) => p.coins >= coins,
        Penalty::RemoveCard(color) => p
            .built_cards
            .iter()
            .any(|id| state.card_def(id).color == color),
        Penalty::LoseVictoryTokens(n) => p.victory_token_count() >= n,
    }
}

/// Apply `age`'s penalty when its Edifice is unfinished. Coins are paid at
/// once; a card or tokens to return become decisions. A player who cannot
/// pay the full penalty loses nothing and takes a Debt token of the Age
/// instead. Returns whether any decision is pending.
pub fn apply_penalties(state: &mut GameState, age: Age) -> bool {
    let Some(id) = state.edifice_cards[age.index()] else {
        return false;
    };
    if is_constructed(state, age) {
        return false;
    }
    let penalty = state.edifice.get(id).penalty;
    let mut decisions = false;
    for player in 0..state.num_players() as PlayerId {
        if state.player(player).edifice.pawns[age.index()] > 0 {
            continue;
        }
        let able = can_pay_penalty(state, player, penalty);
        let p = state.player_mut(player);
        if !able {
            p.edifice.debts[age.index()] += 1;
            continue;
        }
        match penalty {
            Penalty::Coins(coins) => p.coins -= coins,
            Penalty::RemoveCard(color) => p.decisions.push(Decision::RemoveCard(color)),
            Penalty::LoseVictoryTokens(n) => p.decisions.push(Decision::LoseVictoryTokens(n)),
        }
        decisions |= !matches!(penalty, Penalty::Coins(_));
    }
    decisions
}
