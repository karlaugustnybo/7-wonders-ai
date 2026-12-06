//! Player-visible observation (spec sections 20, 21).
//!
//! The neural network must receive an [`Observation`], never the raw
//! [`GameState`]: hidden information (other players' hands) must not leak.
//!
//! v0.1 keeps the observation *structural* and human-inspectable. Phase 10
//! freezes a versioned tensor schema (`observation_schema_v1`) on top of this.

use crate::state::GameState;
use crate::types::{Age, CardId, PlayerId, WonderId};

/// One player's public tableau as seen by an observer.
#[derive(Clone, Debug, Default)]
pub struct PublicPlayerView {
    pub wonder: WonderId,
    pub wonder_stages_built: u8,
    pub wonder_stages_total: u8,
    pub coins: u16,
    pub military_strength: i16,
    pub military_tokens: i16,
    pub built_cards: Vec<CardId>,
    pub science_counts: [u8; 3],
    pub science_wildcards: u8,

    // ---- Expansion state (all zero/empty for base-only games) ----
    /// Leaders still in hand (not yet recruited). Only the *count* is public;
    /// the leader identities are hidden from other players.
    pub leader_hand_size: u8,
    /// Leaders recruited (played to the table). Identities are public.
    pub recruited_leader_ids: Vec<u32>,
    /// Cities expansion: accumulated debt tokens worth -1 VP each.
    pub debt_tokens_1: u8,
    /// Cities expansion: accumulated debt tokens worth -5 VP each.
    pub debt_tokens_5: u8,
    /// Cities expansion: diplomacy tokens available (skip next conflict).
    pub diplomacy_tokens: u8,
    /// Cities expansion: mask symbols (copy a neighbour's science symbol).
    pub mask_symbols: u8,
    /// Armada expansion: fleet positions `[red, yellow, blue, green]`.
    pub fleets: [u8; 4],
    /// Armada expansion: points from naval conflict tokens.
    pub naval_points: i16,
    /// Armada expansion: Island cards owned.
    pub islands: u8,
    /// Edifice expansion: participation pawns held, per Age.
    pub edifice_pawns: [u8; 3],
    /// Edifice expansion: Edifice Debt tokens, per Age.
    pub edifice_debts: [u8; 3],
    /// Babel expansion: Babel tiles built by the player.
    pub babel_tiles_built: u8,
}

/// The information available to `viewer`.
#[derive(Clone, Debug)]
pub struct Observation {
    pub age: Age,
    pub turn: u8,
    pub num_players: u8,
    pub viewer: PlayerId,
    pub hand: Vec<CardId>,
    pub self_view: PublicPlayerView,
    pub left_view: PublicPlayerView,
    pub right_view: PublicPlayerView,
    /// Other players (beyond neighbours), in seat order, for 5+ player games.
    pub others: Vec<PublicPlayerView>,
}

fn view_of(state: &GameState, p: PlayerId) -> PublicPlayerView {
    let ps = state.player(p);
    let wonder = state.wonder_def(ps.wonder);
    PublicPlayerView {
        wonder: ps.wonder,
        wonder_stages_built: ps.wonder_stages.built(),
        wonder_stages_total: wonder.num_stages() as u8,
        coins: ps.coins,
        military_strength: ps.military_strength,
        military_tokens: ps.military_points(),
        built_cards: ps.built_cards.iter().collect(),
        science_counts: ps.science.counts,
        science_wildcards: ps.science.wildcards,

        leader_hand_size: ps.leader_hand.len() as u8,
        recruited_leader_ids: ps.recruited_leaders.iter().map(|l| l.0).collect(),
        debt_tokens_1: ps.debt_tokens_1,
        debt_tokens_5: ps.debt_tokens_5,
        diplomacy_tokens: ps.diplomacy_tokens,
        mask_symbols: ps.mask_symbols,
        fleets: ps.armada.fleets,
        naval_points: ps.armada.naval_points,
        islands: ps.armada.islands.len() as u8,
        edifice_pawns: ps.edifice.pawns,
        edifice_debts: ps.edifice.debts,
        babel_tiles_built: ps.babel_tiles_built,
    }
}

/// Build the observation for `viewer`. Hidden hands are excluded.
pub fn observation(state: &GameState, viewer: PlayerId) -> Observation {
    let n = state.num_players() as u8;
    let left = state.left(viewer);
    let right = state.right(viewer);
    let mut others = Vec::new();
    for i in 0..n {
        if i == viewer || i == left || i == right {
            continue;
        }
        others.push(view_of(state, i));
    }
    Observation {
        age: state.age,
        turn: state.turn,
        num_players: n,
        viewer,
        hand: state.hands[viewer as usize].clone(),
        self_view: view_of(state, viewer),
        left_view: view_of(state, left),
        right_view: view_of(state, right),
        others,
    }
}
