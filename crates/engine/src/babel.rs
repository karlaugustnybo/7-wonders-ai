//! Babel expansion definitions (Phase 21).
//!
//! The Babel expansion has two sub-expansions:
//!
//! - **Tower of Babel**: 24 Babel tiles drafted at game start. Players may
//!   discard a card to build a tile onto the communal Babel board. Tiles
//!   modify the rules globally while active. End-game scoring rewards
//!   players for tiles they built.
//! - **Great Projects**: 15 Great Project cards (5 per age). One is drawn
//!   per age and placed in the centre. Players may participate when they
//!   build a card of the matching colour, paying a participation cost and
//!   taking a token. At age end, success (all tokens taken) grants rewards;
//!   failure (tokens remain) penalises non-participants.
//!
//! Reference: `docs/rules/ubg-babel.md`.

use crate::effects::Effect;
use crate::resources::Cost;
use crate::types::{Age, CardColor};

// ──────────────────────────────────────────────────────────────────────────
//  Babel tiles (Tower of Babel)
// ──────────────────────────────────────────────────────────────────────────

/// Simplified effect category for a Babel tile. The full expansion has
/// fine-grained rule modifications; this simplified version tracks tiles as
/// flags so the engine knows which tiles are active without implementing every
/// rule modification.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BabelTileEffect {
    /// Force all players to pay a tax (in coins) equal to the current age
    /// number when building matching structures.
    Tax(i16),
    /// Ignore the resource cost of military structures and wonder stages
    /// (coins still required).
    FreeMilitary,
    /// Both neighbours' buildings may be used for free-chain construction.
    ChainSharing,
    /// Modify commerce rules (rebates/increases on neighbour purchases).
    CommerceModifier,
    /// Restrict resource production (e.g. brown double cards unusable).
    ResourceRestriction,
    /// Flat victory-point bonus granted at game end.
    VpBonus(i16),
    /// Coin bonus granted when conditions are met.
    CoinBonus(i16),
    /// Modify military victory/defeat token values.
    MilitaryTokenMod,
}

/// A single Babel tile definition.
#[derive(Clone, Copy, Debug)]
pub struct BabelTile {
    pub id: u8,
    pub name: &'static str,
    pub effect: BabelTileEffect,
}

/// Registry mapping Babel tile IDs to definitions.
#[derive(Clone, Debug, Default)]
pub struct BabelTileRegistry {
    tiles: Vec<BabelTile>,
}

impl BabelTileRegistry {
    pub fn new() -> BabelTileRegistry {
        BabelTileRegistry::default()
    }

    pub fn register(&mut self, tile: BabelTile) {
        let id = tile.id as usize;
        if id >= self.tiles.len() {
            self.tiles.resize(
                id + 1,
                BabelTile {
                    id: 0,
                    name: "",
                    effect: BabelTileEffect::VpBonus(0),
                },
            );
        }
        self.tiles[id] = tile;
    }

    pub fn get(&self, id: u8) -> &BabelTile {
        &self.tiles[id as usize]
    }

    pub fn count(&self) -> usize {
        self.tiles.len()
    }

    /// All tile IDs in registration order.
    pub fn all_ids(&self) -> Vec<u8> {
        self.tiles.iter().map(|t| t.id).collect()
    }
}

// ──────────────────────────────────────────────────────────────────────────
//  Great Project cards
// ──────────────────────────────────────────────────────────────────────────

/// A Great Project card definition.
#[derive(Clone, Debug)]
pub struct GreatProjectDefinition {
    pub id: u8,
    pub name: &'static str,
    pub age: Age,
    /// Building a card of this colour allows participation.
    pub color: CardColor,
    /// Resources/coins required to participate (paid in addition to the
    /// building cost when the player opts in).
    pub participation_cost: Cost,
    /// Reward granted to each participant when the project succeeds (all
    /// participation tokens taken).
    pub reward: Vec<Effect>,
}

/// Registry mapping Great Project IDs to definitions.
#[derive(Clone, Debug, Default)]
pub struct GreatProjectRegistry {
    defs: Vec<GreatProjectDefinition>,
}

impl GreatProjectRegistry {
    pub fn new() -> GreatProjectRegistry {
        GreatProjectRegistry::default()
    }

    pub fn register(&mut self, def: GreatProjectDefinition) {
        let id = def.id as usize;
        if id >= self.defs.len() {
            self.defs.resize(
                id + 1,
                GreatProjectDefinition {
                    id: 0,
                    name: "",
                    age: Age::I,
                    color: CardColor::Brown,
                    participation_cost: Cost::free(),
                    reward: Vec::new(),
                },
            );
        }
        self.defs[id] = def;
    }

    pub fn get(&self, id: u8) -> &GreatProjectDefinition {
        &self.defs[id as usize]
    }

    /// All Great Project card IDs belonging to `age`, in registration order.
    pub fn for_age(&self, age: Age) -> Vec<u8> {
        self.defs
            .iter()
            .filter(|d| d.age == age && !d.name.is_empty())
            .map(|d| d.id)
            .collect()
    }

    pub fn count(&self) -> usize {
        self.defs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn babel_tile_registry() {
        let mut r = BabelTileRegistry::new();
        r.register(BabelTile {
            id: 0,
            name: "Test",
            effect: BabelTileEffect::VpBonus(2),
        });
        assert_eq!(r.count(), 1);
        assert_eq!(r.get(0).name, "Test");
    }

    #[test]
    fn great_project_registry() {
        let mut r = GreatProjectRegistry::new();
        r.register(GreatProjectDefinition {
            id: 0,
            name: "Test",
            age: Age::I,
            color: CardColor::Blue,
            participation_cost: Cost::free(),
            reward: vec![Effect::VictoryPoints(4)],
        });
        assert_eq!(r.count(), 1);
        assert_eq!(r.for_age(Age::I).len(), 1);
        assert_eq!(r.for_age(Age::II).len(), 0);
    }
}
