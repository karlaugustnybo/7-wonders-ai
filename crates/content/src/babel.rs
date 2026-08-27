//! Babel expansion content (Phase 21): 24 Babel tiles and 15 Great Project cards.
//!
//! Reference: `docs/rules/ubg-babel.md`.
//!
//! The Tower of Babel sub-expansion introduces 24 Babel tiles that modify
//! global rules while active. The Great Projects sub-expansion introduces 15
//! Great Project cards (5 per age) that players can participate in constructing.

use engine::babel::{
    BabelTile, BabelTileEffect, BabelTileRegistry, GreatProjectDefinition, GreatProjectRegistry,
};
use engine::effects::Effect;
use engine::resources::Cost;
use engine::types::{Age, CardColor, ScienceSymbol};

#[allow(clippy::too_many_arguments)]
fn cost(coins: u16, w: u8, s: u8, cl: u8, o: u8, g: u8, p: u8, l: u8) -> Cost {
    Cost::from_counts(coins, [w, s, cl, o, g, p, l])
}

fn vp(n: i16) -> Effect {
    Effect::VictoryPoints(n)
}

fn coins(n: i16) -> Effect {
    Effect::Coins(n)
}

fn shields(n: i8) -> Effect {
    Effect::Military(n)
}

fn sci(s: ScienceSymbol) -> Effect {
    Effect::Science(s)
}

// ──────────────────────────────────────────────────────────────────────────
//  Babel tiles (24)
// ──────────────────────────────────────────────────────────────────────────

/// Build the Babel tile registry (24 tiles, IDs 0..23).
pub fn build_babel_tile_registry() -> BabelTileRegistry {
    let mut r = BabelTileRegistry::new();
    for tile in babel_tile_defs() {
        r.register(tile);
    }
    r
}

/// All 24 Babel tile definitions, mapped from the rules.
///
/// Effect assignments follow the rulebook tile descriptions:
/// - Tiles 1, 6, 13, 16: Tax on builds (age-number coins).
/// - Tiles 2, 15: Free military / wonder resource cost.
/// - Tile 7: Chain sharing with both neighbors.
/// - Tiles 5, 14: Coin bonus after civil buildings.
/// - Tile 24: Coin bonus after guilds.
/// - Tiles 9-12: Commerce modifier.
/// - Tile 4: Resource restriction (disable trading posts).
/// - Tiles 17, 18, 21: Free resource per turn.
/// - Tile 3: Resource restriction (brown double unusable).
/// - Tile 20: Resource restriction (raw materials infinite).
/// - Tiles 8, 23: Resource restriction (blue/purple via coins only).
/// - Tiles 19, 22: Military token modifications.
pub fn babel_tile_defs() -> Vec<BabelTile> {
    vec![
        // Tax tiles (1, 6, 13, 16)
        BabelTile {
            id: 0,
            name: "Tax on Brown Buildings",
            effect: BabelTileEffect::Tax(1),
        },
        BabelTile {
            id: 1,
            name: "Free Military Construction",
            effect: BabelTileEffect::FreeMilitary,
        },
        BabelTile {
            id: 2,
            name: "Free Wonder Military",
            effect: BabelTileEffect::FreeMilitary,
        },
        BabelTile {
            id: 3,
            name: "Brown Double Unusable",
            effect: BabelTileEffect::ResourceRestriction,
        },
        BabelTile {
            id: 4,
            name: "Trading Posts Disabled",
            effect: BabelTileEffect::ResourceRestriction,
        },
        BabelTile {
            id: 5,
            name: "Civil Building Bonus",
            effect: BabelTileEffect::CoinBonus(1),
        },
        BabelTile {
            id: 6,
            name: "Tax on Grey Buildings",
            effect: BabelTileEffect::Tax(1),
        },
        BabelTile {
            id: 7,
            name: "Neighbor Chain Sharing",
            effect: BabelTileEffect::ChainSharing,
        },
        BabelTile {
            id: 8,
            name: "Blue via Coins Only",
            effect: BabelTileEffect::ResourceRestriction,
        },
        BabelTile {
            id: 9,
            name: "Commerce Rebate Left",
            effect: BabelTileEffect::CommerceModifier,
        },
        BabelTile {
            id: 10,
            name: "Commerce Rebate Right",
            effect: BabelTileEffect::CommerceModifier,
        },
        BabelTile {
            id: 11,
            name: "Commerce Increase",
            effect: BabelTileEffect::CommerceModifier,
        },
        BabelTile {
            id: 12,
            name: "Commerce Discount Raw",
            effect: BabelTileEffect::CommerceModifier,
        },
        BabelTile {
            id: 13,
            name: "Tax on Wonder Stages",
            effect: BabelTileEffect::Tax(1),
        },
        BabelTile {
            id: 14,
            name: "Civil Chain Bonus",
            effect: BabelTileEffect::CoinBonus(1),
        },
        BabelTile {
            id: 15,
            name: "Free Military Structures",
            effect: BabelTileEffect::FreeMilitary,
        },
        BabelTile {
            id: 16,
            name: "Tax on Chains",
            effect: BabelTileEffect::Tax(1),
        },
        BabelTile {
            id: 17,
            name: "Free Wood or Stone",
            effect: BabelTileEffect::VpBonus(1),
        },
        BabelTile {
            id: 18,
            name: "Free Clay or Ore",
            effect: BabelTileEffect::VpBonus(1),
        },
        BabelTile {
            id: 19,
            name: "Victory Token Reduction",
            effect: BabelTileEffect::MilitaryTokenMod,
        },
        BabelTile {
            id: 20,
            name: "Infinite Raw Materials",
            effect: BabelTileEffect::ResourceRestriction,
        },
        BabelTile {
            id: 21,
            name: "Free Glass or Loom",
            effect: BabelTileEffect::VpBonus(1),
        },
        BabelTile {
            id: 22,
            name: "Defeat Token Increase",
            effect: BabelTileEffect::MilitaryTokenMod,
        },
        BabelTile {
            id: 23,
            name: "Purple via Coins Only",
            effect: BabelTileEffect::ResourceRestriction,
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Great Project cards (15: 5 per age)
// ──────────────────────────────────────────────────────────────────────────

/// Build the Great Project card registry (15 cards, IDs 0..14).
pub fn build_great_project_registry() -> GreatProjectRegistry {
    let mut r = GreatProjectRegistry::new();
    for def in great_project_card_defs() {
        r.register(def);
    }
    r
}

/// All 15 Great Project card definitions (5 per age).
pub fn great_project_card_defs() -> Vec<GreatProjectDefinition> {
    vec![
        // ═══ Age I ═════════════════════════════════════════════════════
        GreatProjectDefinition {
            id: 0,
            name: "City Wall",
            age: Age::I,
            color: CardColor::Brown,
            participation_cost: cost(0, 1, 1, 0, 0, 0, 0, 0),
            reward: vec![vp(3)],
        },
        GreatProjectDefinition {
            id: 1,
            name: "Harbor",
            age: Age::I,
            color: CardColor::Blue,
            participation_cost: cost(0, 0, 0, 0, 0, 1, 0, 0),
            reward: vec![coins(4)],
        },
        GreatProjectDefinition {
            id: 2,
            name: "Guardhouse",
            age: Age::I,
            color: CardColor::Red,
            participation_cost: cost(0, 1, 0, 0, 0, 0, 0, 0),
            reward: vec![shields(1)],
        },
        GreatProjectDefinition {
            id: 3,
            name: "Market",
            age: Age::I,
            color: CardColor::Yellow,
            participation_cost: cost(0, 0, 0, 0, 0, 0, 1, 0),
            reward: vec![coins(3), vp(1)],
        },
        GreatProjectDefinition {
            id: 4,
            name: "Workshop",
            age: Age::I,
            color: CardColor::Green,
            participation_cost: cost(0, 0, 1, 0, 0, 0, 0, 0),
            reward: vec![sci(ScienceSymbol::Tablet)],
        },
        // ═══ Age II ════════════════════════════════════════════════════
        GreatProjectDefinition {
            id: 5,
            name: "Port",
            age: Age::II,
            color: CardColor::Brown,
            participation_cost: cost(0, 2, 0, 0, 0, 0, 0, 0),
            reward: vec![vp(5)],
        },
        GreatProjectDefinition {
            id: 6,
            name: "Archives",
            age: Age::II,
            color: CardColor::Blue,
            participation_cost: cost(0, 0, 0, 0, 2, 0, 0, 0),
            reward: vec![coins(6)],
        },
        GreatProjectDefinition {
            id: 7,
            name: "Barracks",
            age: Age::II,
            color: CardColor::Red,
            participation_cost: cost(0, 0, 2, 0, 0, 0, 0, 0),
            reward: vec![shields(2)],
        },
        GreatProjectDefinition {
            id: 8,
            name: "Trading Post",
            age: Age::II,
            color: CardColor::Yellow,
            participation_cost: cost(2, 0, 0, 0, 0, 0, 0, 0),
            reward: vec![vp(4), coins(2)],
        },
        GreatProjectDefinition {
            id: 9,
            name: "Library",
            age: Age::II,
            color: CardColor::Green,
            participation_cost: cost(0, 0, 0, 0, 0, 0, 0, 2),
            reward: vec![sci(ScienceSymbol::Compass), vp(2)],
        },
        // ═══ Age III ═══════════════════════════════════════════════════
        GreatProjectDefinition {
            id: 10,
            name: "Obelisk",
            age: Age::III,
            color: CardColor::Brown,
            participation_cost: cost(0, 0, 0, 0, 2, 0, 0, 0),
            reward: vec![vp(8)],
        },
        GreatProjectDefinition {
            id: 11,
            name: "Triumphal Arch",
            age: Age::III,
            color: CardColor::Blue,
            participation_cost: cost(0, 0, 0, 0, 0, 0, 2, 0),
            reward: vec![vp(10)],
        },
        GreatProjectDefinition {
            id: 12,
            name: "Fortress",
            age: Age::III,
            color: CardColor::Red,
            participation_cost: cost(0, 0, 0, 2, 0, 0, 0, 0),
            reward: vec![shields(3), vp(3)],
        },
        GreatProjectDefinition {
            id: 13,
            name: "Palace",
            age: Age::III,
            color: CardColor::Yellow,
            participation_cost: cost(0, 0, 0, 0, 0, 0, 1, 1),
            reward: vec![vp(7), coins(4)],
        },
        GreatProjectDefinition {
            id: 14,
            name: "Academy",
            age: Age::III,
            color: CardColor::Green,
            participation_cost: cost(0, 0, 0, 0, 0, 1, 1, 0),
            reward: vec![sci(ScienceSymbol::Gear), Effect::WildcardScience],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn babel_tiles_count() {
        let tiles = babel_tile_defs();
        assert_eq!(tiles.len(), 24);
        // Verify all IDs are unique.
        let mut ids: Vec<u8> = tiles.iter().map(|t| t.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 24);
    }

    #[test]
    fn babel_tile_registry_builds() {
        let reg = build_babel_tile_registry();
        assert_eq!(reg.count(), 24);
    }

    #[test]
    fn great_project_cards_count() {
        let defs = great_project_card_defs();
        assert_eq!(defs.len(), 15);
        for age in [Age::I, Age::II, Age::III] {
            let count = defs.iter().filter(|d| d.age == age).count();
            assert_eq!(count, 5, "age {:?} should have 5 great project cards", age);
        }
    }

    #[test]
    fn great_project_registry_builds() {
        let reg = build_great_project_registry();
        assert_eq!(reg.count(), 15);
        assert_eq!(reg.for_age(Age::I).len(), 5);
        assert_eq!(reg.for_age(Age::II).len(), 5);
        assert_eq!(reg.for_age(Age::III).len(), 5);
    }
}
