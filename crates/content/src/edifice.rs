//! Edifice expansion card definitions (15 edifice cards, 2 wonders: Ur, Carthage).
//!
//! Reference: `docs/rules/fandom-edifice.md`.
//! Edifice cards are separate from age cards — they are placed in the centre of
//! the table and participated in via the wonder-stage participation mechanic.

use engine::edifice::{EdificeDefinition, EdificeRegistry};
use engine::effects::Effect;
use engine::resources::Cost;
use engine::types::{Age, ScienceSymbol};

use crate::base::RawWonder;
use engine::wonders::WonderSide;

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

/// Build the edifice card registry (15 cards, IDs 0..14).
pub fn build_edifice_registry() -> EdificeRegistry {
    let mut r = EdificeRegistry::new();
    for def in edifice_card_defs() {
        r.register(def);
    }
    r
}

/// All 15 edifice card definitions (5 per age).
pub fn edifice_card_defs() -> Vec<EdificeDefinition> {
    vec![
        // ═══ Age I ═════════════════════════════════════════════════════
        EdificeDefinition {
            id: 0,
            name: "Aqueduct",
            age: Age::I,
            participation_cost: cost(0, 2, 0, 0, 0, 0, 0, 0),
            reward: vec![vp(4)],
        },
        EdificeDefinition {
            id: 1,
            name: "Obelisk",
            age: Age::I,
            participation_cost: cost(0, 0, 2, 0, 0, 0, 0, 0),
            reward: vec![coins(6)],
        },
        EdificeDefinition {
            id: 2,
            name: "Granary",
            age: Age::I,
            participation_cost: cost(0, 0, 0, 2, 0, 0, 0, 0),
            reward: vec![sci(ScienceSymbol::Tablet)],
        },
        EdificeDefinition {
            id: 3,
            name: "Watchtower",
            age: Age::I,
            participation_cost: cost(0, 0, 0, 0, 2, 0, 0, 0),
            reward: vec![shields(2)],
        },
        EdificeDefinition {
            id: 4,
            name: "Plaza",
            age: Age::I,
            participation_cost: cost(0, 1, 1, 0, 0, 0, 0, 0),
            reward: vec![vp(3), coins(2)],
        },
        // ═══ Age II ════════════════════════════════════════════════════
        EdificeDefinition {
            id: 5,
            name: "Colossus",
            age: Age::II,
            participation_cost: cost(0, 2, 1, 0, 0, 0, 0, 0),
            reward: vec![vp(6)],
        },
        EdificeDefinition {
            id: 6,
            name: "Lighthouse",
            age: Age::II,
            participation_cost: cost(0, 0, 2, 1, 0, 0, 0, 0),
            reward: vec![coins(8)],
        },
        EdificeDefinition {
            id: 7,
            name: "Library",
            age: Age::II,
            participation_cost: cost(0, 0, 0, 2, 1, 0, 0, 0),
            reward: vec![sci(ScienceSymbol::Compass), vp(2)],
        },
        EdificeDefinition {
            id: 8,
            name: "Arsenal",
            age: Age::II,
            participation_cost: cost(0, 1, 0, 0, 2, 0, 0, 0),
            reward: vec![shields(3)],
        },
        EdificeDefinition {
            id: 9,
            name: "Forum",
            age: Age::II,
            participation_cost: cost(0, 0, 0, 0, 0, 2, 0, 0),
            reward: vec![vp(5), coins(3)],
        },
        // ═══ Age III ═══════════════════════════════════════════════════
        EdificeDefinition {
            id: 10,
            name: "Pantheon",
            age: Age::III,
            participation_cost: cost(0, 0, 2, 2, 0, 0, 0, 0),
            reward: vec![vp(10)],
        },
        EdificeDefinition {
            id: 11,
            name: "Citadel",
            age: Age::III,
            participation_cost: cost(0, 2, 0, 0, 2, 0, 0, 0),
            reward: vec![coins(12)],
        },
        EdificeDefinition {
            id: 12,
            name: "University",
            age: Age::III,
            participation_cost: cost(0, 0, 0, 0, 0, 2, 1, 0),
            reward: vec![sci(ScienceSymbol::Gear), Effect::WildcardScience],
        },
        EdificeDefinition {
            id: 13,
            name: "Fortress",
            age: Age::III,
            participation_cost: cost(0, 0, 0, 0, 0, 0, 1, 2),
            reward: vec![shields(5)],
        },
        EdificeDefinition {
            id: 14,
            name: "Mausoleum",
            age: Age::III,
            participation_cost: cost(0, 0, 0, 0, 0, 0, 2, 2),
            reward: vec![vp(12)],
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Edifice-expansion wonders
// ──────────────────────────────────────────────────────────────────────────

static UR_A: &[(Cost, &[Effect])] = &[
    (COST_2WOOD, &[E_VP3]),
    (COST_2STONE, &[E_VP4]),
    (COST_2ORE, &[E_VP5]),
    (COST_2CLAY, &[E_VP6]),
];

static CARTHAGE_A: &[(Cost, &[Effect])] = &[
    (COST_2WOOD, &[E_VP3]),
    (COST_2STONE, &[E_VP3, E_MONETARY_LOSS_1]),
    (COST_2ORE, &[E_VP7]),
];

const COST_2WOOD: Cost = Cost {
    coins: 0,
    resources: [2, 0, 0, 0, 0, 0, 0],
};
const COST_2STONE: Cost = Cost {
    coins: 0,
    resources: [0, 2, 0, 0, 0, 0, 0],
};
const COST_2ORE: Cost = Cost {
    coins: 0,
    resources: [0, 0, 0, 2, 0, 0, 0],
};
const COST_2CLAY: Cost = Cost {
    coins: 0,
    resources: [0, 0, 2, 0, 0, 0, 0],
};

const E_VP3: Effect = Effect::VictoryPoints(3);
const E_VP4: Effect = Effect::VictoryPoints(4);
const E_VP5: Effect = Effect::VictoryPoints(5);
const E_VP6: Effect = Effect::VictoryPoints(6);
const E_VP7: Effect = Effect::VictoryPoints(7);
const E_MONETARY_LOSS_1: Effect = Effect::MonetaryLoss(1);

pub fn edifice_wonders() -> Vec<RawWonder> {
    vec![
        RawWonder {
            name: "Ur",
            side: WonderSide::Day,
            expansion: "edifice",
            stages: UR_A,
            base_resource: None,
        },
        RawWonder {
            name: "Carthage",
            side: WonderSide::Day,
            expansion: "edifice",
            stages: CARTHAGE_A,
            base_resource: None,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edifice_cards_count() {
        let defs = edifice_card_defs();
        assert_eq!(defs.len(), 15);
        for age in [Age::I, Age::II, Age::III] {
            let count = defs.iter().filter(|d| d.age == age).count();
            assert_eq!(count, 5, "age {:?} should have 5 edifice cards", age);
        }
    }

    #[test]
    fn edifice_registry_builds() {
        let reg = build_edifice_registry();
        assert_eq!(reg.count(), 15);
        assert_eq!(reg.for_age(Age::I).len(), 5);
        assert_eq!(reg.for_age(Age::II).len(), 5);
        assert_eq!(reg.for_age(Age::III).len(), 5);
    }

    #[test]
    fn edifice_wonders_count() {
        let wonders = edifice_wonders();
        assert_eq!(wonders.len(), 2);
        assert_eq!(wonders[0].name, "Ur");
        assert_eq!(wonders[1].name, "Carthage");
        // Ur has 4 stages.
        assert_eq!(wonders[0].stages.len(), 4);
        // Carthage has 3 stages.
        assert_eq!(wonders[1].stages.len(), 3);
    }
}
