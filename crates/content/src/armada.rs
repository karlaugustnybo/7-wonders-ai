//! Armada expansion card definitions (24 age cards, 1 wonder: Siracusa).
//!
//! Reference: `docs/rules/ubg-armada.md`.
//! All cards have `expansion = "armada"`.

use engine::effects::Effect;
use engine::resources::Cost;
use engine::types::{Age, CardColor, Direction, ExtendedDirection, IslandLevel, ScienceSymbol};

use crate::base::{RawCard, RawWonder};
use engine::wonders::WonderSide;

#[allow(clippy::too_many_arguments)]
fn c(coins: u16, w: u8, s: u8, cl: u8, o: u8, g: u8, p: u8, l: u8) -> Cost {
    Cost::from_counts(coins, [w, s, cl, o, g, p, l])
}

fn free() -> Cost {
    Cost::free()
}

fn vp(n: i16) -> Effect {
    Effect::VictoryPoints(n)
}

fn shields(n: i8) -> Effect {
    Effect::Military(n)
}

fn naval_shields(n: i8) -> Effect {
    Effect::NavalShields(n)
}

fn coins(n: i16) -> Effect {
    Effect::Coins(n)
}

fn sci(s: ScienceSymbol) -> Effect {
    Effect::Science(s)
}

pub fn armada_cards() -> Vec<RawCard> {
    vec![
        // ═══ Age I — Red ════════════════════════════════════════════════
        RawCard {
            name: "Dock",
            age: Age::I,
            color: CardColor::Red,
            cost: c(0, 1, 0, 0, 1, 0, 0, 0),
            effects: vec![
                shields(1),
                Effect::Boarding {
                    direction: ExtendedDirection::RightRight,
                },
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Coastal Defenses",
            age: Age::I,
            color: CardColor::Red,
            cost: c(0, 1, 1, 0, 0, 0, 0, 0),
            effects: vec![naval_shields(1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age I — Yellow ═════════════════════════════════════════════
        RawCard {
            name: "Eastern Emporium",
            age: Age::I,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![Effect::CommercialRebate {
                direction: Direction::Right,
            }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Pirate Cache",
            age: Age::I,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![coins(3), Effect::PirateTax],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age I — Blue ═══════════════════════════════════════════════
        RawCard {
            name: "Shipyard",
            age: Age::I,
            color: CardColor::Blue,
            cost: c(0, 1, 0, 1, 0, 0, 0, 0),
            effects: vec![Effect::AdvanceFleet { color: None }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Construction Yard",
            age: Age::I,
            color: CardColor::Blue,
            cost: c(0, 0, 1, 0, 1, 0, 0, 0),
            effects: vec![Effect::AdvanceFleet { color: None }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age I — Green ═══════════════════════════════════════════════
        RawCard {
            name: "Steersmen's Academy",
            age: Age::I,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 0, 0, 0, 1),
            effects: vec![
                Effect::DrawIsland {
                    level: IslandLevel::One,
                },
                sci(ScienceSymbol::Tablet),
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Explorer's Office",
            age: Age::I,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 0, 1, 0, 0),
            effects: vec![Effect::ScienceMostOwned],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age II — Red ═══════════════════════════════════════════════
        RawCard {
            name: "Quay",
            age: Age::II,
            color: CardColor::Red,
            cost: c(0, 1, 0, 1, 1, 0, 0, 0),
            effects: vec![
                shields(2),
                Effect::Boarding {
                    direction: ExtendedDirection::LeftLeft,
                },
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Fortified Port",
            age: Age::II,
            color: CardColor::Red,
            cost: c(0, 1, 0, 0, 2, 0, 0, 0),
            effects: vec![naval_shields(2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age II — Yellow ════════════════════════════════════════════
        RawCard {
            name: "Western Emporium",
            age: Age::II,
            color: CardColor::Yellow,
            cost: c(0, 0, 0, 0, 0, 1, 0, 1),
            effects: vec![Effect::CommercialRebate {
                direction: Direction::Left,
            }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Pirate Lair",
            age: Age::II,
            color: CardColor::Yellow,
            cost: c(0, 0, 0, 0, 0, 1, 1, 0),
            effects: vec![coins(6), Effect::PirateTax],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age II — Blue ═══════════════════════════════════════════════
        RawCard {
            name: "Drydock Hangar",
            age: Age::II,
            color: CardColor::Blue,
            cost: c(0, 2, 0, 0, 0, 1, 0, 0),
            effects: vec![Effect::AdvanceFleet { color: None }, vp(2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Captaincy",
            age: Age::II,
            color: CardColor::Blue,
            cost: c(0, 0, 0, 2, 0, 0, 1, 0),
            effects: vec![Effect::AdvanceFleet { color: None }, vp(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age II — Green ═════════════════════════════════════════════
        RawCard {
            name: "Maproom",
            age: Age::II,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 2, 1, 0, 0),
            effects: vec![
                Effect::DrawIsland {
                    level: IslandLevel::Two,
                },
                sci(ScienceSymbol::Compass),
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Society of Navigators",
            age: Age::II,
            color: CardColor::Green,
            cost: c(0, 0, 0, 2, 0, 0, 0, 1),
            effects: vec![Effect::ScienceMostOwned],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age III — Red ═══════════════════════════════════════════════
        RawCard {
            name: "Jetty",
            age: Age::III,
            color: CardColor::Red,
            cost: c(0, 1, 0, 0, 2, 0, 0, 1),
            effects: vec![
                shields(3),
                Effect::Boarding {
                    direction: ExtendedDirection::RightRight,
                },
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Coastal Fortifications",
            age: Age::III,
            color: CardColor::Red,
            cost: c(0, 0, 1, 0, 2, 1, 0, 0),
            effects: vec![naval_shields(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age III — Yellow ═══════════════════════════════════════════
        RawCard {
            name: "Customs Office",
            age: Age::III,
            color: CardColor::Yellow,
            cost: c(0, 0, 2, 0, 0, 0, 1, 0),
            effects: vec![Effect::PointsPerCommercialLevel { multiplier: 2 }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Pirate Brotherhood",
            age: Age::III,
            color: CardColor::Yellow,
            cost: c(0, 0, 0, 0, 2, 1, 0, 1),
            effects: vec![vp(4), Effect::PirateTax],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age III — Blue ═════════════════════════════════════════════
        RawCard {
            name: "Naval Ministry",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 2, 0, 0, 0, 1, 1, 0),
            effects: vec![Effect::AdvanceFleet { color: None }, vp(4)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Admiralty",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 0, 0, 2, 1, 0, 1, 1),
            effects: vec![Effect::AdvanceFleet { color: None }, vp(5)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        // ═══ Age III — Green ═════════════════════════════════════════════
        RawCard {
            name: "Naval Archives",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 2, 0, 0, 0, 1, 0, 1),
            effects: vec![
                Effect::DrawIsland {
                    level: IslandLevel::Three,
                },
                sci(ScienceSymbol::Gear),
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
        RawCard {
            name: "Captain's Circle",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 2, 1, 1, 0),
            effects: vec![Effect::ScienceMostOwned],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "armada",
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Armada-expansion wonders
// ──────────────────────────────────────────────────────────────────────────

static SIRACUSA_A: &[(Cost, &[Effect])] = &[
    (COST_2WOOD, &[E_VP3]),
    (COST_2STONE, &[E_ADVANCE_FLEET]),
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

const E_VP3: Effect = Effect::VictoryPoints(3);
const E_VP7: Effect = Effect::VictoryPoints(7);
const E_ADVANCE_FLEET: Effect = Effect::AdvanceFleet { color: None };

pub fn armada_wonders() -> Vec<RawWonder> {
    vec![RawWonder {
        name: "Siracusa",
        side: WonderSide::Day,
        expansion: "armada",
        stages: SIRACUSA_A,
        base_resource: None,
    }]
}
