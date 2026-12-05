//! Cities expansion card definitions (27 black cards, 3 guilds, 2 wonders).
//!
//! Reference: `docs/rules/ubg-cities.md`.
//! All cards have `expansion = "cities"`.

use engine::effects::Effect;
use engine::resources::Cost;
use engine::types::{Age, CardColor, Direction, Target};

use crate::base::RawCard;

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

fn pp(target: Target, cat: engine::types::CardCategory, mult: i8) -> Effect {
    Effect::PointsPer {
        target,
        category: cat,
        multiplier: mult,
    }
}

pub fn cities_cards() -> Vec<RawCard> {
    vec![
        // ═══ Age I — Black cards ══════════════════════════════════════════
        RawCard {
            name: "Pigeon Loft",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 1, 0, 1, 0, 0),
            effects: vec![Effect::MaskScience],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Militia",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 1, 0, 0, 0, 1),
            effects: vec![shields(2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Hideout",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 1, 0, 0, 0, 1),
            effects: vec![vp(2), Effect::MonetaryLoss(1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Gambling Den",
            age: Age::I,
            color: CardColor::Black,
            cost: free(),
            effects: vec![Effect::Coins(6)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Clandestine Dock West",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 0, 1),
            effects: vec![Effect::CommercialRebate {
                direction: Direction::Left,
            }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Clandestine Dock East",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 0, 1),
            effects: vec![Effect::CommercialRebate {
                direction: Direction::Right,
            }],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Secret Warehouse",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 0, 0),
            effects: vec![Effect::ProduceMissing],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Black Market",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 0),
            effects: vec![Effect::ProduceMissing],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Architect Cabinet",
            age: Age::I,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 0, 1),
            effects: vec![Effect::FreeWonderStages],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        // ═══ Age II — Black cards ════════════════════════════════════════
        RawCard {
            name: "Spy Ring",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 0, 1),
            effects: vec![Effect::MaskScience, Effect::MaskScience],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Mercenaries",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 1),
            effects: vec![shields(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Lair",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 1),
            effects: vec![vp(3), Effect::MonetaryLoss(2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Gambling House",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 1),
            effects: vec![Effect::Coins(9)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Residence",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 1),
            effects: vec![vp(3), Effect::Diplomacy],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Sepulcher",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 1),
            effects: vec![vp(2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Villa",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 0, 1, 1),
            effects: vec![vp(4), Effect::Diplomacy],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Smugglers' Wharf",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 0, 1),
            effects: vec![
                Effect::CommercialRebate {
                    direction: Direction::Left,
                },
                Effect::CommercialRebate {
                    direction: Direction::Right,
                },
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Hidden Cache",
            age: Age::II,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 0, 1),
            effects: vec![Effect::ProduceMissing],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        // ═══ Age III — Black cards ════════════════════════════════════════
        RawCard {
            name: "Torture Chamber",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![
                Effect::MaskScience,
                Effect::MaskScience,
                Effect::MaskScience,
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Contingent",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![shields(5)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Brotherhood",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(4), Effect::MonetaryLoss(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Consulate",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(4), Effect::Diplomacy],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Embassy",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(5), Effect::Diplomacy],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Cenotaph",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Builders' Union",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(4)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Tribute",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(5), Effect::MonetaryLoss(2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Treasury",
            age: Age::III,
            color: CardColor::Black,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![Effect::Coins(9), vp(4)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        // ═══ Age III — Cities Guilds ══════════════════════════════════════
        RawCard {
            name: "Counterfeiters Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![vp(5), Effect::MonetaryLoss(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "cities",
        },
        RawCard {
            name: "Guild Of Shadows",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![pp(
                Target::Neighbours,
                engine::types::CardCategory::Black,
                1,
            )],
            chains_to: &[],
            chains_from: &[],
            copies: &[4],
            expansion: "cities",
        },
        RawCard {
            name: "Mourners Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![],
            chains_to: &[],
            chains_from: &[],
            copies: &[5],
            expansion: "cities",
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Cities-expansion wonders
// ──────────────────────────────────────────────────────────────────────────

use crate::base::RawWonder;
use engine::wonders::WonderSide;

static PETRA_A: &[(Cost, &[Effect])] = &[
    (FREE_COST, &[E_VP3]),
    (COST_7COINS, &[E_VP7]),
    (FREE_COST, &[E_VP7]),
];

static BYZANTIUM_A: &[(Cost, &[Effect])] = &[
    (FREE_COST, &[E_VP3]),
    (FREE_COST, &[E_DIPLO, E_VP2]),
    (FREE_COST, &[E_VP7]),
];

const FREE_COST: Cost = Cost {
    coins: 0,
    resources: [0; 7],
};
const COST_7COINS: Cost = Cost {
    coins: 7,
    resources: [0; 7],
};

const E_VP2: Effect = Effect::VictoryPoints(2);
const E_VP3: Effect = Effect::VictoryPoints(3);
const E_VP7: Effect = Effect::VictoryPoints(7);
const E_DIPLO: Effect = Effect::Diplomacy;

pub fn cities_wonders() -> Vec<RawWonder> {
    vec![
        RawWonder {
            name: "Petra",
            side: WonderSide::Day,
            expansion: "cities",
            stages: PETRA_A,
            base_resource: None,
        },
        RawWonder {
            name: "Byzantium",
            side: WonderSide::Day,
            expansion: "cities",
            stages: BYZANTIUM_A,
            base_resource: None,
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Cities-expansion bonus leaders
// ──────────────────────────────────────────────────────────────────────────

use engine::leaders::{LeaderDefinition, LeaderEffect, LeaderRegistry};
use engine::types::LeaderId;

pub fn build_cities_leader_registry() -> LeaderRegistry {
    let mut r = LeaderRegistry::new();
    r.register(LeaderDefinition {
        id: LeaderId(36),
        name: "Berenice",
        cost: 2,
        effect: LeaderEffect::Standard(vec![]),
    });
    r.register(LeaderDefinition {
        id: LeaderId(37),
        name: "Caligula",
        cost: 3,
        effect: LeaderEffect::Standard(vec![]),
    });
    r.register(LeaderDefinition {
        id: LeaderId(38),
        name: "Diocletian",
        cost: 2,
        effect: LeaderEffect::CoinsPerYellowBuilt(2),
    });
    r.register(LeaderDefinition {
        id: LeaderId(39),
        name: "Darius",
        cost: 4,
        effect: LeaderEffect::VpPerCard {
            category: engine::types::CardCategory::Black,
            multiplier: 1,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(40),
        name: "Aspasia",
        cost: 3,
        effect: LeaderEffect::Standard(vec![Effect::Diplomacy, vp(2)]),
    });
    r.register(LeaderDefinition {
        id: LeaderId(41),
        name: "Semiramis",
        cost: 4,
        effect: LeaderEffect::Standard(vec![]),
    });
    r
}
