//! Cities expansion: 42 Black cards (14 per Age) and the Petra and
//! Byzantium boards, Second Edition.
//!
//! Sources: the card list and costs read from scans of the Second Edition
//! cards, cross-checked against the play.7wonders-online card database and
//! the fandom wiki; effects follow the official "Description of New Effects"
//! sheet (`docs/rules/official/`). Every card is Black, one copy, used from 3
//! players, with no chains. The promo guilds live in `base.rs`.

use engine::effects::Effect;
use engine::resources::Cost;
use engine::types::{Age, CardCategory, CardColor, Direction, Target};

use crate::base::RawCard;

#[allow(clippy::too_many_arguments)]
const fn c(coins: u16, w: u8, s: u8, cl: u8, o: u8, g: u8, p: u8, l: u8) -> Cost {
    Cost {
        coins,
        resources: [w, s, cl, o, g, p, l],
    }
}

fn vp(n: i16) -> Effect {
    Effect::VictoryPoints(n)
}

fn loss(n: i16) -> Effect {
    Effect::MonetaryLoss(n)
}

fn per_victory(age: Option<Age>, points: i8) -> Effect {
    Effect::PointsPerVictoryToken {
        target: Target::Self_,
        age,
        points,
    }
}

fn black(name: &'static str, age: Age, cost: Cost, effects: Vec<Effect>) -> RawCard {
    RawCard {
        name,
        age,
        color: CardColor::Black,
        cost,
        effects,
        chains_to: &[],
        chains_from: &[],
        copies: &[3],
        expansion: "cities",
    }
}

pub fn cities_cards() -> Vec<RawCard> {
    use Age::{I, II, III};
    use Effect::*;
    vec![
        // Age I
        black(
            "Smuggler's Cache",
            I,
            c(0, 0, 0, 0, 0, 0, 0, 0),
            vec![StartingResourceRebate],
        ),
        black(
            "West Clandestine Wharf",
            I,
            c(1, 0, 0, 0, 0, 0, 0, 0),
            vec![CommercialRebate {
                direction: Direction::Left,
            }],
        ),
        black(
            "East Clandestine Wharf",
            I,
            c(1, 0, 0, 0, 0, 0, 0, 0),
            vec![CommercialRebate {
                direction: Direction::Right,
            }],
        ),
        black(
            "Secret Warehouse",
            I,
            c(2, 0, 0, 0, 0, 0, 0, 0),
            vec![ProduceExtraOwned],
        ),
        black("City Gates", I, c(1, 1, 0, 0, 0, 0, 0, 0), vec![vp(4)]),
        black(
            "Customs",
            I,
            c(0, 0, 0, 0, 0, 0, 0, 0),
            vec![vp(4), CoinsToOthers(1)],
        ),
        black(
            "Dive",
            I,
            c(0, 0, 0, 0, 0, 0, 0, 0),
            vec![Coins(6), CoinsToNeighbours(1)],
        ),
        black(
            "Opium Stash",
            I,
            c(0, 0, 0, 0, 0, 0, 0, 0),
            vec![Coins(3), loss(1)],
        ),
        black(
            "Hideout",
            I,
            c(0, 0, 0, 0, 0, 0, 0, 0),
            vec![vp(2), loss(1)],
        ),
        black("Raider Camp", I, c(0, 0, 0, 0, 0, 0, 0, 0), vec![Raid(I)]),
        black(
            "Cells",
            I,
            c(0, 0, 0, 0, 0, 0, 0, 0),
            vec![per_victory(Some(I), 2)],
        ),
        black("Militia", I, c(3, 0, 0, 0, 0, 0, 0, 0), vec![Military(2)]),
        black(
            "Residence",
            I,
            c(0, 0, 0, 1, 0, 0, 0, 0),
            vec![vp(1), Diplomacy],
        ),
        black(
            "Pigeonhole",
            I,
            c(1, 0, 0, 0, 1, 0, 0, 0),
            vec![MaskScience],
        ),
        // Age II
        black(
            "Black Market",
            II,
            c(0, 0, 0, 0, 1, 0, 0, 1),
            vec![ProduceMissing],
        ),
        black(
            "Architect Firm",
            II,
            c(1, 0, 0, 0, 0, 0, 1, 0),
            vec![vp(2), FreeWonderStages],
        ),
        black("Tabularium", II, c(2, 1, 0, 0, 1, 0, 0, 1), vec![vp(6)]),
        black(
            "Trade Center",
            II,
            c(0, 0, 1, 1, 0, 0, 1, 0),
            vec![vp(6), CoinsToOthers(2)],
        ),
        black(
            "Gambling Den",
            II,
            c(1, 0, 0, 0, 0, 0, 0, 0),
            vec![Coins(9), CoinsToNeighbours(2)],
        ),
        black(
            "Opium Den",
            II,
            c(0, 0, 0, 0, 0, 0, 1, 0),
            vec![Coins(4), loss(3)],
        ),
        black("Lair", II, c(0, 1, 0, 0, 0, 1, 0, 0), vec![vp(3), loss(2)]),
        black(
            "Sepulcher",
            II,
            c(0, 0, 1, 0, 0, 1, 0, 1),
            vec![vp(4), MonetaryLossPerVictoryToken(1)],
        ),
        black("Raider Fort", II, c(1, 0, 0, 1, 1, 0, 0, 0), vec![Raid(II)]),
        black(
            "Guardhouse",
            II,
            c(2, 1, 0, 0, 1, 0, 0, 0),
            vec![per_victory(Some(II), 3)],
        ),
        black(
            "Mercenaries",
            II,
            c(4, 0, 0, 0, 0, 0, 1, 0),
            vec![Military(3)],
        ),
        black(
            "Consulate",
            II,
            c(0, 0, 0, 1, 0, 0, 1, 0),
            vec![vp(2), Diplomacy],
        ),
        black(
            "Band of Spies",
            II,
            c(2, 0, 1, 1, 0, 0, 0, 0),
            vec![MaskScience],
        ),
        black(
            "Forging Agency",
            II,
            c(2, 0, 0, 0, 0, 0, 0, 0),
            vec![BuildFromDiscardLast],
        ),
        // Age III
        black("Capitol", III, c(2, 0, 2, 2, 0, 1, 1, 0), vec![vp(8)]),
        black(
            "Mint",
            III,
            c(0, 2, 0, 1, 0, 1, 0, 1),
            vec![vp(8), CoinsToOthers(3)],
        ),
        black(
            "Opium Distillery",
            III,
            c(0, 1, 0, 0, 0, 1, 0, 0),
            vec![Coins(5), loss(5)],
        ),
        black(
            "Brotherhood",
            III,
            c(0, 2, 0, 0, 1, 0, 0, 1),
            vec![vp(4), loss(3)],
        ),
        black(
            "Chamber of Builders",
            III,
            c(0, 1, 0, 1, 0, 1, 1, 0),
            vec![vp(4), MonetaryLossPerWonderStage(1)],
        ),
        black(
            "Cenotaph",
            III,
            c(0, 0, 1, 2, 0, 1, 0, 1),
            vec![vp(5), MonetaryLossPerVictoryToken(1)],
        ),
        black(
            "Secret Network",
            III,
            c(0, 0, 1, 0, 0, 0, 1, 0),
            vec![
                CoinsPer {
                    target: Target::Self_,
                    category: CardCategory::Black,
                    multiplier: 1,
                },
                PointsPer {
                    target: Target::Self_,
                    category: CardCategory::Black,
                    multiplier: 1,
                },
            ],
        ),
        black(
            "Slave Market",
            III,
            c(0, 2, 0, 0, 2, 0, 0, 0),
            vec![CoinsPerVictoryToken(1), per_victory(None, 1)],
        ),
        black(
            "Raider Garrison",
            III,
            c(2, 0, 2, 0, 0, 0, 0, 1),
            vec![Raid(III)],
        ),
        black(
            "Prison",
            III,
            c(2, 0, 0, 1, 2, 0, 1, 0),
            vec![per_victory(Some(III), 4)],
        ),
        black(
            "Contingent",
            III,
            c(5, 0, 0, 0, 0, 0, 0, 1),
            vec![Military(5)],
        ),
        black(
            "Embassy",
            III,
            c(0, 0, 1, 0, 0, 0, 1, 1),
            vec![vp(3), Diplomacy],
        ),
        black(
            "Memorial",
            III,
            c(0, 1, 1, 0, 0, 0, 0, 1),
            vec![RedeemDefeatTokens(2)],
        ),
        black(
            "Torture Chamber",
            III,
            c(3, 0, 0, 0, 2, 1, 0, 0),
            vec![MaskScience],
        ),
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Cities-expansion wonders
// ──────────────────────────────────────────────────────────────────────────

use crate::base::RawWonder;
use engine::types::Resource;
use engine::wonders::WonderSide;

static PETRA_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 1, 1, 0, 0, 0, 0, 0), &[E_VP3]),
    (c(5, 0, 0, 0, 0, 0, 0, 0), &[E_VP7]),
    (c(0, 1, 2, 0, 0, 0, 1, 0), &[E_VP7]),
];

static PETRA_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 2, 2, 0, 0, 0), &[E_VP3, E_LOSS2]),
    (c(10, 0, 0, 0, 0, 0, 0, 0), &[E_VP14]),
];

static BYZANTIUM_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 1, 1, 0, 0, 0), &[E_VP3]),
    (c(0, 2, 0, 0, 0, 0, 1, 0), &[E_VP4, E_DIPLO]),
    (c(0, 0, 0, 2, 0, 1, 0, 1), &[E_VP7]),
];

static BYZANTIUM_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 1, 0, 0, 1, 0, 1, 0), &[E_VP4, E_DIPLO]),
    (c(0, 0, 0, 0, 2, 1, 0, 1), &[E_VP6, E_DIPLO]),
];

const E_VP3: Effect = Effect::VictoryPoints(3);
const E_VP4: Effect = Effect::VictoryPoints(4);
const E_VP6: Effect = Effect::VictoryPoints(6);
const E_VP7: Effect = Effect::VictoryPoints(7);
const E_VP14: Effect = Effect::VictoryPoints(14);
const E_LOSS2: Effect = Effect::MonetaryLoss(2);
const E_DIPLO: Effect = Effect::Diplomacy;

pub fn cities_wonders() -> Vec<RawWonder> {
    let board = |name, side, stages, resource| RawWonder {
        name,
        side,
        expansion: "cities",
        stages,
        base_resource: Some(resource),
        power: &[],
    };
    vec![
        board("Petra", WonderSide::Day, PETRA_DAY, Resource::Clay),
        board("Petra", WonderSide::Night, PETRA_NIGHT, Resource::Clay),
        board("Byzantium", WonderSide::Day, BYZANTIUM_DAY, Resource::Stone),
        board(
            "Byzantium",
            WonderSide::Night,
            BYZANTIUM_NIGHT,
            Resource::Stone,
        ),
    ]
}
