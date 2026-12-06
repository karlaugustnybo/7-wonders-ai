//! Armada expansion content (Second Edition): 24 Age cards, 27 Island
//! cards, the shipyard board, and Siracusa Day and Night.
//!
//! Sources and the interpretations taken are listed in `docs/references.md`
//! (Armada). Each Armada card is one copy; "4+" cards leave the game at
//! three players, and each Age deals as many Armada cards as players.

use engine::armada::{IslandDefinition, ShipyardBoard};
use engine::effects::Effect;
use engine::resources::{Choice, Cost, ResourceSet};
use engine::types::{Age, CardColor, ExtendedDirection, FleetColor, IslandLevel, Resource};
use engine::wonders::WonderSide;

use crate::base::{RawCard, RawWonder};

/// A cost in coins and resources, in the order Wood, Stone, Clay, Ore,
/// Glass, Papyrus, Loom.
#[allow(clippy::too_many_arguments)]
const fn c(coins: u16, w: u8, s: u8, cl: u8, o: u8, g: u8, p: u8, l: u8) -> Cost {
    Cost {
        coins,
        resources: [w, s, cl, o, g, p, l],
    }
}

const FREE: Cost = c(0, 0, 0, 0, 0, 0, 0, 0);

fn card(
    name: &'static str,
    age: Age,
    color: CardColor,
    cost: Cost,
    effects: Vec<Effect>,
    min_players: &'static [u8],
) -> RawCard {
    RawCard {
        name,
        age,
        color,
        cost,
        effects,
        chains_to: &[],
        chains_from: &[],
        copies: min_players,
        expansion: "armada",
    }
}

const THREE: &[u8] = &[3];
const FOUR: &[u8] = &[4];

fn boarding(direction: ExtendedDirection) -> Effect {
    Effect::Boarding { direction }
}

fn far_trade(direction: ExtendedDirection, purchases: u8) -> Effect {
    Effect::FarTrade {
        direction,
        purchases,
    }
}

fn draw_island(level: IslandLevel) -> Effect {
    Effect::DrawIsland { level }
}

pub fn armada_cards() -> Vec<RawCard> {
    use Age::{I, II, III};
    use CardColor::{Blue, Green, Red, Yellow};
    use Effect::{AdvanceFleets, Coins, Military, NavalShields, Pirate, VictoryPoints};
    use ExtendedDirection::{LeftLeft, RightRight};
    vec![
        // Red: naval strength, or shields and a Boarding token.
        card(
            "Coastal Defenses",
            I,
            Red,
            c(0, 0, 0, 0, 0, 1, 0, 0),
            vec![NavalShields(1)],
            THREE,
        ),
        card(
            "Pontoon",
            I,
            Red,
            c(0, 0, 0, 0, 0, 0, 1, 0),
            vec![Military(1), boarding(RightRight)],
            FOUR,
        ),
        card(
            "Fortified Port",
            II,
            Red,
            c(0, 0, 0, 1, 0, 0, 1, 0),
            vec![NavalShields(2)],
            THREE,
        ),
        card(
            "Ballista",
            II,
            Red,
            c(0, 0, 0, 1, 0, 1, 0, 1),
            vec![Military(2), boarding(LeftLeft)],
            FOUR,
        ),
        card(
            "Coastal Fortifications",
            III,
            Red,
            c(0, 0, 2, 1, 0, 1, 0, 0),
            vec![NavalShields(3)],
            THREE,
        ),
        card(
            "Pier",
            III,
            Red,
            c(0, 3, 0, 0, 0, 0, 1, 1),
            vec![Military(3), boarding(LeftLeft)],
            FOUR,
        ),
        // Yellow: pirates, far trade and customs.
        card(
            "Pirate Hideout",
            I,
            Yellow,
            FREE,
            vec![Coins(3), Pirate],
            THREE,
        ),
        card(
            "Eastern Emporium",
            I,
            Yellow,
            c(0, 0, 0, 0, 0, 0, 0, 1),
            vec![far_trade(RightRight, 1)],
            FOUR,
        ),
        card(
            "Pirate's Den",
            II,
            Yellow,
            FREE,
            vec![Coins(6), Pirate],
            THREE,
        ),
        card(
            "Western Emporium",
            II,
            Yellow,
            c(0, 0, 0, 0, 1, 0, 1, 0),
            vec![far_trade(LeftLeft, 2)],
            FOUR,
        ),
        card(
            "Pirate Crew",
            III,
            Yellow,
            c(0, 1, 0, 0, 0, 1, 0, 0),
            vec![VictoryPoints(4), Pirate],
            THREE,
        ),
        card(
            "Port Customs",
            III,
            Yellow,
            c(0, 0, 1, 1, 2, 0, 0, 0),
            vec![Effect::PointsPerCommercialLevel { multiplier: 2 }],
            THREE,
        ),
        // Blue: points and a free advance of a fleet of choice.
        card("Dry Hold", I, Blue, FREE, vec![AdvanceFleets(1)], THREE),
        card(
            "Construction Zone",
            I,
            Blue,
            FREE,
            vec![AdvanceFleets(1)],
            THREE,
        ),
        card(
            "Ship Repair",
            II,
            Blue,
            c(0, 0, 0, 0, 1, 1, 0, 0),
            vec![VictoryPoints(2), AdvanceFleets(1)],
            THREE,
        ),
        card(
            "Boathouse",
            II,
            Blue,
            c(0, 2, 0, 0, 0, 0, 0, 1),
            vec![VictoryPoints(3), AdvanceFleets(1)],
            THREE,
        ),
        card(
            "Harbor Master's Office",
            III,
            Blue,
            c(0, 1, 1, 0, 1, 0, 0, 1),
            vec![VictoryPoints(4), AdvanceFleets(1)],
            THREE,
        ),
        card(
            "Naval Headquarters",
            III,
            Blue,
            c(0, 1, 2, 1, 0, 0, 1, 0),
            vec![VictoryPoints(5), AdvanceFleets(1)],
            THREE,
        ),
        // Green: no science symbol of their own; Islands or a copied symbol.
        card(
            "Helmsman's Rest",
            I,
            Green,
            c(0, 0, 1, 0, 0, 0, 0, 0),
            vec![draw_island(IslandLevel::One)],
            THREE,
        ),
        card(
            "Cabinet of Explorers",
            I,
            Green,
            c(0, 0, 0, 1, 0, 0, 0, 0),
            vec![Effect::ScienceMostOwned],
            THREE,
        ),
        card(
            "Cartographer's Office",
            II,
            Green,
            c(0, 1, 0, 1, 0, 0, 0, 0),
            vec![draw_island(IslandLevel::Two)],
            THREE,
        ),
        card(
            "Navigation Firm",
            II,
            Green,
            c(0, 0, 1, 0, 1, 1, 0, 0),
            vec![Effect::ScienceMostOwned],
            THREE,
        ),
        card(
            "Nautical Archives",
            III,
            Green,
            c(0, 1, 0, 0, 2, 0, 1, 0),
            vec![draw_island(IslandLevel::Three)],
            THREE,
        ),
        card(
            "Circle of Captains",
            III,
            Green,
            c(0, 0, 1, 2, 1, 0, 0, 1),
            vec![Effect::ScienceMostOwned],
            THREE,
        ),
    ]
}

/// The 27 Island cards, nine per level, with dense ids in this order.
pub fn armada_islands() -> Vec<IslandDefinition> {
    use Effect::{
        AdvanceFleet, AdvanceFleets, Military, NavalShields, Pirate, ProduceChoice, VictoryPoints,
    };
    use IslandLevel::{One, Three, Two};
    let raw: [(&'static str, IslandLevel, Vec<Effect>); 27] = [
        (
            "Overgrown Island",
            One,
            vec![ProduceChoice(choice(&[Resource::Wood, Resource::Ore]))],
        ),
        (
            "Virgin Island",
            One,
            vec![ProduceChoice(choice(&[Resource::Stone, Resource::Clay]))],
        ),
        ("Bronze Island", One, vec![Military(1)]),
        ("Whistling Island", One, vec![NavalShields(1)]),
        ("Foggy Island", One, vec![Effect::PirateImmunity]),
        // Two different level 1 Islands are both printed "Topaz Island".
        ("Topaz Island", One, vec![AdvanceFleet(FleetColor::Blue)]),
        ("Topaz Island", One, vec![AdvanceFleet(FleetColor::Yellow)]),
        ("Lost Island", One, vec![Effect::WonderAdvancesAnyFleet]),
        ("Inhabited Island", One, vec![VictoryPoints(3)]),
        (
            "Abandoned Oasis",
            Two,
            vec![ProduceChoice(Choice::one(ResourceSet::MANUFACTURED))],
        ),
        ("Iron Oasis", Two, vec![Military(2)]),
        ("Windy Oasis", Two, vec![NavalShields(2)]),
        ("Forgotten Oasis", Two, vec![Effect::NavalOptOut]),
        (
            "Ancient Oasis",
            Two,
            vec![Effect::NavalConstructionDiscount],
        ),
        ("Stormy Oasis", Two, vec![AdvanceFleets(2)]),
        ("Wonderous Oasis", Two, vec![Effect::CoinPerFleetAdvance]),
        ("Oasis of Statues", Two, vec![VictoryPoints(5)]),
        ("Pirate Oasis", Two, vec![VictoryPoints(3), Pirate]),
        ("Scarlet Archipelago", Three, vec![Military(3)]),
        ("Breezy Archipelago", Three, vec![NavalShields(3)]),
        ("Torrential Archipelago", Three, vec![AdvanceFleets(3)]),
        ("Golden Archipelago", Three, vec![Effect::WildcardScience]),
        ("Emerald Archipelago", Three, vec![Effect::ScienceMostOwned]),
        ("Royal Archipelago", Three, vec![VictoryPoints(7)]),
        (
            "Lush Archipelago",
            Three,
            vec![Effect::PointsPerCommercialLevel { multiplier: 2 }],
        ),
        (
            "Rainbow Archipelago",
            Three,
            vec![Effect::PointsPerChosenColor],
        ),
        (
            "Sheltered Archipelago",
            Three,
            vec![Effect::PointsPerIsland(2)],
        ),
    ];
    raw.into_iter()
        .enumerate()
        .map(|(id, (name, level, effects))| IslandDefinition {
            id: id as u8,
            name,
            level,
            effects,
        })
        .collect()
}

fn choice(resources: &[Resource]) -> Choice {
    let mut allowed = ResourceSet::EMPTY;
    for &resource in resources {
        allowed.insert(resource);
    }
    Choice::one(allowed)
}

/// The shipyard board from the rulebook's illustration, used for every seat
/// (see the module docs of `engine::armada`). Costs run from space 1 to 6.
pub fn armada_shipyard() -> ShipyardBoard {
    ShipyardBoard {
        costs: [
            // Red
            [
                c(0, 1, 0, 0, 0, 0, 0, 0),
                c(0, 0, 0, 0, 0, 0, 1, 0),
                c(0, 0, 1, 1, 0, 0, 0, 0),
                c(0, 0, 1, 0, 0, 1, 0, 0),
                c(0, 1, 0, 0, 1, 0, 0, 0),
                c(0, 0, 0, 0, 0, 1, 0, 1),
            ],
            // Yellow
            [
                c(0, 0, 1, 0, 0, 0, 0, 0),
                c(0, 0, 0, 0, 0, 0, 0, 1),
                c(0, 1, 0, 0, 1, 0, 0, 0),
                c(0, 0, 0, 1, 0, 0, 1, 0),
                c(0, 0, 1, 1, 0, 0, 0, 0),
                c(0, 0, 0, 0, 0, 1, 1, 0),
            ],
            // Blue
            [
                c(0, 0, 0, 1, 0, 0, 0, 0),
                c(0, 0, 0, 0, 0, 1, 0, 0),
                c(0, 0, 1, 0, 1, 0, 0, 0),
                c(0, 0, 0, 0, 1, 0, 0, 1),
                c(0, 1, 0, 1, 0, 0, 0, 0),
                c(0, 0, 0, 0, 0, 0, 1, 1),
            ],
            // Green
            [
                c(0, 0, 0, 0, 1, 0, 0, 0),
                c(2, 0, 0, 0, 0, 0, 0, 0),
                c(0, 1, 0, 1, 0, 0, 0, 0),
                c(3, 0, 0, 0, 0, 0, 0, 0),
                c(0, 0, 1, 0, 1, 0, 0, 0),
                c(4, 0, 0, 0, 0, 0, 0, 0),
            ],
        ],
        wonder_fleet: FleetColor::Red,
    }
}

// Siracusa (start Glass).
static SIRACUSA_DAY: &[(Cost, &[Effect])] = &[
    (
        c(0, 0, 2, 0, 1, 0, 0, 0),
        &[Effect::AdvanceFleets(1), Effect::NavalShields(1)],
    ),
    (
        c(0, 0, 0, 0, 2, 0, 0, 1),
        &[Effect::AdvanceFleets(1), Effect::VictoryPoints(3)],
    ),
    (
        c(0, 2, 0, 0, 0, 0, 1, 0),
        &[Effect::AdvanceFleets(1), Effect::Military(1)],
    ),
];

static SIRACUSA_NIGHT: &[(Cost, &[Effect])] = &[
    (
        c(0, 0, 0, 1, 1, 0, 0, 0),
        &[Effect::Coins(6), Effect::Pirate],
    ),
    (c(0, 1, 0, 0, 2, 0, 0, 0), &[Effect::AdvanceFleets(2)]),
    (
        c(0, 2, 0, 0, 0, 0, 1, 0),
        &[Effect::Military(1), Effect::NavalShields(1)],
    ),
];

pub fn armada_wonders() -> Vec<RawWonder> {
    let board = |side, stages| RawWonder {
        name: "Siracusa",
        side,
        expansion: "armada",
        stages,
        base_resource: Some(Resource::Glass),
        // Official FAQ: Siracusa's stages can be built in any order.
        power: &[Effect::StagesAnyOrder],
    };
    vec![
        board(WonderSide::Day, SIRACUSA_DAY),
        board(WonderSide::Night, SIRACUSA_NIGHT),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_split_evenly_by_age_and_colour() {
        let cards = armada_cards();
        assert_eq!(cards.len(), 24);
        for age in [Age::I, Age::II, Age::III] {
            for color in [
                CardColor::Red,
                CardColor::Yellow,
                CardColor::Blue,
                CardColor::Green,
            ] {
                let n = cards
                    .iter()
                    .filter(|c| c.age == age && c.color == color)
                    .count();
                assert_eq!(n, 2, "{age:?} {color:?}");
            }
            // One "4+" card per colour except Blue and Green: 5 in all.
            let four = cards
                .iter()
                .filter(|c| c.age == age && c.copies == FOUR)
                .count();
            assert!(four <= 2, "{age:?}");
        }
        assert_eq!(cards.iter().filter(|c| c.copies == FOUR).count(), 5);
    }

    #[test]
    fn islands_have_dense_ids_nine_per_level() {
        let islands = armada_islands();
        assert_eq!(islands.len(), 27);
        for (index, island) in islands.iter().enumerate() {
            assert_eq!(island.id as usize, index);
            assert_eq!(island.level as usize, index / 9, "{}", island.name);
        }
    }

    #[test]
    fn shipyard_costs_follow_the_track_pattern() {
        let board = armada_shipyard();
        let resources = |cost: &Cost| cost.resource_count();
        for fleet in [FleetColor::Red, FleetColor::Yellow, FleetColor::Blue] {
            let costs = &board.costs[fleet.index()];
            let counts: Vec<u32> = costs.iter().map(resources).collect();
            assert_eq!(counts, [1, 1, 2, 2, 2, 2], "{fleet:?}");
            assert!(costs.iter().all(|cost| cost.coins == 0), "{fleet:?}");
        }
        let green = &board.costs[FleetColor::Green.index()];
        let coins: Vec<u16> = green.iter().map(|cost| cost.coins).collect();
        assert_eq!(coins, [0, 2, 0, 3, 0, 4]);
    }
}
