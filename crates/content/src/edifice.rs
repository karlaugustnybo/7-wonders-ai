//! Edifice expansion content: 15 Edifice cards (five per Age) and Ur and
//! Carthage, Day and Night.
//!
//! Sources and the interpretations taken are listed in `docs/references.md`
//! (Edifice). Edifices sit beside the table, not in the Age decks; setup
//! draws one per Age.

use engine::edifice::{EdificeDefinition, EdificeRegistry, Penalty};
use engine::effects::Effect;
use engine::resources::{Choice, Cost, ResourceSet};
use engine::types::{Age, CardCategory, CardColor, Resource, Target};
use engine::wonders::WonderSide;

use crate::base::RawWonder;

/// A cost in resources, in the order Wood, Stone, Clay, Ore, Glass,
/// Papyrus, Loom.
const fn c(w: u8, s: u8, cl: u8, o: u8, g: u8, p: u8, l: u8) -> Cost {
    Cost {
        coins: 0,
        resources: [w, s, cl, o, g, p, l],
    }
}

/// Build the Edifice registry, ids 0..15 in the order of [`edifice_cards`].
pub fn build_edifice_registry() -> EdificeRegistry {
    let mut registry = EdificeRegistry::new();
    for def in edifice_cards() {
        registry.register(def);
    }
    registry
}

/// Every Edifice: name, Age, participation cost in coins, reward per pawn,
/// and the penalty for players without a pawn when it stays unfinished.
pub fn edifice_cards() -> Vec<EdificeDefinition> {
    use Age::{I, II, III};
    use CardColor::{Blue, Brown, Green, Grey, Red, Yellow};
    use Effect::{Coins, Military, VictoryToken};
    use Penalty::{LoseVictoryTokens, RemoveCard};
    let points_per = |category| Effect::PointsPer {
        target: Target::Self_,
        category,
        multiplier: 1,
    };
    let raw: [(&'static str, Age, u16, Vec<Effect>, Penalty); 15] = [
        ("Money Changer", I, 1, vec![Coins(4)], Penalty::Coins(2)),
        ("Curtain Wall", I, 2, vec![Military(1)], RemoveCard(Grey)),
        ("Outpost", I, 1, vec![VictoryToken(II)], RemoveCard(Red)),
        (
            "Belvedere",
            I,
            1,
            vec![points_per(CardCategory::Wonder)],
            RemoveCard(Brown),
        ),
        (
            "Artisan District",
            I,
            2,
            vec![Effect::PointsPerBrownGreySet(2)],
            RemoveCard(Yellow),
        ),
        ("Auction House", II, 2, vec![Coins(7)], Penalty::Coins(5)),
        (
            "River Port",
            II,
            3,
            vec![Effect::ProduceChoice(Choice::one(ResourceSet::RAW))],
            RemoveCard(Blue),
        ),
        (
            "Factory",
            II,
            3,
            vec![Effect::ProduceChoice(Choice::one(
                ResourceSet::MANUFACTURED,
            ))],
            RemoveCard(Brown),
        ),
        (
            "Staging Camp",
            II,
            2,
            vec![VictoryToken(III)],
            RemoveCard(Red),
        ),
        (
            "Amphitheater",
            II,
            3,
            vec![points_per(CardCategory::Blue)],
            RemoveCard(Brown),
        ),
        ("Gold Reserves", III, 3, vec![Coins(15)], Penalty::Coins(9)),
        (
            "Concentric Castle",
            III,
            5,
            vec![Military(2)],
            LoseVictoryTokens(2),
        ),
        (
            "Military School",
            III,
            5,
            vec![VictoryToken(III), Effect::DiscardDefeatTokens],
            RemoveCard(Red),
        ),
        (
            "Archives",
            III,
            5,
            vec![Effect::PointsPerDistinctColor(1)],
            RemoveCard(Blue),
        ),
        ("Agora", III, 6, vec![Effect::CopyGuild], RemoveCard(Green)),
    ];
    raw.into_iter()
        .enumerate()
        .map(
            |(id, (name, age, cost, reward, penalty))| EdificeDefinition {
                id: id as u8,
                name,
                age,
                cost,
                reward,
                penalty,
            },
        )
        .collect()
}

// Ur (start Wood): its stages take Participation pawns from the box.
static UR_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 1, 0, 1, 0, 0, 0), &[Effect::VictoryPoints(3)]),
    (c(0, 2, 1, 0, 0, 0, 0), &[Effect::EdificePawn(None)]),
    (c(3, 0, 0, 0, 0, 1, 0), &[Effect::VictoryPoints(7)]),
];

static UR_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 1, 0, 0, 1, 0, 0), &[Effect::EdificePawn(Some(Age::I))]),
    (
        c(0, 1, 0, 2, 0, 0, 0),
        &[Effect::EdificePawn(Some(Age::II))],
    ),
    (
        c(0, 1, 2, 0, 0, 0, 1),
        &[Effect::EdificePawn(Some(Age::III))],
    ),
];

// Carthage (start Ore): whoever builds the stage picks one effect with the
// card they bury, and the other is lost. Playable without the expansion.
static CARTHAGE_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 2, 0, 0, 0, 0, 0), &[Effect::VictoryPoints(3)]),
    (
        c(0, 0, 0, 2, 0, 1, 0),
        &[Effect::OneOf(&[
            &[Effect::Coins(7), Effect::VictoryPoints(2)],
            &[Effect::Military(1), Effect::VictoryPoints(2)],
        ])],
    ),
    (c(0, 0, 3, 0, 0, 0, 0), &[Effect::VictoryPoints(7)]),
];

static CARTHAGE_NIGHT: &[(Cost, &[Effect])] = &[
    (
        c(0, 0, 0, 3, 0, 1, 0),
        &[Effect::OneOf(&[
            &[Effect::Coins(7), Effect::VictoryPoints(4)],
            &[Effect::Military(2)],
        ])],
    ),
    (
        c(3, 0, 0, 0, 0, 0, 1),
        &[Effect::OneOf(&[
            &[Effect::BuildFromDiscard],
            &[Effect::WildcardScience],
        ])],
    ),
];

pub fn edifice_wonders() -> Vec<RawWonder> {
    let board = |name, expansion, side, stages, resource| RawWonder {
        name,
        side,
        expansion,
        stages,
        base_resource: Some(resource),
        power: &[],
    };
    vec![
        board("Ur", "edifice", WonderSide::Day, UR_DAY, Resource::Wood),
        board("Ur", "edifice", WonderSide::Night, UR_NIGHT, Resource::Wood),
        board(
            "Carthage",
            "additional",
            WonderSide::Day,
            CARTHAGE_DAY,
            Resource::Ore,
        ),
        board(
            "Carthage",
            "additional",
            WonderSide::Night,
            CARTHAGE_NIGHT,
            Resource::Ore,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_edifices_per_age() {
        let registry = build_edifice_registry();
        assert_eq!(registry.count(), 15);
        for age in [Age::I, Age::II, Age::III] {
            assert_eq!(registry.for_age(age).len(), 5, "{age:?}");
        }
    }

    #[test]
    fn wonder_sides() {
        let stages: Vec<(&str, WonderSide, usize)> = edifice_wonders()
            .iter()
            .map(|w| (w.name, w.side, w.stages.len()))
            .collect();
        assert_eq!(
            stages,
            [
                ("Ur", WonderSide::Day, 3),
                ("Ur", WonderSide::Night, 3),
                ("Carthage", WonderSide::Day, 3),
                ("Carthage", WonderSide::Night, 2),
            ]
        );
    }
}
