//! Declarative base-game card and Wonder tables, Second Edition (2020).
//!
//! This module owns the *content* knowledge: the names, costs, effects, chain
//! links, and player-count markers for every card and Wonder board. The
//! `engine` crate only reasons about opaque ids plus the
//! `CardDefinition`/`WonderDefinition` data that [`deck`] assembles from
//! these tables.
//!
//! Source: the Second Edition cards and boards themselves (card scans checked
//! against the official effects sheet, `docs/rules/official/`). First Edition
//! data (the C++ reference, `docs/rules/ubg-*`) differs and must not be used.
//!
//! - `copies` lists one player-count marker per physical copy. Age I and II
//!   decks hold exactly `7N` cards for `N` players. Age III holds `6N - 2`
//!   non-guild cards, and setup adds `N + 2` guilds drawn at random, so all
//!   guilds carry marker 3.
//! - Chains are listed once, on the source card (`chains_to`). Second Edition
//!   brown cards do not chain.
//! - Each Wonder board has a Day side (the old side A) and a Night side
//!   (the old side B), registered as separate definitions.

use engine::effects::Effect;
use engine::resources::{Choice, Cost, ResourceSet};
use engine::types::{
    Age, CardCategory, CardColor, Direction, Resource, ResourceCategory, ScienceSymbol, Target,
};
use engine::wonders::WonderSide;

// ──────────────────────────────────────────────────────────────────────────
//  Raw content structs
// ──────────────────────────────────────────────────────────────────────────

/// A declarative card definition before it is assigned a stable `CardId`.
#[derive(Clone, Debug)]
pub struct RawCard {
    pub name: &'static str,
    pub age: Age,
    pub color: CardColor,
    pub cost: Cost,
    pub effects: Vec<Effect>,
    pub chains_to: &'static [&'static str],
    pub chains_from: &'static [&'static str],
    pub copies: &'static [u8],
    pub expansion: &'static str,
}

/// A declarative Wonder board side before it is assigned a stable `WonderId`.
#[derive(Clone, Debug)]
pub struct RawWonder {
    pub name: &'static str,
    pub side: WonderSide,
    /// `""` for the base game, otherwise the expansion that ships the board.
    pub expansion: &'static str,
    pub stages: &'static [(Cost, &'static [Effect])],
    pub base_resource: Option<Resource>,
    /// Powers printed on the board itself (Roma's leader costs).
    pub power: &'static [Effect],
}

// ──────────────────────────────────────────────────────────────────────────
//  Convenience constructors
// ──────────────────────────────────────────────────────────────────────────

fn free() -> Cost {
    Cost::free()
}

fn coin(n: u16) -> Cost {
    Cost::coins(n)
}

/// Multi-resource cost: `c(coins, wood, stone, clay, ore, glass, papyrus, loom)`.
#[allow(clippy::too_many_arguments)]
const fn c(coins: u16, w: u8, s: u8, cl: u8, o: u8, g: u8, p: u8, l: u8) -> Cost {
    Cost {
        coins,
        resources: [w, s, cl, o, g, p, l],
    }
}

/// A base-game card. Chains are given on the source card only.
fn card(
    name: &'static str,
    age: Age,
    color: CardColor,
    cost: Cost,
    effects: Vec<Effect>,
    chains_to: &'static [&'static str],
    copies: &'static [u8],
) -> RawCard {
    RawCard {
        name,
        age,
        color,
        cost,
        effects,
        chains_to,
        chains_from: &[],
        copies,
        expansion: "",
    }
}

fn one(r: Resource) -> Effect {
    Effect::Produce(r)
}

fn two(r: Resource) -> Vec<Effect> {
    vec![Effect::Produce(r), Effect::Produce(r)]
}

fn choice2(a: Resource, b: Resource) -> Effect {
    Effect::ProduceChoice(Choice::one(
        ResourceSet::single(a).union(ResourceSet::single(b)),
    ))
}

fn vp(n: i16) -> Effect {
    Effect::VictoryPoints(n)
}

fn shields(n: i8) -> Effect {
    Effect::Military(n)
}

fn sci(s: ScienceSymbol) -> Effect {
    Effect::Science(s)
}

fn coins(n: i16) -> Effect {
    Effect::Coins(n)
}

fn disc(dir: Direction, cat: ResourceCategory) -> Effect {
    Effect::Discount {
        direction: dir,
        category: cat,
    }
}

fn pp(target: Target, cat: CardCategory, mult: i8) -> Effect {
    Effect::PointsPer {
        target,
        category: cat,
        multiplier: mult,
    }
}

fn cp(target: Target, cat: CardCategory, mult: i8) -> Effect {
    Effect::CoinsPer {
        target,
        category: cat,
        multiplier: mult,
    }
}

const RAW_CHOICE: Effect = Effect::ProduceChoice(Choice {
    amount: 1,
    allowed: ResourceSet::RAW,
});
const MANUFACTURED_CHOICE: Effect = Effect::ProduceChoice(Choice {
    amount: 1,
    allowed: ResourceSet::MANUFACTURED,
});

// ──────────────────────────────────────────────────────────────────────────
//  Base cards
// ──────────────────────────────────────────────────────────────────────────

pub fn base_cards() -> Vec<RawCard> {
    use Age::{I, II, III};
    use CardCategory as Cat;
    use CardColor::{Blue, Brown, Green, Grey, Purple, Red, Yellow};
    use Resource::{Clay, Glass, Loom, Ore, Papyrus, Stone, Wood};
    use ScienceSymbol::{Compass, Gear, Tablet};
    use Target::{Neighbours, Self_, SelfAndNeighbours};
    vec![
        // ═══ Age I ═══════════════════════════════════════════════════════
        card(
            "Lumber Yard",
            I,
            Brown,
            free(),
            vec![one(Wood)],
            &[],
            &[3, 4],
        ),
        card(
            "Stone Pit",
            I,
            Brown,
            free(),
            vec![one(Stone)],
            &[],
            &[3, 5],
        ),
        card("Clay Pool", I, Brown, free(), vec![one(Clay)], &[], &[3, 5]),
        card("Ore Vein", I, Brown, free(), vec![one(Ore)], &[], &[3, 4]),
        card(
            "Tree Farm",
            I,
            Brown,
            coin(1),
            vec![choice2(Wood, Clay)],
            &[],
            &[6],
        ),
        card(
            "Excavation",
            I,
            Brown,
            coin(1),
            vec![choice2(Stone, Clay)],
            &[],
            &[4],
        ),
        card(
            "Clay Pit",
            I,
            Brown,
            coin(1),
            vec![choice2(Clay, Ore)],
            &[],
            &[3],
        ),
        card(
            "Timber Yard",
            I,
            Brown,
            coin(1),
            vec![choice2(Stone, Wood)],
            &[],
            &[3],
        ),
        card(
            "Forest Cave",
            I,
            Brown,
            coin(1),
            vec![choice2(Wood, Ore)],
            &[],
            &[5],
        ),
        card(
            "Mine",
            I,
            Brown,
            coin(1),
            vec![choice2(Ore, Stone)],
            &[],
            &[6],
        ),
        card("Loom", I, Grey, free(), vec![one(Loom)], &[], &[3, 6]),
        card(
            "Glassworks",
            I,
            Grey,
            free(),
            vec![one(Glass)],
            &[],
            &[3, 6],
        ),
        card("Press", I, Grey, free(), vec![one(Papyrus)], &[], &[3, 6]),
        card("Well", I, Blue, free(), vec![vp(3)], &["Statue"], &[4, 7]),
        card(
            "Baths",
            I,
            Blue,
            c(0, 0, 1, 0, 0, 0, 0, 0),
            vec![vp(3)],
            &["Aqueduct"],
            &[3, 7],
        ),
        card(
            "Altar",
            I,
            Blue,
            free(),
            vec![vp(3)],
            &["Pantheon"],
            &[3, 5],
        ),
        card(
            "Theater",
            I,
            Blue,
            free(),
            vec![vp(3)],
            &["Gardens"],
            &[3, 6],
        ),
        card("Tavern", I, Yellow, free(), vec![coins(5)], &[], &[4, 5, 7]),
        card(
            "East Trading Post",
            I,
            Yellow,
            free(),
            vec![disc(Direction::Right, ResourceCategory::Raw)],
            &["Forum"],
            &[3, 7],
        ),
        card(
            "West Trading Post",
            I,
            Yellow,
            free(),
            vec![disc(Direction::Left, ResourceCategory::Raw)],
            &["Forum"],
            &[3, 7],
        ),
        card(
            "Marketplace",
            I,
            Yellow,
            free(),
            vec![
                disc(Direction::Left, ResourceCategory::Manufactured),
                disc(Direction::Right, ResourceCategory::Manufactured),
            ],
            &["Caravansery"],
            &[3, 6],
        ),
        card(
            "Stockade",
            I,
            Red,
            c(0, 1, 0, 0, 0, 0, 0, 0),
            vec![shields(1)],
            &[],
            &[3, 7],
        ),
        card(
            "Barracks",
            I,
            Red,
            c(0, 0, 0, 0, 1, 0, 0, 0),
            vec![shields(1)],
            &[],
            &[3, 5],
        ),
        card(
            "Guard Tower",
            I,
            Red,
            c(0, 0, 0, 1, 0, 0, 0, 0),
            vec![shields(1)],
            &[],
            &[3, 4],
        ),
        card(
            "Apothecary",
            I,
            Green,
            c(0, 0, 0, 0, 0, 0, 0, 1),
            vec![sci(Compass)],
            &["Stables", "Dispensary"],
            &[3, 5],
        ),
        card(
            "Workshop",
            I,
            Green,
            c(0, 0, 0, 0, 0, 1, 0, 0),
            vec![sci(Gear)],
            &["Archery Range", "Laboratory"],
            &[3, 7],
        ),
        card(
            "Scriptorium",
            I,
            Green,
            c(0, 0, 0, 0, 0, 0, 1, 0),
            vec![sci(Tablet)],
            &["Courthouse", "Library"],
            &[3, 4],
        ),
        // ═══ Age II ══════════════════════════════════════════════════════
        card("Sawmill", II, Brown, coin(1), two(Wood), &[], &[3, 4]),
        card("Quarry", II, Brown, coin(1), two(Stone), &[], &[3, 4]),
        card("Brickyard", II, Brown, coin(1), two(Clay), &[], &[3, 4]),
        card("Foundry", II, Brown, coin(1), two(Ore), &[], &[3, 4]),
        card("Loom", II, Grey, free(), vec![one(Loom)], &[], &[3, 5]),
        card(
            "Glassworks",
            II,
            Grey,
            free(),
            vec![one(Glass)],
            &[],
            &[3, 5],
        ),
        card("Press", II, Grey, free(), vec![one(Papyrus)], &[], &[3, 5]),
        card(
            "Aqueduct",
            II,
            Blue,
            c(0, 0, 3, 0, 0, 0, 0, 0),
            vec![vp(5)],
            &[],
            &[3, 7],
        ),
        card(
            "Temple",
            II,
            Blue,
            c(0, 1, 0, 1, 0, 1, 0, 0),
            vec![vp(4)],
            &[],
            &[3, 6],
        ),
        card(
            "Statue",
            II,
            Blue,
            c(0, 1, 0, 0, 2, 0, 0, 0),
            vec![vp(4)],
            &[],
            &[3, 7],
        ),
        card(
            "Courthouse",
            II,
            Blue,
            c(0, 0, 0, 2, 0, 0, 0, 1),
            vec![vp(4)],
            &[],
            &[3, 5],
        ),
        card(
            "Forum",
            II,
            Yellow,
            c(0, 0, 0, 2, 0, 0, 0, 0),
            vec![MANUFACTURED_CHOICE],
            &["Haven"],
            &[3, 6, 7],
        ),
        card(
            "Caravansery",
            II,
            Yellow,
            c(0, 2, 0, 0, 0, 0, 0, 0),
            vec![RAW_CHOICE],
            &["Lighthouse"],
            &[3, 5, 6],
        ),
        card(
            "Vineyard",
            II,
            Yellow,
            free(),
            vec![cp(SelfAndNeighbours, Cat::Brown, 1)],
            &[],
            &[3, 6],
        ),
        card(
            "Bazar",
            II,
            Yellow,
            free(),
            vec![cp(SelfAndNeighbours, Cat::Grey, 2)],
            &[],
            &[4, 7],
        ),
        card(
            "Walls",
            II,
            Red,
            c(0, 0, 3, 0, 0, 0, 0, 0),
            vec![shields(2)],
            &["Fortifications"],
            &[3, 7],
        ),
        card(
            "Training Ground",
            II,
            Red,
            c(0, 1, 0, 0, 2, 0, 0, 0),
            vec![shields(2)],
            &["Circus"],
            &[4, 6, 7],
        ),
        card(
            "Stables",
            II,
            Red,
            c(0, 1, 0, 1, 1, 0, 0, 0),
            vec![shields(2)],
            &[],
            &[3, 5],
        ),
        card(
            "Archery Range",
            II,
            Red,
            c(0, 2, 0, 0, 1, 0, 0, 0),
            vec![shields(2)],
            &[],
            &[3, 6],
        ),
        card(
            "Dispensary",
            II,
            Green,
            c(0, 0, 0, 0, 2, 1, 0, 0),
            vec![sci(Compass)],
            &["Arena", "Lodge"],
            &[3, 4],
        ),
        card(
            "Laboratory",
            II,
            Green,
            c(0, 0, 0, 2, 0, 0, 1, 0),
            vec![sci(Gear)],
            &["Siege Workshop", "Observatory"],
            &[3, 5],
        ),
        card(
            "Library",
            II,
            Green,
            c(0, 0, 2, 0, 0, 0, 0, 1),
            vec![sci(Tablet)],
            &["Senate", "University"],
            &[3, 6],
        ),
        card(
            "School",
            II,
            Green,
            c(0, 1, 0, 0, 0, 0, 1, 0),
            vec![sci(Tablet)],
            &["Academy", "Study"],
            &[3, 7],
        ),
        // ═══ Age III ═════════════════════════════════════════════════════
        card(
            "Pantheon",
            III,
            Blue,
            c(0, 0, 0, 2, 1, 1, 1, 1),
            vec![vp(7)],
            &[],
            &[3, 6],
        ),
        card(
            "Gardens",
            III,
            Blue,
            c(0, 1, 0, 2, 0, 0, 0, 0),
            vec![vp(5)],
            &[],
            &[3, 4],
        ),
        card(
            "Town Hall",
            III,
            Blue,
            c(0, 0, 2, 0, 1, 1, 0, 0),
            vec![vp(6)],
            &[],
            &[3, 6],
        ),
        card(
            "Palace",
            III,
            Blue,
            c(0, 1, 1, 1, 1, 1, 1, 1),
            vec![vp(8)],
            &[],
            &[3, 7],
        ),
        card(
            "Senate",
            III,
            Blue,
            c(0, 2, 1, 0, 1, 0, 0, 0),
            vec![vp(6)],
            &[],
            &[3, 5],
        ),
        card(
            "Haven",
            III,
            Yellow,
            c(0, 1, 0, 0, 1, 0, 0, 1),
            vec![cp(Self_, Cat::Brown, 1), pp(Self_, Cat::Brown, 1)],
            &[],
            &[3, 4],
        ),
        card(
            "Lighthouse",
            III,
            Yellow,
            c(0, 0, 1, 0, 0, 1, 0, 0),
            vec![cp(Self_, Cat::Yellow, 1), pp(Self_, Cat::Yellow, 1)],
            &[],
            &[3, 6],
        ),
        card(
            "Chamber of Commerce",
            III,
            Yellow,
            c(0, 0, 0, 2, 0, 0, 1, 0),
            vec![cp(Self_, Cat::Grey, 2), pp(Self_, Cat::Grey, 2)],
            &[],
            &[4, 6],
        ),
        card(
            "Arena",
            III,
            Yellow,
            c(0, 0, 2, 0, 1, 0, 0, 0),
            vec![cp(Self_, Cat::Wonder, 3), pp(Self_, Cat::Wonder, 1)],
            &[],
            &[3, 5],
        ),
        card(
            "Ludus",
            III,
            Yellow,
            c(0, 0, 1, 0, 1, 0, 0, 0),
            vec![cp(Self_, Cat::Red, 3), pp(Self_, Cat::Red, 1)],
            &[],
            &[5, 7],
        ),
        card(
            "Fortifications",
            III,
            Red,
            c(0, 0, 0, 1, 3, 0, 0, 0),
            vec![shields(3)],
            &[],
            &[3, 7],
        ),
        card(
            "Circus",
            III,
            Red,
            c(0, 0, 3, 0, 1, 0, 0, 0),
            vec![shields(3)],
            &[],
            &[4, 6],
        ),
        card(
            "Arsenal",
            III,
            Red,
            c(0, 2, 0, 0, 1, 0, 0, 1),
            vec![shields(3)],
            &[],
            &[3, 5],
        ),
        card(
            "Siege Workshop",
            III,
            Red,
            c(0, 1, 0, 3, 0, 0, 0, 0),
            vec![shields(3)],
            &[],
            &[3, 5],
        ),
        card(
            "Castrum",
            III,
            Red,
            c(0, 1, 0, 2, 0, 0, 1, 0),
            vec![shields(3)],
            &[],
            &[4, 7],
        ),
        card(
            "Lodge",
            III,
            Green,
            c(0, 0, 0, 2, 0, 0, 1, 1),
            vec![sci(Compass)],
            &[],
            &[3, 6],
        ),
        card(
            "Observatory",
            III,
            Green,
            c(0, 0, 0, 0, 2, 1, 0, 1),
            vec![sci(Gear)],
            &[],
            &[3, 7],
        ),
        card(
            "University",
            III,
            Green,
            c(0, 2, 0, 0, 0, 1, 1, 0),
            vec![sci(Tablet)],
            &[],
            &[3, 4],
        ),
        card(
            "Academy",
            III,
            Green,
            c(0, 0, 3, 0, 0, 1, 0, 0),
            vec![sci(Compass)],
            &[],
            &[3, 7],
        ),
        card(
            "Study",
            III,
            Green,
            c(0, 1, 0, 0, 0, 0, 1, 1),
            vec![sci(Gear)],
            &[],
            &[3, 5],
        ),
        // ═══ Age III guilds: N + 2 drawn at random at setup ══════════════
        card(
            "Workers Guild",
            III,
            Purple,
            c(0, 1, 1, 1, 2, 0, 0, 0),
            vec![pp(Neighbours, Cat::Brown, 1)],
            &[],
            &[3],
        ),
        card(
            "Craftsmens Guild",
            III,
            Purple,
            c(0, 0, 2, 0, 2, 0, 0, 0),
            vec![pp(Neighbours, Cat::Grey, 2)],
            &[],
            &[3],
        ),
        card(
            "Traders Guild",
            III,
            Purple,
            c(0, 0, 0, 0, 0, 1, 1, 1),
            vec![pp(Neighbours, Cat::Yellow, 1)],
            &[],
            &[3],
        ),
        card(
            "Philosophers Guild",
            III,
            Purple,
            c(0, 0, 0, 3, 0, 0, 1, 1),
            vec![pp(Neighbours, Cat::Green, 1)],
            &[],
            &[3],
        ),
        card(
            "Spies Guild",
            III,
            Purple,
            c(0, 0, 0, 2, 0, 1, 0, 0),
            vec![pp(Neighbours, Cat::Red, 1)],
            &[],
            &[3],
        ),
        card(
            "Decorators Guild",
            III,
            Purple,
            c(0, 0, 1, 0, 2, 0, 0, 1),
            vec![Effect::VictoryPointsIfWonderComplete(7)],
            &[],
            &[3],
        ),
        card(
            "Shipowners Guild",
            III,
            Purple,
            c(0, 3, 0, 0, 0, 1, 1, 0),
            vec![
                pp(Self_, Cat::Brown, 1),
                pp(Self_, Cat::Grey, 1),
                pp(Self_, Cat::Purple, 1),
            ],
            &[],
            &[3],
        ),
        card(
            "Scientists Guild",
            III,
            Purple,
            c(0, 2, 0, 0, 2, 0, 1, 0),
            vec![Effect::WildcardScience],
            &[],
            &[3],
        ),
        card(
            "Magistrates Guild",
            III,
            Purple,
            c(0, 3, 1, 0, 0, 0, 0, 1),
            vec![pp(Neighbours, Cat::Blue, 1)],
            &[],
            &[3],
        ),
        card(
            "Builders Guild",
            III,
            Purple,
            c(0, 0, 3, 2, 0, 1, 0, 0),
            vec![pp(SelfAndNeighbours, Cat::Wonder, 1)],
            &[],
            &[3],
        ),
        // Promo guild, dealt only with `ExpansionSet::promos`.
        RawCard {
            expansion: "promo",
            ..card(
                "Architects Guild",
                III,
                Purple,
                c(0, 0, 0, 1, 3, 0, 1, 1),
                vec![pp(Neighbours, Cat::Purple, 3)],
                &[],
                &[3],
            )
        },
        // 1 VP per Military Victory token (any value) in the neighbours'
        // cities.
        RawCard {
            expansion: "promo",
            ..card(
                "Mourners Guild",
                III,
                Purple,
                c(0, 1, 0, 2, 0, 1, 0, 1),
                vec![Effect::PointsPerVictoryToken {
                    target: Neighbours,
                    age: None,
                    points: 1,
                }],
                &[],
                &[3],
            )
        },
        // Printed for Cities: it counts Black cards.
        RawCard {
            expansion: "promo-cities",
            ..card(
                "Shadow Guild",
                III,
                Purple,
                c(0, 1, 2, 0, 0, 0, 1, 0),
                vec![pp(Neighbours, Cat::Black, 1)],
                &[],
                &[3],
            )
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Base Wonder boards: Day and Night sides
// ──────────────────────────────────────────────────────────────────────────

const E_VP2: Effect = Effect::VictoryPoints(2);
const E_VP3: Effect = Effect::VictoryPoints(3);
const E_VP4: Effect = Effect::VictoryPoints(4);
const E_VP5: Effect = Effect::VictoryPoints(5);
const E_VP7: Effect = Effect::VictoryPoints(7);
const E_COINS3: Effect = Effect::Coins(3);
const E_COINS4: Effect = Effect::Coins(4);
const E_COINS9: Effect = Effect::Coins(9);
const E_SHIELDS1: Effect = Effect::Military(1);
const E_SHIELDS2: Effect = Effect::Military(2);
const E_WILD_SCI: Effect = Effect::WildcardScience;
const E_DISCARD_BUILD: Effect = Effect::BuildFromDiscard;

static ALEXANDRIA_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 2, 0, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 0, 0, 0, 2, 0, 0, 0), &[RAW_CHOICE]),
    (c(0, 0, 0, 0, 0, 0, 1, 1), &[E_VP7]),
];
static ALEXANDRIA_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 2, 0, 0, 0, 0), &[RAW_CHOICE]),
    (c(0, 0, 0, 0, 3, 0, 0, 0), &[MANUFACTURED_CHOICE]),
    (c(0, 4, 0, 0, 0, 0, 0, 0), &[E_VP7]),
];

static BABYLON_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 2, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 0, 0, 0, 2, 0, 0, 1), &[E_WILD_SCI]),
    (c(0, 4, 0, 0, 0, 0, 0, 0), &[E_VP7]),
];
static BABYLON_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 2, 0, 0, 0, 0, 0), &[Effect::PlayLastCard]),
    (c(0, 0, 0, 3, 0, 1, 0, 0), &[E_WILD_SCI]),
];

static EPHESOS_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 2, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 2, 0, 0, 0, 0, 0, 0), &[E_COINS9]),
    (c(0, 0, 0, 0, 2, 1, 0, 0), &[E_VP7]),
];
static EPHESOS_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 2, 0, 0, 0, 0, 0), &[E_VP2, E_COINS4]),
    (c(0, 2, 0, 0, 0, 0, 0, 0), &[E_VP3, E_COINS4]),
    (c(0, 0, 0, 0, 2, 0, 0, 1), &[E_VP5, E_COINS4]),
];

static GIZAH_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 2, 0, 0, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 0, 0, 2, 0, 0, 0, 1), &[E_VP5]),
    (c(0, 0, 4, 0, 0, 0, 0, 0), &[E_VP7]),
];
static GIZAH_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 2, 0, 0, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 0, 3, 0, 0, 0, 0, 0), &[E_VP5]),
    (c(0, 0, 0, 3, 0, 0, 0, 0), &[E_VP5]),
    (c(0, 0, 4, 0, 0, 0, 1, 0), &[E_VP7]),
];

static HALIKARNASSOS_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 0, 2, 0, 0, 0), &[E_VP3]),
    (c(0, 0, 0, 0, 0, 1, 1, 0), &[E_DISCARD_BUILD]),
    (c(0, 0, 3, 0, 0, 0, 0, 0), &[E_VP7]),
];
static HALIKARNASSOS_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 2, 0, 0, 0, 0), &[E_VP2, E_DISCARD_BUILD]),
    (
        c(0, 0, 0, 0, 0, 1, 1, 0),
        &[Effect::VictoryPoints(1), E_DISCARD_BUILD],
    ),
    (c(0, 3, 0, 0, 0, 0, 0, 0), &[E_DISCARD_BUILD]),
];

static OLYMPIA_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 2, 0, 0, 0, 0, 0), &[E_VP3]),
    (
        c(0, 2, 0, 0, 0, 0, 0, 0),
        &[Effect::FreeFirstCardOfEachColor],
    ),
    (c(0, 0, 0, 3, 0, 0, 0, 0), &[E_VP7]),
];
static OLYMPIA_NIGHT: &[(Cost, &[Effect])] = &[
    (
        c(0, 0, 0, 0, 2, 0, 0, 0),
        &[E_VP2, Effect::FreeFirstCardOfEachAge],
    ),
    (
        c(0, 0, 0, 3, 0, 0, 0, 0),
        &[E_VP3, Effect::FreeLastCardOfEachAge],
    ),
    (c(0, 0, 0, 0, 0, 1, 1, 1), &[E_VP5]),
];

static RHODOS_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 2, 0, 0, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 0, 0, 3, 0, 0, 0, 0), &[E_SHIELDS2]),
    (c(0, 0, 0, 0, 4, 0, 0, 0), &[E_VP7]),
];
static RHODOS_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 3, 0, 0, 0, 0, 0), &[E_SHIELDS1, E_COINS3, E_VP3]),
    (c(0, 0, 0, 0, 4, 0, 0, 0), &[E_SHIELDS1, E_COINS4, E_VP4]),
];

pub fn base_wonders() -> Vec<RawWonder> {
    let boards: [(&'static str, Resource, _, _); 7] = [
        (
            "Alexandria",
            Resource::Glass,
            ALEXANDRIA_DAY,
            ALEXANDRIA_NIGHT,
        ),
        ("Babylon", Resource::Wood, BABYLON_DAY, BABYLON_NIGHT),
        ("Ephesos", Resource::Papyrus, EPHESOS_DAY, EPHESOS_NIGHT),
        ("Gizah", Resource::Stone, GIZAH_DAY, GIZAH_NIGHT),
        (
            "Halikarnassos",
            Resource::Loom,
            HALIKARNASSOS_DAY,
            HALIKARNASSOS_NIGHT,
        ),
        ("Olympia", Resource::Clay, OLYMPIA_DAY, OLYMPIA_NIGHT),
        ("Rhodos", Resource::Ore, RHODOS_DAY, RHODOS_NIGHT),
    ];
    let mut out = Vec::with_capacity(2 * boards.len());
    for (name, resource, day, night) in boards {
        for (side, stages) in [(WonderSide::Day, day), (WonderSide::Night, night)] {
            out.push(RawWonder {
                name,
                side,
                expansion: "",
                stages,
                base_resource: Some(resource),
                power: &[],
            });
        }
    }
    out
}

// ──────────────────────────────────────────────────────────────────────────
//  Leaders-expansion wonders
// ──────────────────────────────────────────────────────────────────────────

// Roma produces no starting resource; its powers are leader costs.
static ROMA_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 1, 0, 1, 1, 0, 0, 0), &[E_VP4]),
    (c(0, 0, 2, 1, 0, 0, 0, 1), &[E_VP6]),
];

static ROMA_NIGHT: &[(Cost, &[Effect])] = &[
    (
        c(0, 1, 0, 1, 0, 0, 0, 0),
        &[Effect::Coins(5), Effect::DrawLeaders(4)],
    ),
    (c(0, 0, 1, 1, 0, 1, 0, 0), &[E_VP3, Effect::RecruitLeader]),
    (c(0, 0, 2, 0, 0, 0, 1, 0), &[E_VP3, Effect::RecruitLeader]),
];

const E_VP6: Effect = Effect::VictoryPoints(6);

static ABU_SIMBEL_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 0, 1, 1, 0, 0, 0, 0), &[E_VP3]),
    (c(0, 1, 0, 0, 1, 0, 0, 0), &[E_VP5]),
    (c(0, 0, 2, 0, 0, 1, 0, 1), &[Effect::EntombLeader]),
];

static ABU_SIMBEL_NIGHT: &[(Cost, &[Effect])] = &[
    (c(0, 0, 0, 2, 0, 0, 0, 1), &[Effect::EntombLeader]),
    (c(0, 2, 0, 0, 0, 1, 0, 0), &[Effect::EntombLeader]),
];

pub fn leaders_wonders() -> Vec<RawWonder> {
    let board = |name, side, stages, base_resource, power| RawWonder {
        name,
        side,
        expansion: "leaders",
        stages,
        base_resource,
        power,
    };
    vec![
        board(
            "Roma",
            WonderSide::Day,
            ROMA_DAY,
            None,
            &[Effect::FreeLeaders],
        ),
        board(
            "Roma",
            WonderSide::Night,
            ROMA_NIGHT,
            None,
            &[Effect::LeaderDiscount {
                own: 2,
                neighbours: 1,
            }],
        ),
        board(
            "Abu Simbel",
            WonderSide::Day,
            ABU_SIMBEL_DAY,
            Some(Resource::Papyrus),
            &[],
        ),
        board(
            "Abu Simbel",
            WonderSide::Night,
            ABU_SIMBEL_NIGHT,
            Some(Resource::Papyrus),
            &[],
        ),
    ]
}
