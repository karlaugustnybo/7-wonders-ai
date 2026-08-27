//! Declarative base-game card and wonder tables (Second Edition reconstruction).
//!
//! This module owns the *content* knowledge: the names, costs, effects, chain
//! links, and player-count markers for every card and wonder. The `engine`
//! crate only reasons about opaque ids plus the `CardDefinition`/`WonderDefinition`
//! data that [`deck`] assembles from these tables.
//!
//! Card data is reconstructed from the C++ reference (`references/cards.csv`,
//! `wonders.csv`) and the official rules. Player-count markers (`copies`) are
//! tuned so that every age deck has exactly `7N` cards for `N` players
//! (see `deck::tests::deck_sizes_are_correct`).
//!
//! Leaders-expansion guilds (4 purple cards) and wonders (Rome, Abu Simbel)
//! are included here with `expansion = "leaders"` so that the registries carry
//! them; the engine activates them only when the Leaders expansion is enabled.

use engine::effects::Effect;
use engine::resources::{Choice, Cost, ResourceSet};
use engine::types::{
    Age, CardCategory, CardColor, Direction, Resource, ResourceCategory, ScienceSymbol, Target,
};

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

/// A declarative wonder definition before it is assigned a stable `WonderId`.
#[derive(Clone, Debug)]
pub struct RawWonder {
    pub name: &'static str,
    pub stages: &'static [(Cost, &'static [Effect])],
    pub base_resource: Option<Resource>,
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

fn raw_choice(n: u8) -> Effect {
    Effect::ProduceChoice(Choice::new(n, ResourceSet::RAW))
}

fn manuf_choice() -> Effect {
    Effect::ProduceChoice(Choice::one(ResourceSet::MANUFACTURED))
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

// ──────────────────────────────────────────────────────────────────────────
//  Base cards
// ──────────────────────────────────────────────────────────────────────────

pub fn base_cards() -> Vec<RawCard> {
    vec![
        // ═══ Age I — Brown (Raw Materials) ════════════════════════════════
        RawCard {
            name: "Lumber Yard",
            age: Age::I,
            color: CardColor::Brown,
            cost: free(),
            effects: vec![one(Resource::Wood)],
            chains_to: &["Sawmill"],
            chains_from: &[],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Stone Pit",
            age: Age::I,
            color: CardColor::Brown,
            cost: free(),
            effects: vec![one(Resource::Stone)],
            chains_to: &["Quarry"],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Clay Pool",
            age: Age::I,
            color: CardColor::Brown,
            cost: free(),
            effects: vec![one(Resource::Clay)],
            chains_to: &["Brickyard"],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Ore Vein",
            age: Age::I,
            color: CardColor::Brown,
            cost: free(),
            effects: vec![one(Resource::Ore)],
            chains_to: &["Foundry"],
            chains_from: &[],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Tree Farm",
            age: Age::I,
            color: CardColor::Brown,
            cost: coin(1),
            effects: vec![choice2(Resource::Wood, Resource::Clay)],
            chains_to: &[],
            chains_from: &[],
            copies: &[6],
            expansion: "",
        },
        RawCard {
            name: "Excavation",
            age: Age::I,
            color: CardColor::Brown,
            cost: coin(1),
            effects: vec![choice2(Resource::Stone, Resource::Clay)],
            chains_to: &[],
            chains_from: &[],
            copies: &[4],
            expansion: "",
        },
        RawCard {
            name: "Clay Pit",
            age: Age::I,
            color: CardColor::Brown,
            cost: coin(1),
            effects: vec![choice2(Resource::Clay, Resource::Ore)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Timber Yard",
            age: Age::I,
            color: CardColor::Brown,
            cost: coin(1),
            effects: vec![choice2(Resource::Stone, Resource::Wood)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Forest Cave",
            age: Age::I,
            color: CardColor::Brown,
            cost: coin(1),
            effects: vec![choice2(Resource::Wood, Resource::Ore)],
            chains_to: &[],
            chains_from: &[],
            copies: &[5],
            expansion: "",
        },
        RawCard {
            name: "Mine",
            age: Age::I,
            color: CardColor::Brown,
            cost: coin(1),
            effects: vec![choice2(Resource::Ore, Resource::Stone)],
            chains_to: &[],
            chains_from: &[],
            copies: &[6],
            expansion: "",
        },
        // ═══ Age I — Grey (Manufactured Goods) ════════════════════════════
        RawCard {
            name: "Loom",
            age: Age::I,
            color: CardColor::Grey,
            cost: free(),
            effects: vec![one(Resource::Loom)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Glassworks",
            age: Age::I,
            color: CardColor::Grey,
            cost: free(),
            effects: vec![one(Resource::Glass)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Press",
            age: Age::I,
            color: CardColor::Grey,
            cost: free(),
            effects: vec![one(Resource::Papyrus)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 6],
            expansion: "",
        },
        // ═══ Age I — Blue (Civilian Structures) ════════════════════════════
        RawCard {
            name: "Altar",
            age: Age::I,
            color: CardColor::Blue,
            cost: free(),
            effects: vec![vp(2)],
            chains_to: &["Temple"],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Theater",
            age: Age::I,
            color: CardColor::Blue,
            cost: free(),
            effects: vec![vp(2)],
            chains_to: &["Statue"],
            chains_from: &[],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Pawnshop",
            age: Age::I,
            color: CardColor::Blue,
            cost: free(),
            effects: vec![vp(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[4, 7],
            expansion: "",
        },
        RawCard {
            name: "Baths",
            age: Age::I,
            color: CardColor::Blue,
            cost: c(0, 0, 1, 0, 0, 0, 0, 0),
            effects: vec![vp(3)],
            chains_to: &["Aqueduct"],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        // ═══ Age I — Yellow (Commercial Structures) ═══════════════════════
        RawCard {
            name: "Tavern",
            age: Age::I,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![coins(5)],
            chains_to: &[],
            chains_from: &[],
            copies: &[4, 5, 7],
            expansion: "",
        },
        RawCard {
            name: "East Trading Post",
            age: Age::I,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![disc(Direction::Right, ResourceCategory::Raw)],
            chains_to: &["Forum"],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "West Trading Post",
            age: Age::I,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![disc(Direction::Left, ResourceCategory::Raw)],
            chains_to: &["Forum"],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Marketplace",
            age: Age::I,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![
                disc(Direction::Left, ResourceCategory::Manufactured),
                disc(Direction::Right, ResourceCategory::Manufactured),
            ],
            chains_to: &["Caravansery"],
            chains_from: &[],
            copies: &[3, 6],
            expansion: "",
        },
        // ═══ Age I — Red (Military Structures) ════════════════════════════
        RawCard {
            name: "Stockade",
            age: Age::I,
            color: CardColor::Red,
            cost: c(0, 1, 0, 0, 0, 0, 0, 0),
            effects: vec![shields(1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Barracks",
            age: Age::I,
            color: CardColor::Red,
            cost: c(0, 0, 0, 1, 0, 0, 0, 0),
            effects: vec![shields(1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Guard Tower",
            age: Age::I,
            color: CardColor::Red,
            cost: c(0, 0, 1, 0, 0, 0, 0, 0),
            effects: vec![shields(1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 4],
            expansion: "",
        },
        // ═══ Age I — Green (Scientific Structures) ════════════════════════
        RawCard {
            name: "Apothecary",
            age: Age::I,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 0, 0, 0, 1),
            effects: vec![sci(ScienceSymbol::Compass)],
            chains_to: &["Stables", "Dispensary"],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Workshop",
            age: Age::I,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 1, 0, 0, 0),
            effects: vec![sci(ScienceSymbol::Gear)],
            chains_to: &["Archery Range", "Laboratory"],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Scriptorium",
            age: Age::I,
            color: CardColor::Green,
            cost: c(0, 0, 0, 0, 0, 1, 0, 0),
            effects: vec![sci(ScienceSymbol::Tablet)],
            chains_to: &["Courthouse", "Library"],
            chains_from: &[],
            copies: &[3, 4],
            expansion: "",
        },
        // ═══ Age II — Brown (Raw Materials) ══════════════════════════════
        RawCard {
            name: "Sawmill",
            age: Age::II,
            color: CardColor::Brown,
            cost: coin(1),
            effects: two(Resource::Wood),
            chains_to: &[],
            chains_from: &["Lumber Yard"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Quarry",
            age: Age::II,
            color: CardColor::Brown,
            cost: coin(1),
            effects: two(Resource::Stone),
            chains_to: &[],
            chains_from: &["Stone Pit"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Brickyard",
            age: Age::II,
            color: CardColor::Brown,
            cost: coin(1),
            effects: two(Resource::Clay),
            chains_to: &[],
            chains_from: &["Clay Pool"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Foundry",
            age: Age::II,
            color: CardColor::Brown,
            cost: coin(1),
            effects: two(Resource::Ore),
            chains_to: &[],
            chains_from: &["Ore Vein"],
            copies: &[3, 4],
            expansion: "",
        },
        // ═══ Age II — Grey (Manufactured Goods) ═══════════════════════════
        RawCard {
            name: "Loom",
            age: Age::II,
            color: CardColor::Grey,
            cost: free(),
            effects: vec![one(Resource::Loom)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Glassworks",
            age: Age::II,
            color: CardColor::Grey,
            cost: free(),
            effects: vec![one(Resource::Glass)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Press",
            age: Age::II,
            color: CardColor::Grey,
            cost: free(),
            effects: vec![one(Resource::Papyrus)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 5],
            expansion: "",
        },
        // ═══ Age II — Blue (Civilian Structures) ═════════════════════════
        RawCard {
            name: "Temple",
            age: Age::II,
            color: CardColor::Blue,
            cost: c(0, 1, 1, 0, 1, 0, 0, 0),
            effects: vec![vp(3)],
            chains_to: &["Pantheon"],
            chains_from: &["Altar"],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Courthouse",
            age: Age::II,
            color: CardColor::Blue,
            cost: c(0, 0, 2, 0, 0, 0, 0, 1),
            effects: vec![vp(4)],
            chains_to: &[],
            chains_from: &["Scriptorium"],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Statue",
            age: Age::II,
            color: CardColor::Blue,
            cost: c(0, 1, 0, 2, 0, 0, 0, 0),
            effects: vec![vp(4)],
            chains_to: &["Gardens"],
            chains_from: &["Theater"],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Aqueduct",
            age: Age::II,
            color: CardColor::Blue,
            cost: c(0, 0, 0, 3, 0, 0, 0, 0),
            effects: vec![vp(5)],
            chains_to: &[],
            chains_from: &["Baths"],
            copies: &[3, 7],
            expansion: "",
        },
        // ═══ Age II — Yellow (Commercial Structures) ═════════════════════
        RawCard {
            name: "Forum",
            age: Age::II,
            color: CardColor::Yellow,
            cost: c(0, 0, 2, 0, 0, 0, 0, 0),
            effects: vec![manuf_choice()],
            chains_to: &["Haven"],
            chains_from: &["East Trading Post", "West Trading Post"],
            copies: &[3, 6, 7],
            expansion: "",
        },
        RawCard {
            name: "Caravansery",
            age: Age::II,
            color: CardColor::Yellow,
            cost: c(0, 2, 0, 0, 0, 0, 0, 0),
            effects: vec![raw_choice(2)],
            chains_to: &["Lighthouse"],
            chains_from: &["Marketplace"],
            copies: &[3, 5, 6],
            expansion: "",
        },
        RawCard {
            name: "Vineyard",
            age: Age::II,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![cp(Target::AllPlayers, CardCategory::Brown, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Bazar",
            age: Age::II,
            color: CardColor::Yellow,
            cost: free(),
            effects: vec![cp(Target::AllPlayers, CardCategory::Grey, 2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[4, 7],
            expansion: "",
        },
        // ═══ Age II — Red (Military Structures) ══════════════════════════
        RawCard {
            name: "Walls",
            age: Age::II,
            color: CardColor::Red,
            cost: c(0, 0, 0, 3, 0, 0, 0, 0),
            effects: vec![shields(2)],
            chains_to: &["Fortifications"],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Training Ground",
            age: Age::II,
            color: CardColor::Red,
            cost: c(0, 1, 0, 2, 0, 0, 0, 0),
            effects: vec![shields(2)],
            chains_to: &["Circus"],
            chains_from: &[],
            copies: &[4, 6, 7],
            expansion: "",
        },
        RawCard {
            name: "Stables",
            age: Age::II,
            color: CardColor::Red,
            cost: c(0, 1, 1, 1, 0, 0, 0, 0),
            effects: vec![shields(2)],
            chains_to: &[],
            chains_from: &["Apothecary"],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Archery Range",
            age: Age::II,
            color: CardColor::Red,
            cost: c(0, 2, 0, 1, 0, 0, 0, 0),
            effects: vec![shields(2)],
            chains_to: &[],
            chains_from: &["Workshop"],
            copies: &[3, 6],
            expansion: "",
        },
        // ═══ Age II — Green (Scientific Structures) ═══════════════════════
        RawCard {
            name: "Dispensary",
            age: Age::II,
            color: CardColor::Green,
            cost: c(0, 0, 0, 2, 1, 0, 0, 0),
            effects: vec![sci(ScienceSymbol::Compass)],
            chains_to: &["Arena", "Lodge"],
            chains_from: &["Apothecary"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Laboratory",
            age: Age::II,
            color: CardColor::Green,
            cost: c(0, 0, 2, 0, 0, 1, 0, 0),
            effects: vec![sci(ScienceSymbol::Gear)],
            chains_to: &["Siege Workshop", "Observatory"],
            chains_from: &["Workshop"],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Library",
            age: Age::II,
            color: CardColor::Green,
            cost: c(0, 0, 0, 2, 0, 0, 0, 1),
            effects: vec![sci(ScienceSymbol::Tablet)],
            chains_to: &["Senate", "University"],
            chains_from: &["Scriptorium"],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "School",
            age: Age::II,
            color: CardColor::Green,
            cost: c(0, 1, 0, 0, 0, 1, 0, 0),
            effects: vec![sci(ScienceSymbol::Tablet)],
            chains_to: &["Academy", "Study"],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        // ═══ Age III — Blue (Civilian Structures) ═════════════════════════
        RawCard {
            name: "Gardens",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 1, 2, 0, 0, 0, 0, 0),
            effects: vec![vp(5)],
            chains_to: &[],
            chains_from: &["Statue"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Town Hall",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 0, 0, 2, 1, 1, 0, 0),
            effects: vec![vp(6)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 5, 6],
            expansion: "",
        },
        RawCard {
            name: "Senate",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 2, 0, 1, 0, 0, 1, 0),
            effects: vec![vp(6)],
            chains_to: &[],
            chains_from: &["Library"],
            copies: &[3, 5],
            expansion: "",
        },
        RawCard {
            name: "Pantheon",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 0, 2, 1, 1, 1, 1, 0),
            effects: vec![vp(7)],
            chains_to: &[],
            chains_from: &["Temple"],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Palace",
            age: Age::III,
            color: CardColor::Blue,
            cost: c(0, 1, 1, 1, 1, 1, 1, 1),
            effects: vec![vp(8)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        // ═══ Age III — Yellow (Commercial Structures) ═══════════════════
        RawCard {
            name: "Haven",
            age: Age::III,
            color: CardColor::Yellow,
            cost: c(0, 1, 0, 1, 0, 0, 0, 1),
            effects: vec![vp(1), cp(Target::Self_, CardCategory::Brown, 1)],
            chains_to: &[],
            chains_from: &["Forum"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Lighthouse",
            age: Age::III,
            color: CardColor::Yellow,
            cost: c(0, 0, 0, 1, 1, 0, 0, 0),
            effects: vec![vp(1), cp(Target::Self_, CardCategory::Yellow, 1)],
            chains_to: &[],
            chains_from: &["Caravansery"],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Chamber of Commerce",
            age: Age::III,
            color: CardColor::Yellow,
            cost: c(0, 0, 0, 2, 0, 1, 0, 0),
            effects: vec![vp(2), cp(Target::Self_, CardCategory::Grey, 2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[4, 6],
            expansion: "",
        },
        RawCard {
            name: "Arena",
            age: Age::III,
            color: CardColor::Yellow,
            cost: c(0, 0, 0, 2, 1, 0, 0, 0),
            effects: vec![vp(1), cp(Target::Self_, CardCategory::Wonder, 3)],
            chains_to: &[],
            chains_from: &["Dispensary"],
            copies: &[3, 5, 7],
            expansion: "",
        },
        // ═══ Age III — Red (Military Structures) ═════════════════════════
        RawCard {
            name: "Fortifications",
            age: Age::III,
            color: CardColor::Red,
            cost: c(0, 0, 0, 1, 3, 0, 0, 0),
            effects: vec![shields(3)],
            chains_to: &[],
            chains_from: &["Walls"],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Circus",
            age: Age::III,
            color: CardColor::Red,
            cost: c(0, 0, 0, 3, 1, 0, 0, 0),
            effects: vec![shields(3)],
            chains_to: &[],
            chains_from: &["Training Ground"],
            copies: &[4, 5, 6],
            expansion: "",
        },
        RawCard {
            name: "Arsenal",
            age: Age::III,
            color: CardColor::Red,
            cost: c(0, 2, 0, 1, 0, 0, 0, 1),
            effects: vec![shields(3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Siege Workshop",
            age: Age::III,
            color: CardColor::Red,
            cost: c(0, 1, 3, 0, 0, 0, 0, 0),
            effects: vec![shields(3)],
            chains_to: &[],
            chains_from: &["Laboratory"],
            copies: &[3, 5],
            expansion: "",
        },
        // ═══ Age III — Green (Scientific Structures) ══════════════════════
        RawCard {
            name: "Lodge",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 0, 2, 0, 0, 0, 1, 1),
            effects: vec![sci(ScienceSymbol::Compass)],
            chains_to: &[],
            chains_from: &["Dispensary"],
            copies: &[3, 6],
            expansion: "",
        },
        RawCard {
            name: "Observatory",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 0, 0, 2, 1, 0, 0, 1),
            effects: vec![sci(ScienceSymbol::Gear)],
            chains_to: &[],
            chains_from: &["Laboratory"],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "University",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 2, 0, 0, 1, 1, 0, 0),
            effects: vec![sci(ScienceSymbol::Tablet)],
            chains_to: &[],
            chains_from: &["Library"],
            copies: &[3, 4],
            expansion: "",
        },
        RawCard {
            name: "Academy",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 0, 0, 3, 1, 0, 0, 0),
            effects: vec![sci(ScienceSymbol::Compass)],
            chains_to: &[],
            chains_from: &["School"],
            copies: &[3, 7],
            expansion: "",
        },
        RawCard {
            name: "Study",
            age: Age::III,
            color: CardColor::Green,
            cost: c(0, 1, 0, 0, 0, 1, 1, 0),
            effects: vec![sci(ScienceSymbol::Gear)],
            chains_to: &[],
            chains_from: &["School"],
            copies: &[3, 5],
            expansion: "",
        },
        // ═══ Age III — Purple (Guilds) ════════════════════════════════════
        RawCard {
            name: "Workers Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 1, 1, 2, 0, 0, 0, 0),
            effects: vec![pp(Target::Neighbours, CardCategory::Brown, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Craftsmens Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 0, 2, 2, 0, 0, 0),
            effects: vec![pp(Target::Neighbours, CardCategory::Grey, 2)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Traders Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 0, 0, 0, 1, 1, 1),
            effects: vec![pp(Target::Neighbours, CardCategory::Yellow, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Philosophers Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 3, 0, 0, 0, 1, 1),
            effects: vec![pp(Target::Neighbours, CardCategory::Green, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Spies Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 3, 0, 1, 0, 0, 0),
            effects: vec![pp(Target::Neighbours, CardCategory::Red, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[3],
            expansion: "",
        },
        RawCard {
            name: "Magistrates Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 3, 0, 1, 0, 0, 0, 1),
            effects: vec![pp(Target::Neighbours, CardCategory::Blue, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[4],
            expansion: "",
        },
        RawCard {
            name: "Shipowners Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 3, 0, 0, 0, 1, 1, 0),
            effects: vec![
                pp(Target::Neighbours, CardCategory::Brown, 1),
                pp(Target::Neighbours, CardCategory::Grey, 1),
                pp(Target::Neighbours, CardCategory::Purple, 1),
            ],
            chains_to: &[],
            chains_from: &[],
            copies: &[4],
            expansion: "",
        },
        RawCard {
            name: "Strategists Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 0, 1, 2, 0, 0, 1),
            effects: vec![],
            chains_to: &[],
            chains_from: &[],
            copies: &[5],
            expansion: "",
        },
        RawCard {
            name: "Scientists Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 2, 0, 2, 0, 0, 1, 0),
            effects: vec![Effect::WildcardScience],
            chains_to: &[],
            chains_from: &[],
            copies: &[6],
            expansion: "",
        },
        RawCard {
            name: "Builders Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 2, 2, 0, 1, 0, 0),
            effects: vec![pp(Target::AllPlayers, CardCategory::Wonder, 1)],
            chains_to: &[],
            chains_from: &[],
            copies: &[7],
            expansion: "",
        },
        // ═══ Age III — Leaders Guilds (Leaders expansion) ════════════════
        RawCard {
            name: "Gamers Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 2, 0, 2, 0, 0, 1, 0),
            effects: vec![],
            chains_to: &[],
            chains_from: &[],
            copies: &[5],
            expansion: "leaders",
        },
        RawCard {
            name: "Courtesans Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 3, 0, 0, 1, 0, 1),
            effects: vec![],
            chains_to: &[],
            chains_from: &[],
            copies: &[6],
            expansion: "leaders",
        },
        RawCard {
            name: "Diplomats Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 3, 0, 1, 0, 0, 0),
            effects: vec![],
            chains_to: &[],
            chains_from: &[],
            copies: &[7],
            expansion: "leaders",
        },
        RawCard {
            name: "Architects Guild",
            age: Age::III,
            color: CardColor::Purple,
            cost: c(0, 0, 2, 2, 0, 1, 0, 0),
            effects: vec![pp(Target::Neighbours, CardCategory::Purple, 3)],
            chains_to: &[],
            chains_from: &[],
            copies: &[5],
            expansion: "leaders",
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Base wonders (Side A)
// ──────────────────────────────────────────────────────────────────────────

static GIZAH_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Stone), &[E_VP3]),
    (cost_two(Resource::Wood), &[E_VP5]),
    (cost_four(Resource::Stone), &[E_VP7]),
];

static BABYLON_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Clay), &[E_VP3]),
    (cost_two(Resource::Wood), &[E_WILD_SCI]),
    (cost_four(Resource::Clay), &[E_VP7]),
];

static OLYMPIA_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Wood), &[E_VP3]),
    (cost_two(Resource::Stone), &[E_FREE_BUILD]),
    (cost_two(Resource::Ore), &[E_VP7]),
];

static RHODOS_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Wood), &[E_VP3]),
    (cost_three(Resource::Clay), &[E_SHIELDS2]),
    (cost_four(Resource::Ore), &[E_VP7]),
];

static EPHESOS_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Stone), &[E_VP3]),
    (cost_two(Resource::Wood), &[E_COINS9]),
    (cost_two(Resource::Papyrus), &[E_VP7]),
];

static ALEXANDRIA_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Stone), &[E_VP3]),
    (cost_two(Resource::Ore), &[E_RAW_CHOICE]),
    (cost_two(Resource::Glass), &[E_VP7]),
];

static HALIKARNASSOS_A: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Clay), &[E_VP3]),
    (cost_three(Resource::Ore), &[E_DISCARD_BUILD]),
    (cost_two(Resource::Loom), &[E_VP7]),
];

// Effect constants for wonder stages
const E_VP3: Effect = Effect::VictoryPoints(3);
const E_VP5: Effect = Effect::VictoryPoints(5);
const E_VP7: Effect = Effect::VictoryPoints(7);
const E_SHIELDS2: Effect = Effect::Military(2);
const E_COINS9: Effect = Effect::Coins(9);
const E_WILD_SCI: Effect = Effect::WildcardScience;
const E_FREE_BUILD: Effect = Effect::FreeBuild { category: None };
const E_RAW_CHOICE: Effect = Effect::ProduceChoice(Choice {
    amount: 1,
    allowed: ResourceSet::RAW,
});
const E_DISCARD_BUILD: Effect = Effect::FreeBuildAnyPreviousAge;

const fn cost_two(r: Resource) -> Cost {
    let mut resources = [0u8; 7];
    resources[r as usize] = 2;
    Cost {
        coins: 0,
        resources,
    }
}

const fn cost_three(r: Resource) -> Cost {
    let mut resources = [0u8; 7];
    resources[r as usize] = 3;
    Cost {
        coins: 0,
        resources,
    }
}

const fn cost_four(r: Resource) -> Cost {
    let mut resources = [0u8; 7];
    resources[r as usize] = 4;
    Cost {
        coins: 0,
        resources,
    }
}

pub fn base_wonders() -> Vec<RawWonder> {
    vec![
        RawWonder {
            name: "Gizah",
            stages: GIZAH_A,
            base_resource: Some(Resource::Stone),
        },
        RawWonder {
            name: "Babylon",
            stages: BABYLON_A,
            base_resource: Some(Resource::Clay),
        },
        RawWonder {
            name: "Olympia",
            stages: OLYMPIA_A,
            base_resource: Some(Resource::Wood),
        },
        RawWonder {
            name: "Rhodos",
            stages: RHODOS_A,
            base_resource: Some(Resource::Ore),
        },
        RawWonder {
            name: "Ephesos",
            stages: EPHESOS_A,
            base_resource: Some(Resource::Papyrus),
        },
        RawWonder {
            name: "Alexandria",
            stages: ALEXANDRIA_A,
            base_resource: Some(Resource::Glass),
        },
        RawWonder {
            name: "Halikarnassos",
            stages: HALIKARNASSOS_A,
            base_resource: Some(Resource::Loom),
        },
    ]
}

// ──────────────────────────────────────────────────────────────────────────
//  Leaders-expansion wonders
// ──────────────────────────────────────────────────────────────────────────

static ROMA_DAY: &[(Cost, &[Effect])] = &[
    (c(0, 1, 0, 1, 1, 0, 0, 0), &[E_VP4]),
    (c(0, 0, 1, 2, 0, 0, 0, 1), &[E_VP6]),
];

const E_VP4: Effect = Effect::VictoryPoints(4);
const E_VP6: Effect = Effect::VictoryPoints(6);

static ABU_SIMBEL_DAY: &[(Cost, &[Effect])] = &[
    (cost_two(Resource::Stone), &[E_VP3]),
    (cost_two(Resource::Wood), &[E_VP5]),
    (cost_two(Resource::Clay), &[E_VP7]),
];

pub fn leaders_wonders() -> Vec<RawWonder> {
    vec![
        RawWonder {
            name: "Roma",
            stages: ROMA_DAY,
            base_resource: None,
        },
        RawWonder {
            name: "Abu Simbel",
            stages: ABU_SIMBEL_DAY,
            base_resource: None,
        },
    ]
}
