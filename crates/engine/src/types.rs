//! Core identifiers and enums for the 7 Wonders rules engine.
//!
//! These mirror the strongly-typed entities described in the technical
//! specification (section 4). Exhaustive enums let the compiler verify that
//! every variant is handled when new mechanics are added.

#![allow(clippy::needless_range_loop)]

use std::fmt;

/// A player seat index into the table. Players are seated in a ring and
/// indexed `0..num_players`. Neighbours wrap around modulo `num_players`.
pub type PlayerId = u8;

/// A deterministic game seed. Two games with identical config, seed and
/// policies must produce identical state sequences.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Seed(pub u64);

/// The three ages of a base game, played in order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Age {
    I,
    II,
    III,
}

impl Age {
    /// All ages in play order.
    pub const ALL: [Age; 3] = [Age::I, Age::II, Age::III];

    /// Zero-based index, useful for array indexing.
    pub fn index(self) -> usize {
        match self {
            Age::I => 0,
            Age::II => 1,
            Age::III => 2,
        }
    }

    pub fn from_index(i: usize) -> Age {
        match i {
            0 => Age::I,
            1 => Age::II,
            _ => Age::III,
        }
    }

    /// Military conflict reward granted to a player who defeats a neighbour
    /// at the end of this age.
    pub fn victory_token(self) -> i16 {
        match self {
            Age::I => 1,
            Age::II => 3,
            Age::III => 5,
        }
    }

    /// Passing direction for the drafting phase of this age.
    /// Age I and III pass to the left; Age II passes to the right.
    pub fn pass_direction(self) -> Direction {
        match self {
            Age::I | Age::III => Direction::Left,
            Age::II => Direction::Right,
        }
    }

    pub fn next(self) -> Option<Age> {
        match self {
            Age::I => Some(Age::II),
            Age::II => Some(Age::III),
            Age::III => None,
        }
    }
}

impl fmt::Display for Age {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Age::I => write!(f, "I"),
            Age::II => write!(f, "II"),
            Age::III => write!(f, "III"),
        }
    }
}

/// Card colour. `Black` is reserved for the Cities expansion and is included
/// here so the enum is stable across expansions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CardColor {
    Brown,  // raw materials
    Grey,   // manufactured goods
    Blue,   // civilian structures (victory points)
    Yellow, // commercial structures (coins / conditional VPs)
    Red,    // military structures (shields)
    Green,  // scientific structures (science symbols)
    Purple, // guilds (Age III only)
    Black,  // Cities expansion (reserved)
}

impl CardColor {
    pub const ALL: [CardColor; 8] = [
        CardColor::Brown,
        CardColor::Grey,
        CardColor::Blue,
        CardColor::Yellow,
        CardColor::Red,
        CardColor::Green,
        CardColor::Purple,
        CardColor::Black,
    ];

    pub fn raw_category(self) -> bool {
        matches!(self, CardColor::Brown)
    }
    pub fn manufactured_category(self) -> bool {
        matches!(self, CardColor::Grey)
    }
    pub fn is_resource(self) -> bool {
        matches!(self, CardColor::Brown | CardColor::Grey)
    }
}

/// The seven resources. The first four are raw materials (brown); the last
/// three are manufactured goods (grey).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Resource {
    Wood,
    Stone,
    Clay,
    Ore,
    Glass,
    Papyrus,
    Loom,
}

impl Resource {
    /// All resources in a fixed canonical order.
    pub const ALL: [Resource; 7] = [
        Resource::Wood,
        Resource::Stone,
        Resource::Clay,
        Resource::Ore,
        Resource::Glass,
        Resource::Papyrus,
        Resource::Loom,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(i: usize) -> Resource {
        Resource::ALL[i % 7]
    }

    /// Raw materials (brown) vs manufactured goods (grey).
    pub fn is_raw(self) -> bool {
        matches!(
            self,
            Resource::Wood | Resource::Stone | Resource::Clay | Resource::Ore
        )
    }
    pub fn is_manufactured(self) -> bool {
        !self.is_raw()
    }
}

/// The three science symbols shown on green cards.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ScienceSymbol {
    Tablet,
    Compass,
    Gear,
}

impl ScienceSymbol {
    pub const ALL: [ScienceSymbol; 3] = [
        ScienceSymbol::Tablet,
        ScienceSymbol::Compass,
        ScienceSymbol::Gear,
    ];
    pub fn index(self) -> usize {
        match self {
            ScienceSymbol::Tablet => 0,
            ScienceSymbol::Compass => 1,
            ScienceSymbol::Gear => 2,
        }
    }
}

/// Relative direction around the table. `Left` is the next seat index
/// (`i+1`), `Right` is the previous seat index (`i-1`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Direction {
    Left,
    Right,
}

/// Fleet color for the Armada expansion (4 tracks on the Dockyard board).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FleetColor {
    Red,
    Yellow,
    Blue,
    Green,
}

impl FleetColor {
    pub const ALL: [FleetColor; 4] = [
        FleetColor::Red,
        FleetColor::Yellow,
        FleetColor::Blue,
        FleetColor::Green,
    ];
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Island level for the Armada expansion.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IslandLevel {
    One,
    Two,
    Three,
}

/// Extended direction for cards that target 2 seats away (Armada boarding/far trade).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ExtendedDirection {
    RightRight,
    LeftLeft,
}

/// Categories of resources used by discount effects.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ResourceCategory {
    Raw,
    Manufactured,
    Any,
}

/// A target used by conditional victory-point / coin effects.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Target {
    Self_,
    Left,
    Right,
    Neighbours,
    /// The player and both neighbours (Vineyard, Bazar, Builders Guild).
    SelfAndNeighbours,
}

/// Categories of built cards used by conditional effects.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CardCategory {
    Brown,
    Grey,
    Blue,
    Yellow,
    Red,
    Green,
    Purple,
    Black,
    Wonder,
    /// Any colour (counts all built cards).
    Any,
}

impl CardCategory {
    pub fn matches_color(self, color: CardColor) -> bool {
        match self {
            CardCategory::Any => true,
            CardCategory::Wonder => false,
            CardCategory::Brown => color == CardColor::Brown,
            CardCategory::Grey => color == CardColor::Grey,
            CardCategory::Blue => color == CardColor::Blue,
            CardCategory::Yellow => color == CardColor::Yellow,
            CardCategory::Red => color == CardColor::Red,
            CardCategory::Green => color == CardColor::Green,
            CardCategory::Purple => color == CardColor::Purple,
            CardCategory::Black => color == CardColor::Black,
        }
    }
}

/// Lightweight card identifier. Card definitions live in the `content` crate;
/// the engine only reasons about opaque ids plus the `CardDefinition` data
/// attached to them at setup time.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CardId(pub u32);

impl CardId {
    pub fn new(id: u32) -> CardId {
        CardId(id)
    }
    pub fn raw(self) -> u32 {
        self.0
    }
}

/// Wonder identifier. Definitions live in `content`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct WonderId(pub u8);

/// A wonder stage index (0-based). Base wonders have up to 3 stages.
pub type StageIndex = u8;

/// Turn counter within an age (1..=6 for base drafting).
pub type Turn = u8;

/// Stable numeric game identifier used for telemetry/replay.
pub type GameId = u64;

/// The two editions of 7 Wonders (spec section 9).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Edition {
    First,
    Second,
}

#[allow(clippy::derivable_impls)] // default is Second, not the derived First
impl Default for Edition {
    fn default() -> Edition {
        Edition::Second
    }
}

/// Which expansions are enabled. The base game ([`ExpansionSet::BASE`], also
/// the default) is all `false`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ExpansionSet {
    pub leaders: bool,
    pub cities: bool,
    pub armada: bool,
    pub edifice: bool,
    pub babel: bool,
    pub great_projects: bool,
    /// Shuffle the 15 Expert leaders into the Leaders deck.
    pub expert_leaders: bool,
    /// Promo guilds (Architects; Mourners with Cities). Off by default, so
    /// standard games keep the boxed guild pool.
    pub promos: bool,
    /// Deal Carthage without the Edifice expansion it ships in (BGA's
    /// "additional wonders"; the rulebook allows it with any expansion).
    pub additional_wonders: bool,
}

impl ExpansionSet {
    pub const BASE: ExpansionSet = ExpansionSet {
        leaders: false,
        cities: false,
        armada: false,
        edifice: false,
        babel: false,
        great_projects: false,
        expert_leaders: false,
        promos: false,
        additional_wonders: false,
    };
    pub const LEADERS: ExpansionSet = ExpansionSet {
        leaders: true,
        cities: false,
        armada: false,
        edifice: false,
        babel: false,
        great_projects: false,
        expert_leaders: false,
        promos: false,
        additional_wonders: false,
    };
    pub fn is_base_only(self) -> bool {
        self == ExpansionSet::BASE
    }
}

impl Default for ExpansionSet {
    fn default() -> ExpansionSet {
        ExpansionSet::BASE
    }
}

/// Lightweight leader card identifier (Leaders expansion).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct LeaderId(pub u32);
