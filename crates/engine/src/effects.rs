//! Declarative effect model (spec section 15).
//!
//! Ordinary cards are data: a `CardDefinition` carries a list of `Effect`s that
//! the engine interprets. Unusual mechanics (~10%) may be handled by
//! dedicated code later; the common mechanics are all declarative here.

use crate::resources::{Choice, ResourceSet};
use crate::types::{CardCategory, Direction, ResourceCategory, ScienceSymbol, Target};

/// A single card or wonder-stage effect.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Effect {
    /// Grant a flat amount of coins immediately on build.
    Coins(i16),

    /// Grant flat victory points on build / scoring.
    VictoryPoints(i16),

    /// Produce one fixed resource (added to production).
    Produce(crate::types::Resource),

    /// Produce a choice of resources (one independent pick from `allowed`).
    ProduceChoice(Choice),

    /// Grant military shields.
    Military(i8),

    /// Grant a science symbol.
    Science(ScienceSymbol),

    /// Discount neighbour purchases of `category` from `direction` to 1 coin.
    Discount {
        direction: Direction,
        category: ResourceCategory,
    },

    /// `multiplier` victory points per matching built card of `category`
    /// among `target` (own / neighbours / etc.), scored at game end.
    PointsPer {
        target: Target,
        category: CardCategory,
        multiplier: i8,
    },

    /// `multiplier` coins per matching built card of `category` among
    /// `target`, granted on build.
    CoinsPer {
        target: Target,
        category: CardCategory,
        multiplier: i8,
    },

    /// Build any one free structure from a previous age (chain/free-build).
    /// Reserved for guild / wonder effects; not used by base free-build which
    /// is handled via `chain_from` on cards.
    FreeBuildAnyPreviousAge,

    /// Copy a purple guild's effect (Scientists Guild-style wildcards are
    /// `Science` effects; this is reserved for future guild copy effects).
    CopyGuild,

    /// Grant a free science symbol choice (wildcard). The player picks any
    /// one of the three symbols at game end.
    WildcardScience,

    /// Reduce coin cost of building a card by... (reserved, not used in base).
    FreeBuild {
        category: Option<crate::types::CardColor>,
    },

    // ---- Cities expansion (Phase 18) ----
    /// Force all opponents to pay `amount` coins to the bank, taking debt
    /// tokens for any unpaid portion (Cities: monetary loss cards).
    MonetaryLoss(i16),

    /// Grant a diplomacy token (Cities).
    Diplomacy,

    /// Grant a mask symbol: copy a science symbol from a neighbor's green
    /// card at game end (Cities: Pigeon Loft, Spy Ring, Torture Chamber).
    MaskScience,

    /// Commercial rebate: the first resource purchased from `direction` each
    /// turn costs 1 fewer coin (Cities: Clandestine Dock).
    CommercialRebate { direction: Direction },

    /// Produce any one resource the player does not already produce (Cities:
    /// Secret Warehouse, Black Market).
    ProduceMissing,

    /// Wonder stages cost no resources from now on (Cities: Architect Cabinet).
    FreeWonderStages,

    // ---- Armada expansion (Phase 19) ----
    /// Grant naval shields (Armada: Coastal Defenses, islands, etc.).
    NavalShields(i8),

    /// Advance a fleet one space for free (Armada: Shipyard, Construction Yard, etc.).
    /// `None` means player chooses which fleet.
    AdvanceFleet {
        color: Option<crate::types::FleetColor>,
    },

    /// Trigger a boarding/incursion with the player 2 seats away (Armada: Dock, Quay, Jetty).
    Boarding {
        direction: crate::types::ExtendedDirection,
    },

    /// Draw the top island card of `level` and put it in play (Armada: green cards).
    DrawIsland { level: crate::types::IslandLevel },

    /// Grant a science symbol matching the one the player has most of (Armada: Explorer's Office, etc.).
    ScienceMostOwned,

    /// All other players lose 1 coin per their own commercial level (Armada: Pirate cards).
    PirateTax,

    /// `multiplier` VP per own commercial level at game end (Armada: Customs Office).
    PointsPerCommercialLevel { multiplier: i8 },
}

impl Effect {
    /// Whether this effect contributes a permanent production capability
    /// rather than an immediate/scoring effect.
    pub fn is_production(&self) -> bool {
        matches!(
            self,
            Effect::Produce(_) | Effect::ProduceChoice(_) | Effect::ProduceMissing
        )
    }

    /// Whether this effect grants a science symbol or wildcard.
    pub fn is_science(&self) -> bool {
        matches!(
            self,
            Effect::Science(_)
                | Effect::WildcardScience
                | Effect::MaskScience
                | Effect::ScienceMostOwned
        )
    }
}

/// Convenience constructors.
impl Effect {
    pub fn produce(r: crate::types::Resource) -> Effect {
        Effect::Produce(r)
    }
    pub fn produce_one_of(allowed: ResourceSet) -> Effect {
        Effect::ProduceChoice(Choice::one(allowed))
    }
    pub fn shields(n: i8) -> Effect {
        Effect::Military(n)
    }
    pub fn vp(n: i16) -> Effect {
        Effect::VictoryPoints(n)
    }
    pub fn coins(n: i16) -> Effect {
        Effect::Coins(n)
    }
}
