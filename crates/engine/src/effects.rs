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

    /// Grant a free science symbol choice (wildcard). The player picks any
    /// one of the three symbols at game end.
    WildcardScience,

    /// Victory points scored at game end only if every stage of the player's
    /// Wonder is built (Decorators Guild).
    VictoryPointsIfWonderComplete(i16),

    /// Babylon (Night): play the card normally discarded at the end of each
    /// Age as an extra turn after everyone else's last card.
    PlayLastCard,

    /// Halikarnassos: at the end of the turn this enters play, build one card
    /// from the discard pile for free.
    BuildFromDiscard,

    /// Olympia (Day): the first card of each colour the player builds is free.
    FreeFirstCardOfEachColor,

    /// Olympia (Night): the first card the player builds in each Age is free.
    FreeFirstCardOfEachAge,

    /// Olympia (Night): the card played on the last turn of each Age is free.
    FreeLastCardOfEachAge,

    // ---- Cities expansion ----
    // Coin gains and losses that touch other players resolve at the end of
    // the turn: every gain first, then every loss (Cities rulebook, "Losing
    // Coins and Debts").
    /// Every other player loses `n` coins, taking a Debt for each coin not
    /// paid (Hideout, Lair, Opium cards, Brotherhood, Petra Night).
    MonetaryLoss(i16),

    /// Every other player loses `n` coins per Military Victory token they
    /// hold (Sepulcher, Cenotaph).
    MonetaryLossPerVictoryToken(i16),

    /// Every other player loses `n` coins per Wonder stage they have built
    /// (Chamber of Builders).
    MonetaryLossPerWonderStage(i16),

    /// Both neighbours gain `n` coins from the bank (Dive, Gambling Den).
    CoinsToNeighbours(i16),

    /// Every other player gains `n` coins from the bank (Customs, Trade
    /// Center, Mint).
    CoinsToOthers(i16),

    /// Take the Military Victory token of `age` (worth 1, 3 or 5); each
    /// neighbour takes a Debt worth -1 (Raider Camp, Fort, Garrison).
    Raid(crate::types::Age),

    /// `points` VP per Military Victory token held by `target`, counting only
    /// tokens of `age`'s value, or every token when `age` is `None`. Scored
    /// at game end (Cells, Guardhouse, Prison, Slave Market, Mourners Guild).
    PointsPerVictoryToken {
        target: Target,
        age: Option<crate::types::Age>,
        points: i8,
    },

    /// Gain `n` coins per Military Victory token held (Slave Market).
    CoinsPerVictoryToken(i16),

    /// Gain `n` coins per Military Defeat token, then discard every Defeat
    /// token (Memorial).
    RedeemDefeatTokens(i16),

    /// Take a Diplomacy token: skip the next Military Conflict.
    Diplomacy,

    /// At game end, copy the science symbol of one green card in a
    /// neighbouring city; each card can be copied once (Pigeonhole, Band of
    /// Spies, Torture Chamber).
    MaskScience,

    /// Once per turn, the resources bought from `direction` cost 1 coin less
    /// in total (West and East Clandestine Wharf).
    CommercialRebate { direction: Direction },

    /// Each neighbour's starting resource costs 1 coin less to buy
    /// (Smuggler's Cache).
    StartingResourceRebate,

    /// Once per turn, one extra resource among those the player produces
    /// with Brown and Grey cards and the starting resource (Secret
    /// Warehouse).
    ProduceExtraOwned,

    /// Once per turn, one resource the player does not produce with Brown
    /// and Grey cards or the starting resource (Black Market).
    ProduceMissing,

    /// Wonder stages cost no resources from now on; coins are still paid
    /// (Architect Firm).
    FreeWonderStages,

    /// Board power: the stages can be built in any order (Siracusa, official
    /// FAQ).
    StagesAnyOrder,

    /// At the end of the turn, build one card from the discard pile for
    /// free, after Halikarnassos and Solomon (Forging Agency).
    BuildFromDiscardLast,

    // ---- Armada expansion ----
    /// Naval strength for Naval Conflicts (Coastal Defenses, islands).
    NavalShields(i8),

    /// Advance the fleet of this colour one space for free (Topaz islands).
    AdvanceFleet(crate::types::FleetColor),

    /// Advance `n` different fleets of the player's choice one space each
    /// for free (Blue Armada cards, Siracusa, Stormy and Torrential islands).
    AdvanceFleets(u8),

    /// Give a Boarding token to the player two seats away: one extra
    /// military conflict with them at the end of the Age (Pontoon,
    /// Ballista, Pier).
    Boarding {
        direction: crate::types::ExtendedDirection,
    },

    /// Draw the top Island card of `level` and keep it (Green Armada cards).
    DrawIsland { level: crate::types::IslandLevel },

    /// At game end, one more copy of the science symbol the player has most
    /// of (Green Armada cards, Emerald Archipelago).
    ScienceMostOwned,

    /// Every other player loses coins equal to their own commercial level
    /// (Pirate cards, Siracusa Night, Pirate Oasis).
    Pirate,

    /// Buy up to `purchases` resources per turn from the player two seats
    /// away in `direction`, for 1 coin each (Eastern and Western Emporium).
    FarTrade {
        direction: crate::types::ExtendedDirection,
        purchases: u8,
    },

    /// `multiplier` VP per own commercial level at game end (Port Customs,
    /// Lush Archipelago).
    PointsPerCommercialLevel { multiplier: i8 },

    /// `n` VP per Island card owned, this one included (Sheltered
    /// Archipelago).
    PointsPerIsland(i8),

    /// 1 VP per Age card of the colour the player names at game end
    /// (Rainbow Archipelago).
    PointsPerChosenColor,

    /// Coins lost to other players' Taxes and Pirates are not lost (Foggy
    /// Island).
    PirateImmunity,

    /// The player may sit out Naval Conflicts (Forgotten Oasis).
    NavalOptOut,

    /// Each Naval Construction costs 1 resource of choice less (Ancient
    /// Oasis).
    NavalConstructionDiscount,

    /// 1 coin after each fleet advance (Wonderous Oasis).
    CoinPerFleetAdvance,

    /// No fleet is tied to the Wonder anymore; each Wonder stage advances a
    /// fleet of choice for free instead (Lost Island).
    WonderAdvancesAnyFleet,

    // ---- Edifice expansion ----
    /// One of these effect lists, chosen when the stage is built (Carthage).
    OneOf(&'static [&'static [Effect]]),

    /// Take a Military Victory token of `age` from the reserve (Outpost,
    /// Staging Camp). Nero pays for it like for one won in a conflict, as on
    /// BGA.
    VictoryToken(crate::types::Age),

    /// Discard every Military Defeat token (Military School).
    DiscardDefeatTokens,

    /// `n` VP per complete set of one Brown and one Grey card (Artisan
    /// District).
    PointsPerBrownGreySet(i8),

    /// `n` VP per distinct colour of Age cards built (Archives).
    PointsPerDistinctColor(i8),

    /// At game end, apply one own Purple card's effect a second time
    /// (Agora).
    CopyGuild,

    /// Take a Participation pawn of `age` from the box, or of any Age chosen
    /// when the stage is built when `None` (Ur).
    EdificePawn(Option<crate::types::Age>),

    // ---- Leaders expansion: Roma and Abu Simbel ----
    /// Board power: recruit all leaders for free (Roma Day).
    FreeLeaders,

    /// Board power: own leaders cost `own` fewer coins, the neighbours'
    /// leaders `neighbours` fewer (Roma Night).
    LeaderDiscount { own: u8, neighbours: u8 },

    /// Draw `n` random leaders from the box into the leader hand (Roma Night).
    DrawLeaders(u8),

    /// Immediately recruit one extra leader from the hand, paying its cost
    /// (Roma Night). Resolved as a player decision.
    RecruitLeader,

    /// Entomb a recruited leader: its effect ends and it scores double its
    /// cost (Abu Simbel). Resolved as a player decision.
    EntombLeader,
}

impl Effect {
    /// Whether this effect contributes a permanent production capability
    /// rather than an immediate/scoring effect.
    pub fn is_production(&self) -> bool {
        matches!(
            self,
            Effect::Produce(_)
                | Effect::ProduceChoice(_)
                | Effect::ProduceExtraOwned
                | Effect::ProduceMissing
        )
    }

    /// Whether this deferred effect takes coins from other players. Losses
    /// resolve after every gain of the turn.
    pub fn is_coin_loss(&self) -> bool {
        matches!(
            self,
            Effect::MonetaryLoss(_)
                | Effect::MonetaryLossPerVictoryToken(_)
                | Effect::MonetaryLossPerWonderStage(_)
                | Effect::Pirate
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
