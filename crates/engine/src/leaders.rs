//! Leader card definitions (Leaders expansion, Second Edition).
//!
//! Leaders are white cards. They are:
//! 1. Drafted at game start: 4 dealt per player, keep 1 and pass right,
//!    until each player holds 4 (`GamePhase::LeaderDraft`).
//! 2. Recruited, used for a Wonder stage, or sold for 3 coins before each
//!    Age (`GamePhase::LeaderRecruitment`).
//! 3. Their effects apply from the moment they enter play.
//!
//! Leader effects reuse the existing `Effect` system where possible. A few
//! leader-specific effects are modelled with dedicated `LeaderEffect` variants.

use crate::effects::Effect;
use crate::types::{Age, CardCategory, LeaderId, ScienceSymbol};

/// The effect of a leader card. Most leaders use the same `Effect` enum as
/// regular cards. Some leaders have effects that don't map cleanly to `Effect`
/// and use `LeaderEffect` instead.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum LeaderEffect {
    /// Standard effects (most leaders use these).
    Standard(Vec<Effect>),

    /// End-game: `multiplier` VP per wonder stage built by the player.
    VpPerWonderStage(i16),

    /// End-game: +1 VP per military victory token (modifies token values).
    VpBonusPerVictoryToken(i16),

    /// End-game: +`bonus` VP per complete set of 3 different science symbols.
    VpBonusPerScienceSet(i16),

    /// End-game: `multiplier` VP per set of 3 cards with colours in `categories`.
    VpPerCardSet {
        categories: Vec<CardCategory>,
        multiplier: i16,
    },

    /// End-game: `multiplier` VP per card of `category` in the player's city.
    VpPerCard {
        category: CardCategory,
        multiplier: i16,
    },

    /// End-game: `multiplier` VP per 3 coins in treasury (in addition to normal 1VP/3 coins).
    VpPerThreeCoins(i16),

    /// Flat VP at game end.
    FlatVp(i16),

    /// Once per turn, buy any one resource from the bank for 1 coin (Bilkis).
    BankPurchase,

    /// All future leader recruitment is free (Maecenas).
    FreeLeaderRecruitment,

    /// Build Purple cards for free (Ramses).
    FreePurpleCards,

    /// Pick a card from the discard pile and build it for free (Solomon).
    FreeBuildFromDiscard,

    /// `n` coins per Yellow card built from now on (Xenophon).
    CoinsPerYellowBuilt(u16),

    /// `n` coins per Military Victory token gained from now on (Nero).
    CoinsPerVictoryToken(u16),

    /// `n` coins per card built for free through a chain from now on (Vitruvius).
    CoinsPerChainBuild(u16),

    /// Pay 1 fewer resource, of the player's choice, for cards of `category`
    /// (Archimedes, Leonidas, Hammurabi) or, with `CardCategory::Wonder`,
    /// for Wonder stages (Imhotep).
    FewerResources(CardCategory),

    /// Science symbol (Euclid/Ptolemy/Pythagoras).
    Science(ScienceSymbol),

    // ---- Expert leaders ----
    /// Take a Military Victory token of the current Age (Nitocris).
    VictoryTokenNow,

    /// Discard all your Military Defeat tokens; every other player discards
    /// a Military Victory token, the least valuable they hold (Telesilla).
    ClearDefeats,

    /// The first coins taken from the bank each turn bring `n` more
    /// (Berenice).
    BankBonus(u16),

    /// Once per turn and neighbour, 1 coin from the bank after buying from
    /// them (Hatshepsut).
    TradeRefund,

    /// Military Defeat tokens go to the neighbour who won instead (Tomyris).
    DeflectDefeats,

    /// End-game: replace one of your science symbols with another (Aganice).
    ScienceSwap,

    /// End-game: one more of the science symbol you have the most of
    /// (Enheduanna).
    ScienceMostOwned,

    /// End-game: `n` VP without Military Defeat tokens (Cynisca).
    VpWithoutDefeats(i16),

    /// End-game: `n` VP if this is your only face-up leader (Agrippina).
    VpIfOnlyLeader(i16),

    /// End-game: per pair of identical Military Victory tokens, the value of
    /// one of them (Gorgo).
    VpPerTokenPair,

    /// End-game: `n` VP with more coins than each neighbour (Makeda).
    VpIfRichest(i16),

    /// End-game: `points` VP with more `category` cards than each neighbour
    /// (Cornelia, Theano, Phryne, Eurypyle).
    VpIfMostCards { category: CardCategory, points: i16 },

    // ---- Cities bonus leaders ----
    /// Take `coins`; every other player loses as many coins as the current
    /// Age, taking debt for what they cannot pay (Arsinoe).
    CoinsAndLossPerAge(u16),

    /// `n` coins per Black card built from now on (Diocletian).
    CoinsPerBlackBuilt(u16),

    /// Once per Age, build a Black card for free (Caligula).
    FreeBlackCardPerAge,

    /// Each Wonder stage built from now on: take 2 coins and every other
    /// player loses 1 (Octavia).
    WonderStageCoins,
}

/// What recruiting a leader costs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LeaderCost {
    Coins(u16),
    /// As many coins as the current Age: 1, 2 or 3 (Arsinoe and most Expert
    /// leaders).
    Age,
}

impl LeaderCost {
    /// Printed cost in coins during `age`.
    pub fn coins(self, age: Age) -> u16 {
        match self {
            LeaderCost::Coins(n) => n,
            LeaderCost::Age => age.index() as u16 + 1,
        }
    }

    /// Points an entombed leader scores at Abu Simbel: double its cost, or
    /// 6 when the cost depends on the Age.
    pub fn entomb_points(self) -> i16 {
        match self {
            LeaderCost::Coins(n) => 2 * n as i16,
            LeaderCost::Age => 6,
        }
    }
}

/// A leader card definition.
#[derive(Clone, Debug)]
pub struct LeaderDefinition {
    pub id: LeaderId,
    pub name: &'static str,
    /// Coin cost to recruit (paid to the bank).
    pub cost: LeaderCost,
    pub effect: LeaderEffect,
    /// `""` for the Standard deck, `"leaders-expert"` for the Expert deck,
    /// `"cities"` for the Cities bonus leaders, which are dealt only when
    /// Cities is also in play.
    pub expansion: &'static str,
}

/// Registry mapping leader IDs to definitions.
#[derive(Clone, Debug, Default)]
pub struct LeaderRegistry {
    defs: Vec<LeaderDefinition>,
}

impl LeaderRegistry {
    pub fn new() -> LeaderRegistry {
        LeaderRegistry::default()
    }

    pub fn register(&mut self, def: LeaderDefinition) {
        let id = def.id.0 as usize;
        if id >= self.defs.len() {
            self.defs.resize(
                id + 1,
                LeaderDefinition {
                    id: LeaderId(0),
                    name: "",
                    cost: LeaderCost::Coins(0),
                    effect: LeaderEffect::FlatVp(0),
                    expansion: "",
                },
            );
        }
        self.defs[id] = def;
    }

    pub fn get(&self, id: LeaderId) -> &LeaderDefinition {
        &self.defs[id.0 as usize]
    }

    pub fn all(&self) -> &[LeaderDefinition] {
        &self.defs
    }

    pub fn count(&self) -> usize {
        self.defs.len()
    }
}
