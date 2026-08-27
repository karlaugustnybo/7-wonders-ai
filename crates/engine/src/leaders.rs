//! Leader card definitions (Leaders expansion, Phase 17).
//!
//! Leaders are a new card type (white) introduced by the Leaders expansion.
//! They are:
//! 1. Drafted at game start (4 per player, like card drafting).
//! 2. Recruited before each Age (1 per Age, pay coin cost).
//! 3. Their effects apply from the moment they enter play.
//!
//! Leader effects reuse the existing `Effect` system where possible. A few
//! leader-specific effects are modelled with dedicated `LeaderEffect` variants.

use crate::effects::Effect;
use crate::types::{CardCategory, LeaderId, ScienceSymbol};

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

    /// Once per turn: buy any resource from a neighbor for 1 coin (Bilkis).
    CheapPurchaseOncePerTurn,

    /// All future leader recruitment is free (Maecenas).
    FreeLeaderRecruitment,

    /// Build all guilds for free (Ramses).
    FreeGuilds,

    /// Pick a card from the discard pile and build it for free (Solomon).
    FreeBuildFromDiscard,

    /// Defeat tokens go to the victorious neighbor instead of the player (Tomyris).
    DefeatTokensToNeighbor,

    /// Each resource purchase from a neighbor grants 1 coin from the bank, once per neighbor per turn (Hatshepsut).
    CoinPerPurchase,

    /// `multiplier` coins per yellow card built from now on (Xenophon).
    CoinsPerYellowBuilt(i16),

    /// `multiplier` coins per victory token earned from now on (Nero).
    CoinsPerVictoryToken(i16),

    /// `multiplier` coins per free-build (chain) from now on (Vitruvius).
    CoinsPerChainBuild(i16),

    /// Build structures of `category` for 1 fewer resource (Archimedes/Leonidas/Hammurabi).
    /// The player chooses which resource to remove from the cost.
    DiscountResource { category: CardCategory },

    /// Build wonder stages for 1 fewer resource (Imhotep).
    DiscountWonderResource,

    /// Science symbol (Euclid/Ptolemy/Pythagoras).
    Science(ScienceSymbol),
}

/// A leader card definition.
#[derive(Clone, Debug)]
pub struct LeaderDefinition {
    pub id: LeaderId,
    pub name: &'static str,
    /// Coin cost to recruit (paid to the bank).
    pub cost: u16,
    pub effect: LeaderEffect,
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
                    cost: 0,
                    effect: LeaderEffect::FlatVp(0),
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
