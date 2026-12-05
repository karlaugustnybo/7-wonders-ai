//! Game configuration, phase, player state, and game state.
//!
//! Design notes (spec sections 9, 12, 13):
//! - The complete `GameState` is fully public to the engine; the
//!   player-visible [`crate::observation::Observation`] is a separate,
//!   information-hiding projection (spec section 20).
//! - Expansion-specific data is intentionally absent for the v0.1 base
//!   simulator; a dedicated `ExpansionState` will be added per expansion.
//! - The card/wonder registries are shared immutably across all games in a
//!   batch via [`std::sync::Arc`] so cloning a state is cheap.

use std::sync::Arc;

use crate::cards::{CardRegistry, CardSet};
use crate::effects::Effect;
use crate::resources::{Discount, Production};
use crate::rng::RngState;
use crate::types::{Age, CardId, Direction, Edition, ExpansionSet, PlayerId, Seed, Turn, WonderId};
use crate::wonders::{StageState, WonderRegistry};

/// Static game configuration (spec section 9).
///
/// Two games with the same `GameConfig`, `Seed`, and player policies must
/// produce identical state sequences.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GameConfig {
    pub edition: Edition,
    pub expansions: ExpansionSet,

    /// Number of players, in `3..=7`.
    pub players: u8,

    /// Starting coin grant per player (base game: 3).
    pub starting_coins: u16,

    /// If set, forces the wonder assigned to each seat (length == `players`).
    /// If `None`, wonders are drawn at random during setup.
    pub forced_wonders: Option<Vec<WonderId>>,

    /// Which side of each randomly dealt Wonder board is played. Ignored
    /// when `forced_wonders` is set, since a `WonderId` names one side.
    pub wonder_sides: WonderSidePolicy,

    /// If set, force the seed rather than taking it from `Game::new`.
    pub seed: Option<Seed>,
}

impl Default for GameConfig {
    fn default() -> GameConfig {
        GameConfig::standard(3)
    }
}

impl GameConfig {
    /// Standard second-edition base configuration for `players` players.
    pub fn standard(players: u8) -> GameConfig {
        assert!((3..=7).contains(&players), "player count must be 3..=7");
        GameConfig {
            edition: Edition::Second,
            expansions: ExpansionSet::BASE,
            players,
            starting_coins: 3,
            forced_wonders: None,
            wonder_sides: WonderSidePolicy::Day,
            seed: None,
        }
    }

    pub fn base_only(players: u8) -> GameConfig {
        GameConfig::standard(players)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(3..=7).contains(&self.players) {
            return Err(format!("players must be 3..=7, got {}", self.players));
        }
        if let Some(w) = &self.forced_wonders
            && w.len() != self.players as usize
        {
            return Err("forced_wonders length must equal players".into());
        }
        Ok(())
    }
}

/// How setup chooses the side of each dealt Wonder board. The rulebook lets
/// the players choose, recommending Day for first games.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WonderSidePolicy {
    Day,
    /// Night where the board has a Night side, Day otherwise.
    Night,
    /// Each seat flips a coin; boards without a Night side play Day.
    Random,
}

/// What the engine is currently doing.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GamePhase {
    /// Not yet started; setup is being performed.
    Setup,
    /// Leaders expansion: drafting leader cards.
    LeaderDraft,
    /// Leaders expansion: recruiting a leader before an Age.
    LeaderRecruitment { age: Age },
    /// Players are drafting and choosing actions within `age`/`turn`. Turn
    /// `turns_for_age + 1` is Babylon (Night)'s extra turn: only players
    /// still holding a card act.
    Drafting { age: Age, turn: Turn },
    /// End of `turn`: players with a pending Halikarnassos power each build
    /// one card from the discard pile for free.
    DiscardBuild { age: Age, turn: Turn },
    /// Military conflict is being resolved at the end of `age`.
    MilitaryResolution { age: Age },
    /// Armada: naval conflict resolution after military, at end of age.
    NavalResolution { age: Age },
    /// Age transition / setup between ages.
    AgeSetup,
    /// Game over; final scores are available via [`crate::rules::final_rewards`].
    GameOver,
}

/// Per-player science state: count of each symbol plus wildcards (Babylon,
/// Scientists Guild). Wildcards are resolved at scoring time to maximise the
/// player's science score.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct ScienceState {
    pub counts: [u8; 3],
    pub wildcards: u8,
}

impl ScienceState {
    pub fn add_symbol(&mut self, sym: crate::types::ScienceSymbol) {
        self.counts[sym.index()] += 1;
    }
    pub fn add_wildcard(&mut self) {
        self.wildcards += 1;
    }
    pub fn count(&self, sym: crate::types::ScienceSymbol) -> u8 {
        self.counts[sym.index()]
    }
}

/// A player's full state.
#[derive(Clone, Debug)]
pub struct PlayerState {
    pub wonder: WonderId,
    pub wonder_stages: StageState,

    pub built_cards: CardSet,
    /// Names of built cards, for free-build chain lookups.
    pub built_names: Vec<&'static str>,

    pub coins: u16,

    /// Sum of red/wonder military shields.
    pub military_strength: i16,
    /// Accumulated conflict tokens (wins minus losses).
    pub military_tokens: i16,
    /// Number of military victories (for leader VP-bonus-per-victory-token).
    pub victory_token_count: u8,

    pub science: ScienceState,

    /// Aggregate production from built cards and wonder stages.
    pub production: Production,

    /// Active per-direction/per-category purchase discounts.
    pub discounts: Vec<Discount>,

    /// Flat victory points from blue cards and flat wonder-stage VPs.
    pub flat_vp: i16,

    /// Conditional `PointsPer` / wildcard effects active for this player,
    /// evaluated at game end against the final table state.
    pub pending_vp_effects: Vec<Effect>,

    /// Babylon (Night): plays the last card of each Age instead of
    /// discarding it.
    pub can_play_last_card: bool,

    /// Olympia (Day): the first card of each colour is free.
    pub free_first_of_color: bool,
    /// Olympia (Night): the first card built each Age is free.
    pub free_first_of_age: bool,
    /// Olympia (Night): the card played on the last turn of each Age is free.
    pub free_last_of_age: bool,
    /// Whether the player has built a card this Age (for `free_first_of_age`).
    pub built_card_this_age: bool,

    /// Halikarnassos: a free build from the discard pile is owed at the end
    /// of this turn.
    pub discard_build_pending: bool,

    // ---- Leaders expansion state ----
    /// Leaders in hand (not yet recruited). Drafted at game start.
    pub leader_hand: Vec<crate::types::LeaderId>,

    /// Leaders that have been recruited (played to the table).
    pub recruited_leaders: Vec<crate::types::LeaderId>,

    /// Whether all future leader recruitment is free (Maecenas effect).
    pub free_leader_recruitment: bool,

    /// Whether guilds can be built for free (Ramses effect).
    pub free_guilds: bool,

    /// Whether the player can build from discard for free (Solomon effect).
    pub free_build_from_discard: bool,

    /// Once per turn cheap purchase available (Bilkis effect).
    pub cheap_purchase_used: bool,

    /// Defeat tokens go to neighbor (Tomyris effect).
    pub defeat_tokens_to_neighbor: bool,

    /// Coins per purchase from neighbor (Hatshepsut: 1 coin, once per neighbor per turn).
    pub coin_per_purchase: bool,

    /// Coins per yellow card built (Xenophon: 2 coins).
    pub coins_per_yellow: i16,

    /// Coins per victory token earned (Nero: 2 coins).
    pub coins_per_victory_token: i16,

    /// Coins per chain build (Vitruvius: 2 coins).
    pub coins_per_chain_build: i16,

    /// Resource discount for building structures of specific colour (Archimedes etc.).
    pub resource_discount_category: Option<crate::types::CardCategory>,

    /// Resource discount for wonder stages (Imhotep).
    pub wonder_resource_discount: bool,

    // ---- Cities expansion state ----
    /// Debt tokens accumulated (-1 VP each).
    pub debt_tokens_1: u8,
    /// Debt tokens accumulated (-5 VP each).
    pub debt_tokens_5: u8,

    /// Diplomacy tokens available (must use one at next conflict).
    pub diplomacy_tokens: u8,

    /// Mask symbols: copy a science symbol from a neighbor's green card at game end.
    pub mask_symbols: u8,

    /// Commercial rebate: first resource from left costs 1 less (Clandestine Dock West).
    pub rebate_left: bool,
    /// Commercial rebate: first resource from right costs 1 less (Clandestine Dock East).
    pub rebate_right: bool,

    /// Wonder stages cost no resources (Architect Cabinet).
    pub free_wonder_stages: bool,

    /// Coins per black card built (Diocletian: 2 coins).
    pub coins_per_black: i16,

    // ---- Armada expansion state ----
    /// Fleet positions: [red, yellow, blue, green], 0=start, 1..=6=upgrade spaces.
    pub fleet_positions: [u8; 4],

    /// Which fleet is linked to the wonder (advances on wonder stage build).
    pub wonder_fleet: Option<crate::types::FleetColor>,

    /// Naval conflict tokens accumulated (wins minus losses).
    pub naval_tokens: i16,

    /// Island cards owned by the player (indices into a shared island deck).
    pub islands: Vec<u8>,

    /// Boarding targets for this age (players 2 seats away to fight at age end).
    pub boarding_targets: Vec<crate::types::PlayerId>,

    /// Bonus naval shields from Coastal Defenses / islands (Armada).
    pub naval_shields_bonus: i16,

    // ---- Edifice expansion state ----
    /// Whether the player has participated in the current age's edifice.
    pub edifice_participated: bool,

    /// Edifice participation pawns owned by the player (one per age participated).
    pub edifice_pawns: u8,

    // ---- Babel expansion state ----
    /// Babel tiles in hand (not yet built).
    pub babel_tiles: Vec<u8>,
    /// Babel tiles built by the player (for end-game scoring).
    pub babel_tiles_built: u8,
    /// Great Project participation tokens for current age.
    pub great_project_participated: bool,
    /// Great Project participation tokens owned.
    pub great_project_tokens: u8,
}

impl PlayerState {
    pub fn new(wonder: WonderId, num_stages: u8, coins: u16) -> PlayerState {
        PlayerState {
            wonder,
            wonder_stages: StageState::new(num_stages),
            built_cards: CardSet::new(),
            // Room for a full game's builds, so building does not reallocate.
            built_names: Vec::with_capacity(24),
            coins,
            military_strength: 0,
            military_tokens: 0,
            victory_token_count: 0,
            science: ScienceState::default(),
            production: Production::empty(),
            discounts: Vec::new(),
            flat_vp: 0,
            pending_vp_effects: Vec::new(),
            can_play_last_card: false,
            free_first_of_color: false,
            free_first_of_age: false,
            free_last_of_age: false,
            built_card_this_age: false,
            discard_build_pending: false,
            leader_hand: Vec::new(),
            recruited_leaders: Vec::new(),
            free_leader_recruitment: false,
            free_guilds: false,
            free_build_from_discard: false,
            cheap_purchase_used: false,
            defeat_tokens_to_neighbor: false,
            coin_per_purchase: false,
            coins_per_yellow: 0,
            coins_per_victory_token: 0,
            coins_per_chain_build: 0,
            resource_discount_category: None,
            wonder_resource_discount: false,
            debt_tokens_1: 0,
            debt_tokens_5: 0,
            diplomacy_tokens: 0,
            mask_symbols: 0,
            rebate_left: false,
            rebate_right: false,
            free_wonder_stages: false,
            coins_per_black: 0,
            fleet_positions: [0; 4],
            wonder_fleet: None,
            naval_tokens: 0,
            islands: Vec::new(),
            boarding_targets: Vec::new(),
            naval_shields_bonus: 0,
            edifice_participated: false,
            edifice_pawns: 0,
            babel_tiles: Vec::new(),
            babel_tiles_built: 0,
            great_project_participated: false,
            great_project_tokens: 0,
        }
    }

    /// Has the player already built a card with this name?
    pub fn has_built_name(&self, name: &str) -> bool {
        self.built_names.contains(&name)
    }

    /// Total military strength (shields).
    pub fn shields(&self) -> i16 {
        self.military_strength
    }

    /// Coins available to spend.
    pub fn coin_balance(&self) -> u16 {
        self.coins
    }
}

/// The complete, mutable game state.
#[derive(Clone, Debug)]
pub struct GameState {
    pub config: GameConfig,

    pub age: Age,
    pub turn: Turn,
    pub phase: GamePhase,

    pub players: Vec<PlayerState>,

    /// Current hand per player. Hands rotate after each drafting turn.
    pub hands: Vec<Vec<CardId>>,

    /// Cards discarded (unbuilt) over the whole game, including the final
    /// unplayed card of each age.
    pub discarded: Vec<CardId>,

    /// The leftover card of each age's draft that was discarded at Age end
    /// (kept for replay; the cards are also in `discarded`).
    pub last_age_unclaimed: Vec<CardId>,

    /// Reproducible RNG state.
    pub rng: RngState,

    /// Shared, immutable card definitions.
    pub cards: Arc<CardRegistry>,
    /// Shared, immutable wonder definitions.
    pub wonders: Arc<WonderRegistry>,
    /// Shared, immutable leader definitions (Leaders expansion; empty if not used).
    pub leaders: Arc<crate::leaders::LeaderRegistry>,
    /// Shared, immutable edifice card definitions (Edifice expansion; empty if not used).
    pub edifice: Arc<crate::edifice::EdificeRegistry>,
    /// Edifice expansion: active edifice card per age (index into edifice deck, or None).
    pub edifice_cards: [Option<u8>; 3],
    /// Edifice expansion: remaining participation pawns per age.
    pub edifice_pawns_remaining: [u8; 3],

    /// Shared, immutable Babel tile definitions (Babel expansion; empty if not used).
    pub babel: Arc<crate::babel::BabelTileRegistry>,
    /// Shared, immutable Great Project card definitions (Babel expansion; empty if not used).
    pub great_projects: Arc<crate::babel::GreatProjectRegistry>,
    /// Babel expansion: active Great Project card per age (index, or None).
    pub great_project_cards: [Option<u8>; 3],
    /// Babel expansion: remaining participation tokens per age.
    pub great_project_tokens_remaining: [u8; 3],
    /// Babel expansion: tiles currently on the Babel board (active tiles).
    pub active_babel_tiles: Vec<u8>,
}

impl GameState {
    pub fn num_players(&self) -> usize {
        self.players.len()
    }

    pub fn player(&self, p: PlayerId) -> &PlayerState {
        &self.players[p as usize]
    }

    pub fn player_mut(&mut self, p: PlayerId) -> &mut PlayerState {
        &mut self.players[p as usize]
    }

    /// Index of the neighbour in `direction` from seat `p`.
    pub fn neighbor(&self, p: PlayerId, direction: Direction) -> PlayerId {
        let n = self.num_players() as i32;
        let i = p as i32;
        let d = match direction {
            Direction::Left => 1,
            Direction::Right => -1,
        };
        ((i + d).rem_euclid(n)) as PlayerId
    }

    pub fn left(&self, p: PlayerId) -> PlayerId {
        self.neighbor(p, Direction::Left)
    }
    pub fn right(&self, p: PlayerId) -> PlayerId {
        self.neighbor(p, Direction::Right)
    }

    pub fn age(&self) -> Age {
        self.age
    }
    pub fn turn(&self) -> Turn {
        self.turn
    }
    pub fn phase(&self) -> &GamePhase {
        &self.phase
    }

    pub fn card_def(&self, id: CardId) -> &crate::cards::CardDefinition {
        self.cards.get(id)
    }

    pub fn wonder_def(&self, id: WonderId) -> &crate::wonders::WonderDefinition {
        self.wonders.get(id)
    }

    pub fn leader_def(&self, id: crate::types::LeaderId) -> &crate::leaders::LeaderDefinition {
        self.leaders.get(id)
    }

    pub fn cards_in_hand(&self, p: PlayerId) -> &[CardId] {
        &self.hands[p as usize]
    }
}
