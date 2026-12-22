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
    /// Leaders expansion: draft round `round` (0..4). Each player keeps one
    /// leader from `leader_draft`; the rest pass right.
    LeaderDraft { round: u8 },
    /// Leaders expansion: recruiting a leader before an Age.
    LeaderRecruitment { age: Age },
    /// Leaders expansion, after `turn` (0: after recruitment): players owed
    /// a Wonder leader power recruit an extra leader (Roma) or entomb one
    /// (Abu Simbel).
    LeaderPower { age: Age, turn: Turn },
    /// Players are drafting and choosing actions within `age`/`turn`. Turn
    /// `turns_for_age + 1` is Babylon (Night)'s extra turn: only players
    /// still holding a card act.
    Drafting { age: Age, turn: Turn },
    /// End of `turn`: players with a pending Halikarnassos power each build
    /// one card from the discard pile for free. `turn` is 0 when Solomon was
    /// just recruited, before the first drafting turn of the Age.
    DiscardBuild { age: Age, turn: Turn },
    /// After `turn` (0: after recruitment): players owing a decision
    /// ([`PlayerState::decisions`]) make it with [`crate::actions::Action::Choose`].
    Choice { age: Age, turn: Turn },
    /// End of `age`: players punished by an unfinished Edifice choose the
    /// card or tokens they return.
    EdificePenalty { age: Age },
    /// Age transition / setup between ages.
    AgeSetup,
    /// Game over; final scores are available via [`crate::rules::final_rewards`].
    GameOver,
}

impl GamePhase {
    /// Whether players act with leader actions
    /// ([`crate::actions::leader_legal_actions`],
    /// [`crate::rules::advance_leader_recruitment`]) rather than card actions.
    pub fn is_leader_phase(&self) -> bool {
        matches!(
            self,
            GamePhase::LeaderDraft { .. }
                | GamePhase::LeaderRecruitment { .. }
                | GamePhase::LeaderPower { .. }
        )
    }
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

/// A power that builds a card from the discard pile for free. When several
/// are owed at once they resolve one at a time in this order (official FAQ),
/// each seeing the pile the previous one left.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DiscardBuild {
    Solomon,
    Halikarnassos,
    Carthage,
    ForgingAgency,
}

impl PlayerState {
    /// Take `coins` from the bank. Coins paid by other players do not come
    /// this way: only the bank's trigger Berenice.
    pub fn gain_from_bank(&mut self, coins: u16) {
        if coins == 0 {
            return;
        }
        self.coins = self.coins.saturating_add(coins);
        if self.bank_bonus > 0 && !self.bank_bonus_used {
            self.bank_bonus_used = true;
            self.coins = self.coins.saturating_add(self.bank_bonus);
        }
    }

    /// Owe a free build from the discard pile at the end of this step.
    pub fn owe_discard_build(&mut self, power: DiscardBuild) {
        self.discard_builds_owed |= 1 << power as u8;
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
    /// Military victory tokens held, by the Age they were won in (worth 1,
    /// 3 and 5). Kept per Age because cards score and take them by Age.
    pub victory_tokens: [u8; 3],
    /// Military defeat tokens held (worth -1 each).
    pub defeat_tokens: u8,

    pub science: ScienceState,

    /// Aggregate production from built cards and wonder stages.
    pub production: Production,
    /// The part of `production` neighbours may buy: the starting resource
    /// and Brown and Grey cards. Yellow cards and Wonder stages are excluded.
    pub trade_production: Production,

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

    /// Free builds from the discard pile owed at the end of this step, one
    /// bit per [`DiscardBuild`] power.
    pub discard_builds_owed: u8,

    // ---- Leaders expansion state ----
    /// Leaders in hand (not yet recruited). Drafted at game start.
    pub leader_hand: Vec<crate::types::LeaderId>,

    /// During the leader draft: the hand being picked from, passed right
    /// each round.
    pub leader_draft: Vec<crate::types::LeaderId>,

    /// One bit per leader id that was ever in this player's hand or draft
    /// hand: the ones they know are in play, for imagining what others hold.
    pub leaders_seen: u64,

    /// Coins off every leader this player recruits (Roma Night: 2 for its
    /// owner, 1 for each neighbour).
    pub leader_discount: u16,

    /// Extra recruitments owed by Roma Night stages.
    pub leader_recruits_pending: u8,

    /// Entombments owed by Abu Simbel stages.
    pub entombs_pending: u8,

    /// Leaders entombed at Abu Simbel: no effect, double cost in points.
    pub entombed_leaders: Vec<crate::types::LeaderId>,

    /// Leaders that have been recruited (played to the table).
    pub recruited_leaders: Vec<crate::types::LeaderId>,

    /// Whether all future leader recruitment is free (Maecenas effect).
    pub free_leader_recruitment: bool,

    /// Whether Purple cards are built for free (Ramses).
    pub free_purple_cards: bool,

    /// Whether the player may buy one resource per turn from the bank for
    /// 1 coin (Bilkis).
    pub bank_purchase: bool,

    /// Coins per Yellow card built (Xenophon: 2 coins).
    pub coins_per_yellow: u16,

    /// Coins per victory token earned (Nero: 2 coins).
    pub coins_per_victory_token: u16,

    /// Coins per chain build (Vitruvius: 2 coins).
    pub coins_per_chain_build: u16,

    /// Extra coins with the first ones taken from the bank each turn
    /// (Berenice), and whether they were taken this turn.
    pub bank_bonus: u16,
    pub bank_bonus_used: bool,

    /// Whether buying from a neighbour brings back 1 coin per neighbour and
    /// turn (Hatshepsut).
    pub trade_refund: bool,

    /// Whether defeat tokens go to the neighbour who won (Tomyris).
    pub deflects_defeats: bool,

    /// Categories the player builds for 1 fewer resource (Archimedes,
    /// Leonidas, Hammurabi; `CardCategory::Wonder` for Imhotep). Empty
    /// outside Leaders games, so pricing checks stay cheap.
    pub fewer_resources: Vec<crate::types::CardCategory>,

    // ---- Cities expansion state ----
    /// Debt tokens accumulated (-1 VP each).
    pub debt_tokens_1: u8,
    /// Debt tokens accumulated (-5 VP each).
    pub debt_tokens_5: u8,

    /// Diplomacy tokens available (must use one at next conflict).
    pub diplomacy_tokens: u8,

    /// Mask symbols: copy a science symbol from a neighbor's green card at game end.
    pub mask_symbols: u8,

    /// Purchases from the left cost 1 coin less per turn (West Clandestine
    /// Wharf).
    pub rebate_left: bool,
    /// Purchases from the right cost 1 coin less per turn (East Clandestine
    /// Wharf).
    pub rebate_right: bool,
    /// Each neighbour's starting resource costs 1 coin less (Smuggler's
    /// Cache).
    pub starting_resource_rebate: bool,
    /// One extra resource the player already produces (Secret Warehouse).
    pub produce_extra_owned: bool,
    /// One resource the player does not produce (Black Market).
    pub produce_missing: bool,

    /// Wonder stages cost no resources (Architect Firm).
    pub free_wonder_stages: bool,

    /// Coins per black card built (Diocletian: 2 coins).
    pub coins_per_black: u16,

    /// Once per Age, build a Black card for free (Caligula).
    pub free_black_per_age: bool,

    /// Whether Caligula's free Black card was used this Age.
    pub free_black_used: bool,

    /// Each Wonder stage gives 2 coins and costs every other player 1
    /// (Octavia).
    pub wonder_stage_coins: bool,

    // ---- Armada and Edifice expansion state ----
    pub armada: crate::armada::ArmadaState,
    pub edifice: crate::edifice::EdificeState,

    /// Choices the player still owes this step, front first (fleets to
    /// advance, an Island to keep, a Carthage option, an Edifice penalty).
    pub decisions: Vec<Decision>,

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
            victory_tokens: [0; 3],
            defeat_tokens: 0,
            science: ScienceState::default(),
            production: Production::empty(),
            trade_production: Production::empty(),
            discounts: Vec::new(),
            flat_vp: 0,
            pending_vp_effects: Vec::new(),
            can_play_last_card: false,
            free_first_of_color: false,
            free_first_of_age: false,
            free_last_of_age: false,
            built_card_this_age: false,
            discard_builds_owed: 0,
            leader_hand: Vec::new(),
            leader_draft: Vec::new(),
            leaders_seen: 0,
            leader_discount: 0,
            leader_recruits_pending: 0,
            entombs_pending: 0,
            entombed_leaders: Vec::new(),
            recruited_leaders: Vec::new(),
            free_leader_recruitment: false,
            free_purple_cards: false,
            bank_purchase: false,
            coins_per_yellow: 0,
            coins_per_victory_token: 0,
            coins_per_chain_build: 0,
            bank_bonus: 0,
            bank_bonus_used: false,
            trade_refund: false,
            deflects_defeats: false,
            fewer_resources: Vec::new(),
            debt_tokens_1: 0,
            debt_tokens_5: 0,
            diplomacy_tokens: 0,
            mask_symbols: 0,
            rebate_left: false,
            rebate_right: false,
            starting_resource_rebate: false,
            produce_extra_owned: false,
            produce_missing: false,
            free_wonder_stages: false,
            coins_per_black: 0,
            free_black_per_age: false,
            free_black_used: false,
            wonder_stage_coins: false,
            armada: crate::armada::ArmadaState::default(),
            edifice: crate::edifice::EdificeState::default(),
            decisions: Vec::new(),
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

    /// Victory points from military tokens: victories minus defeats.
    pub fn military_points(&self) -> i16 {
        let [one, three, five] = self.victory_tokens.map(i16::from);
        one + 3 * three + 5 * five - i16::from(self.defeat_tokens)
    }

    /// Number of military victory tokens held, of any Age.
    pub fn victory_token_count(&self) -> u8 {
        self.victory_tokens.iter().sum()
    }

    /// Coins available to spend.
    pub fn coin_balance(&self) -> u16 {
        self.coins
    }
}

/// A choice a player owes before the game moves on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Decision {
    /// Advance this many different fleets one space each.
    Fleets(u8),
    /// Keep one Island card of this offer.
    Island(Vec<u8>),
    /// Take one of these effect lists (Carthage).
    OneOf(&'static [&'static [Effect]]),
    /// Take a Participation pawn of an Age of choice (Ur).
    PawnAge,
    /// Return a built card of this colour (Edifice penalty).
    RemoveCard(crate::types::CardColor),
    /// Return this many Military Victory tokens (Edifice penalty).
    LoseVictoryTokens(u8),
}

/// The tax raised in a turn (Armada): only the highest counts, and every
/// player who raised it is exempt.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Tax {
    pub amount: u8,
    /// Seats that raised `amount`, as a bit mask.
    pub raisers: u8,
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

    /// Armada: face-down Island decks, per level; the top is the end.
    pub island_decks: [Vec<u8>; 3],
    /// Armada: the highest tax raised this turn, collected at its end.
    pub tax: Tax,
    /// Coin losses waiting for the end of the turn, after every gain
    /// (Cities, Armada): `(owner, effect)`.
    pub pending_losses: Vec<(PlayerId, Effect)>,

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
    /// Leaders expansion: leaders in the box (not dealt, or returned), which
    /// Roma Night draws from.
    pub leader_box: Vec<crate::types::LeaderId>,
}

impl GameState {
    pub fn num_players(&self) -> usize {
        self.players.len()
    }

    /// Hand each seat its draft hand, which it thereby sees.
    pub fn give_leader_drafts(&mut self, drafts: Vec<Vec<crate::types::LeaderId>>) {
        assert_eq!(drafts.len(), self.players.len(), "a draft hand per seat");
        for (player, draft) in self.players.iter_mut().zip(drafts) {
            for leader in &draft {
                player.leaders_seen |= 1 << leader.0;
            }
            player.leader_draft = draft;
        }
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
