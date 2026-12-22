//! A table rebuilt from how it stands, without its history: the cards,
//! stages, coins and tokens in front of every seat, and the viewer's hand.
//!
//! [`crate::tracker`] knows more, as it replays every play, but one play it
//! cannot explain leaves it with nothing. A snapshot takes what lies on the
//! table as it is, even where no game could have dealt it.
//! What nobody can see (the other hands, the discard pile) is drawn at random
//! from the cards of the deck not in sight; hands the viewer saw earlier in
//! the age may be given in part. So are the leaders others hold: how many
//! follows from the recruitments behind them, unless they passed one up.

use std::sync::Arc;

use engine::actions::place_without_cost;
use engine::apply::apply_leader_effect;
use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::CardRegistry;
use engine::edifice::EdificeRegistry;
use engine::effects::Effect;
use engine::leaders::LeaderRegistry;
use engine::rng::RngState;
use engine::rules::{LEADERS_PER_PLAYER, TURNS_PER_AGE, setup_with_leaders};
use engine::state::{DiscardBuild, GameConfig, GamePhase, GameState, PlayerState};
use engine::types::{
    Age, CardColor, CardId, ExpansionSet, LeaderId, PlayerId, Seed, StageIndex, WonderId,
};
use engine::wonders::WonderRegistry;

use crate::tracker::leaders::deck as leader_deck;

/// What lies in front of a seat.
#[derive(Clone, Debug, Default)]
pub struct Seat {
    pub cards: Vec<CardId>,
    pub stages: u8,
    /// The built stages whose second effect was taken (Carthage), one bit
    /// per stage index.
    pub second_effects: u8,
    pub coins: u16,
    /// Military victories won in each age.
    pub victories: [u8; 3],
    pub defeats: u8,
    /// Leaders recruited, and those since entombed at Abu Simbel.
    pub leaders: Vec<LeaderId>,
    pub entombed: Vec<LeaderId>,
}

/// What a table of the Leaders expansion has besides; the draft is over.
#[derive(Clone, Debug)]
pub struct Leaders {
    pub expert: bool,
    /// The viewer's hand.
    pub hand: Vec<LeaderId>,
    /// Leaders the viewer saw pass in the draft: someone was dealt them.
    pub seen: Vec<LeaderId>,
    /// The leader step the viewer is asked for, None on any other step.
    pub step: Option<LeaderStep>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaderStep {
    /// The recruitment before the snapshot's age, whose cards are not dealt.
    Recruitment,
    /// Roma's or Abu Simbel's power, after the snapshot's turn (0: after the
    /// recruitment).
    Power,
}

/// A table as it stands before a play.
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// The boards clockwise; seat `p + 1` sits on `p`'s left.
    pub wonders: Vec<WonderId>,
    pub viewer: PlayerId,
    pub age: Age,
    /// The turn being played, 7 for Babylon (Night)'s extra one, 0 once the
    /// game is over. With `pile` or a leader power, the turn just played.
    pub turn: u8,
    pub seats: Vec<Seat>,
    /// What is known of each hand; the viewer's is whole.
    pub hands: Vec<Vec<CardId>>,
    /// How many cards lie in the discard pile.
    pub discarded: usize,
    /// The whole pile, when the viewer is to build from it.
    pub pile: Option<Vec<CardId>>,
    /// None at a base-game table.
    pub leaders: Option<Leaders>,
    pub seed: u64,
}

impl Snapshot {
    fn leader_step(&self) -> Option<LeaderStep> {
        self.leaders.as_ref().and_then(|leaders| leaders.step)
    }

    fn over(&self) -> bool {
        self.turn == 0 && self.pile.is_none() && self.leader_step().is_none()
    }

    /// Whether the viewer acts between two turns, with no hand to play from.
    fn between_turns(&self) -> bool {
        self.pile.is_some() || self.leader_step() == Some(LeaderStep::Power)
    }
}

/// Rebuild the table; the message says what is missing or out of range.
pub fn rebuild(
    snapshot: &Snapshot,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
) -> Result<GameState, String> {
    let players = snapshot.wonders.len();
    if !(3..=7).contains(&players) {
        return Err(format!("a table seats 3 to 7 players, not {players}"));
    }
    if snapshot.seats.len() != players || snapshot.hands.len() != players {
        return Err("every seat needs its city and hand".into());
    }
    if snapshot.viewer as usize >= players {
        return Err(format!("seat {} is not at the table", snapshot.viewer));
    }
    if snapshot.turn > TURNS_PER_AGE + 1 {
        return Err(format!("an age has no turn {}", snapshot.turn));
    }
    if snapshot.pile.is_some() && snapshot.leader_step().is_some() {
        return Err("the viewer picks from the pile or plays a leader, not both".into());
    }
    let mut config = GameConfig::standard(players as u8);
    if let Some(leaders) = &snapshot.leaders {
        config.expansions = ExpansionSet {
            expert_leaders: leaders.expert,
            ..ExpansionSet::LEADERS
        };
    }
    config.forced_wonders = Some(snapshot.wonders.clone());
    let mut state = setup_with_leaders(
        config,
        cards,
        wonders,
        leaders,
        Arc::new(EdificeRegistry::new()),
        Arc::new(BabelTileRegistry::new()),
        Arc::new(GreatProjectRegistry::new()),
        Seed(snapshot.seed),
    )
    .map_err(|error| error.to_string())?;
    state.age = snapshot.age;
    for (index, seat) in snapshot.seats.iter().enumerate() {
        place_city(&mut state, index as PlayerId, seat)?;
    }
    let owed = power_owed(&state, snapshot.viewer);
    // Once every city stands: some leaders gave or took from other seats.
    for (player, seat) in state.players.iter_mut().zip(&snapshot.seats) {
        settle_city(player, seat);
    }
    state.pending_losses.clear();
    for (seat, city) in snapshot.seats.iter().enumerate() {
        let of_age = |&card: &CardId| state.card_def(card).age == snapshot.age;
        state.players[seat].built_card_this_age = city.cards.iter().any(of_age);
    }
    let mut rng = RngState::from_seed(snapshot.seed);
    deal_unseen(&mut state, snapshot, &mut rng)?;
    set_step(&mut state, snapshot, owed)?;
    if let Some(leaders) = &snapshot.leaders {
        deal_leaders(&mut state, snapshot, leaders, &mut rng)?;
    }
    Ok(state)
}

/// Open the step the viewer is asked for.
fn set_step(
    state: &mut GameState,
    snapshot: &Snapshot,
    owed: Option<Effect>,
) -> Result<(), String> {
    let (age, turn) = (snapshot.age, snapshot.turn);
    state.turn = turn;
    let viewer = state.player_mut(snapshot.viewer);
    state.phase = match snapshot.leader_step() {
        Some(LeaderStep::Recruitment) => {
            // The age before lasts until the new one is dealt.
            state.age = Age::ALL[age.index().saturating_sub(1)];
            GamePhase::LeaderRecruitment { age }
        }
        Some(LeaderStep::Power) => {
            match owed {
                Some(Effect::RecruitLeader) => viewer.leader_recruits_pending = 1,
                Some(Effect::EntombLeader) => viewer.entombs_pending = 1,
                _ => return Err("the viewer's board has no leader power yet".into()),
            }
            GamePhase::LeaderPower { age, turn }
        }
        None if snapshot.over() => GamePhase::GameOver,
        None if snapshot.pile.is_some() => {
            viewer.owe_discard_build(DiscardBuild::Halikarnassos);
            GamePhase::DiscardBuild { age, turn }
        }
        None => GamePhase::Drafting { age, turn },
    };
    Ok(())
}

/// Put a seat's leaders, cards and stages in front of it, with every effect.
fn place_city(state: &mut GameState, seat: PlayerId, city: &Seat) -> Result<(), String> {
    let stages = state.player(seat).wonder_stages.max;
    if city.stages > stages {
        return Err(format!("a board of {stages} stages has {}", city.stages));
    }
    let wonder = state.wonder_def(state.player(seat).wonder);
    let no_choice = (0..8u8).find(|&stage| {
        let offers = stage < city.stages && wonder.stage_options(usize::from(stage)) > 1;
        city.second_effects >> stage & 1 == 1 && !offers
    });
    if let Some(stage) = no_choice {
        return Err(format!("stage {} gave no second effect", stage + 1));
    }
    let registry = Arc::clone(&state.leaders);
    for &leader in &city.leaders {
        apply_leader_effect(state, seat, &registry.get(leader).effect, leader);
        state.player_mut(seat).recruited_leaders.push(leader);
    }
    // Entombed leaders have no effect left.
    state
        .player_mut(seat)
        .entombed_leaders
        .clone_from(&city.entombed);
    place_without_cost(state, seat, &city.cards, city.stages, city.second_effects);
    Ok(())
}

/// The coins, tokens, builds and leaders those effects gave are long settled.
fn settle_city(player: &mut PlayerState, city: &Seat) {
    player.coins = city.coins;
    player.discard_builds_owed = 0;
    player.leader_recruits_pending = 0;
    player.entombs_pending = 0;
    player.victory_tokens = city.victories;
    player.defeat_tokens = city.defeats;
}

/// The leader power the viewer's stages give.
fn power_owed(state: &GameState, viewer: PlayerId) -> Option<Effect> {
    let powers = [Effect::RecruitLeader, Effect::EntombLeader];
    powers
        .into_iter()
        .find(|power| stages_with(state, viewer, |effect| effect == power).any(|built| built))
}

/// For each stage of a board with an effect like this, whether it is built.
fn stages_with(
    state: &GameState,
    seat: PlayerId,
    wanted: impl Fn(&Effect) -> bool,
) -> impl Iterator<Item = bool> {
    let player = state.player(seat);
    let stages = &state.wonder_def(player.wonder).stages;
    stages
        .iter()
        .enumerate()
        .filter(move |(_, stage)| stage.effects.iter().any(&wanted))
        .map(|(index, _)| player.wonder_stages.is_built(index as StageIndex))
}

/// Give the viewer their leaders and the others as many as they should hold,
/// first of those the viewer saw pass; the rest go in the box.
fn deal_leaders(
    state: &mut GameState,
    snapshot: &Snapshot,
    leaders: &Leaders,
    rng: &mut RngState,
) -> Result<(), String> {
    let out: Vec<LeaderId> = snapshot
        .seats
        .iter()
        .flat_map(|seat| seat.leaders.iter().chain(&seat.entombed))
        .chain(&leaders.hand)
        .copied()
        .collect();
    let mut unseen = leader_deck(state);
    unseen.retain(|leader| !out.contains(leader));
    rng.shuffle(&mut unseen);
    // Taken from the back, so those that passed the viewer go out first.
    unseen.sort_by_key(|leader| leaders.seen.contains(leader));
    let recruiting = leaders.step == Some(LeaderStep::Recruitment);
    for seat in 0..state.num_players() as PlayerId {
        let last_recruited = snapshot.age == Age::III && !recruiting;
        let recruits_later = stages_with(state, seat, |effect| *effect == Effect::RecruitLeader)
            .next()
            .is_some();
        let hand = if last_recruited && !recruits_later {
            Vec::new() // the last leader went back to the box
        } else if seat == snapshot.viewer {
            leaders.hand.clone()
        } else {
            let recruited = snapshot.age.index() + usize::from(!recruiting);
            let size = leaders_held(state, seat, recruited);
            unseen.split_off(unseen.len().saturating_sub(size))
        };
        let player = state.player_mut(seat);
        player.leader_draft.clear();
        player.leader_hand = hand;
        player.leaders_seen = 0;
    }
    let viewer = state.player_mut(snapshot.viewer);
    for leader in out.iter().chain(&leaders.seen) {
        viewer.leaders_seen |= 1 << leader.0;
    }
    state.leader_box = unseen;
    Ok(())
}

/// Leaders a seat holds after `recruited` recruitments, had it used every
/// chance: its four, those Roma (Night) drew, less one for each it played.
fn leaders_held(state: &GameState, seat: PlayerId, recruited: usize) -> usize {
    let extra = stages_with(state, seat, |effect| *effect == Effect::RecruitLeader)
        .filter(|&built| built)
        .count();
    let player = state.player(seat);
    let stages = &state.wonder_def(player.wonder).stages;
    let drawn: usize = stages[..usize::from(player.wonder_stages.built())]
        .iter()
        .flat_map(|stage| &stage.effects)
        .map(|effect| match effect {
            Effect::DrawLeaders(count) => usize::from(*count),
            _ => 0,
        })
        .sum();
    (LEADERS_PER_PLAYER + drawn).saturating_sub(recruited + extra)
}

/// Cards of `age`'s deck by id that are not in any city. Of the guilds, whose
/// deck holds only some, as many of the unseen ones as were dealt, at random.
fn unseen_deck(state: &GameState, snapshot: &Snapshot, age: Age, rng: &mut RngState) -> Vec<u8> {
    let players = snapshot.wonders.len();
    let mut deck = vec![0u8; state.cards.len()];
    let mut guilds = Vec::new();
    for def in state.cards.all() {
        if def.name.is_empty() || def.age != age || !def.expansion.is_empty() {
            continue;
        }
        let id = def.id.0 as usize;
        if def.color == CardColor::Purple {
            guilds.push(def.id);
        } else {
            let dealt = |marker: &&u8| **marker as usize <= players;
            deck[id] = def.copies.iter().filter(dealt).count() as u8;
        }
    }
    let seen = |card: &CardId| {
        snapshot.seats.iter().any(|seat| seat.cards.contains(card))
            || snapshot.hands.iter().any(|hand| hand.contains(card))
            || snapshot.pile.iter().flatten().any(|c| c == card)
    };
    rng.shuffle(&mut guilds);
    guilds.sort_by_key(|card| !seen(card)); // stable: seen ones first, the rest shuffled
    for guild in guilds.iter().take(players + 2) {
        deck[guild.0 as usize] = 1;
    }
    for &card in snapshot.seats.iter().flat_map(|seat| &seat.cards) {
        let left = &mut deck[card.0 as usize];
        *left = left.saturating_sub(1);
    }
    deck
}

fn deal_unseen(
    state: &mut GameState,
    snapshot: &Snapshot,
    rng: &mut RngState,
) -> Result<(), String> {
    let mut gone = Vec::new(); // unseen cards of the ages before
    for age in Age::ALL {
        if age.index() < snapshot.age.index() {
            gone.extend(cards_of(&unseen_deck(state, snapshot, age, rng)));
        }
    }
    let dealt = snapshot.leader_step() != Some(LeaderStep::Recruitment);
    let mut deck = match dealt {
        true => unseen_deck(state, snapshot, snapshot.age, rng),
        false => vec![0; state.cards.len()],
    };
    let mut take = |card: CardId| {
        let left = &mut deck[card.0 as usize];
        let found = *left > 0;
        *left -= u8::from(found);
        found
    };
    for &card in snapshot.pile.iter().flatten() {
        if !take(card)
            && let Some(at) = gone.iter().position(|&c| c == card)
        {
            gone.swap_remove(at);
        }
    }
    let viewer = snapshot.viewer as usize;
    let mut hands = vec![Vec::new(); snapshot.hands.len()];
    for &card in &snapshot.hands[viewer] {
        take(card);
        hands[viewer].push(card);
    }
    for (seat, known) in snapshot.hands.iter().enumerate() {
        if seat != viewer {
            let size = hand_size(state, snapshot, seat);
            // A memory of an earlier hand: what no longer fits is let go.
            hands[seat].extend(known.iter().copied().filter(|&card| take(card)).take(size));
        }
    }
    let mut unseen = cards_of(&deck);
    rng.shuffle(&mut unseen);
    for (seat, hand) in hands.iter_mut().enumerate() {
        let size = hand_size(state, snapshot, seat);
        if seat == viewer && !snapshot.between_turns() && hand.len() != size {
            return Err(format!(
                "the hand on turn {} holds {size} cards, not {}",
                snapshot.turn,
                hand.len()
            ));
        }
        while hand.len() < size {
            // Only a table with cards no game deals runs the deck out.
            let card = unseen.pop().or_else(|| gone.pop());
            let card = card.ok_or("no card is left to deal")?;
            hand.push(card);
        }
        hand.sort_unstable_by_key(|card| card.0);
    }
    state.hands = hands;
    state.discarded = match &snapshot.pile {
        Some(pile) => pile.clone(),
        None => {
            gone.append(&mut unseen);
            rng.shuffle(&mut gone);
            gone.truncate(snapshot.discarded);
            gone
        }
    };
    state.last_age_unclaimed.clear();
    Ok(())
}

fn hand_size(state: &GameState, snapshot: &Snapshot, seat: usize) -> usize {
    if snapshot.over() || snapshot.leader_step() == Some(LeaderStep::Recruitment) {
        return 0;
    }
    let between = snapshot.between_turns();
    let played = usize::from(snapshot.turn).saturating_sub(usize::from(!between));
    if played < usize::from(TURNS_PER_AGE) {
        return usize::from(TURNS_PER_AGE) + 1 - played;
    }
    // Babylon (Night) plays its last card before a pick from the pile, but
    // after a leader power.
    usize::from(snapshot.pile.is_none() && state.players[seat].can_play_last_card)
}

fn cards_of(counts: &[u8]) -> Vec<CardId> {
    counts
        .iter()
        .enumerate()
        .flat_map(|(id, &count)| std::iter::repeat_n(CardId(id as u32), count as usize))
        .collect()
}
