//! A table rebuilt from how it stands, without its history: the cards,
//! stages, coins and tokens in front of every seat, and the viewer's hand.
//!
//! [`crate::tracker`] knows more, as it replays every play, but one play it
//! cannot explain leaves it with nothing. A snapshot takes what lies on the
//! table as it is, even where no game could have dealt it.
//! What nobody can see (the other hands, the discard pile) is drawn at random
//! from the cards of the deck not in sight; hands the viewer saw earlier in
//! the age may be given in part.

use std::sync::Arc;

use engine::actions::place_without_cost;
use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::CardRegistry;
use engine::edifice::EdificeRegistry;
use engine::leaders::LeaderRegistry;
use engine::rng::RngState;
use engine::rules::{TURNS_PER_AGE, setup_with_leaders};
use engine::state::{DiscardBuild, GameConfig, GamePhase, GameState};
use engine::types::{Age, CardColor, CardId, PlayerId, Seed, WonderId};
use engine::wonders::WonderRegistry;

/// What lies in front of a seat.
#[derive(Clone, Debug, Default)]
pub struct Seat {
    pub cards: Vec<CardId>,
    pub stages: u8,
    pub coins: u16,
    /// Military victories won in each age.
    pub victories: [u8; 3],
    pub defeats: u8,
}

/// A table as it stands before a play.
#[derive(Clone, Debug)]
pub struct Snapshot {
    /// The boards clockwise; seat `p + 1` sits on `p`'s left.
    pub wonders: Vec<WonderId>,
    pub viewer: PlayerId,
    pub age: Age,
    /// The turn being played, 7 for Babylon (Night)'s extra one, 0 once the
    /// game is over. With `pile`, the turn just played.
    pub turn: u8,
    pub seats: Vec<Seat>,
    /// What is known of each hand; the viewer's is whole.
    pub hands: Vec<Vec<CardId>>,
    /// How many cards lie in the discard pile.
    pub discarded: usize,
    /// The whole pile, when the viewer is to build from it.
    pub pile: Option<Vec<CardId>>,
    pub seed: u64,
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
    let mut config = GameConfig::standard(players as u8);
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
        set_city(&mut state, index as PlayerId, seat, snapshot.age)?;
    }
    let mut rng = RngState::from_seed(snapshot.seed);
    deal_unseen(&mut state, snapshot, &mut rng)?;
    let age = snapshot.age;
    if snapshot.turn == 0 {
        state.phase = GamePhase::GameOver;
    } else if snapshot.pile.is_some() {
        state
            .player_mut(snapshot.viewer)
            .owe_discard_build(DiscardBuild::Halikarnassos);
        let turn = snapshot.turn;
        state.turn = turn;
        state.phase = GamePhase::DiscardBuild { age, turn };
    } else {
        state.turn = snapshot.turn;
        state.phase = GamePhase::Drafting {
            age,
            turn: snapshot.turn,
        };
    }
    Ok(state)
}

fn set_city(state: &mut GameState, seat: PlayerId, city: &Seat, age: Age) -> Result<(), String> {
    let stages = state.player(seat).wonder_stages.max;
    if city.stages > stages {
        return Err(format!("a board of {stages} stages has {}", city.stages));
    }
    place_without_cost(state, seat, &city.cards, city.stages);
    let this_age = city.cards.iter().any(|&c| state.card_def(c).age == age);
    let player = state.player_mut(seat);
    // The coins and builds those effects gave are long settled.
    player.coins = city.coins;
    player.discard_builds_owed = 0;
    player.victory_tokens = city.victories;
    player.defeat_tokens = city.defeats;
    player.built_card_this_age = this_age;
    Ok(())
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
    let mut deck = unseen_deck(state, snapshot, snapshot.age, rng);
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
        if seat == viewer && snapshot.pile.is_none() && hand.len() != size {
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
    if snapshot.turn == 0 {
        return 0;
    }
    let played = usize::from(snapshot.turn) - usize::from(snapshot.pile.is_none());
    if played < usize::from(TURNS_PER_AGE) {
        return usize::from(TURNS_PER_AGE) + 1 - played;
    }
    usize::from(snapshot.pile.is_none() && state.players[seat].can_play_last_card)
}

fn cards_of(counts: &[u8]) -> Vec<CardId> {
    counts
        .iter()
        .enumerate()
        .flat_map(|(id, &count)| std::iter::repeat_n(CardId(id as u32), count as usize))
        .collect()
}
