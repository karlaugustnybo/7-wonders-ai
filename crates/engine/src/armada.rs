//! Armada expansion: shipyards, fleets, islands, taxes, pirates and naval
//! conflicts (Armada rulebook and effects sheet).
//!
//! Each player has a shipyard with four fleets (Red, Yellow, Blue, Green)
//! that start at space 0 and advance to space 6. A space's printed effect
//! applies while the fleet stands there (Red naval strength, Yellow
//! commercial level, Blue points) or once when the fleet arrives (Yellow
//! coins and taxes, Green explorations).
//!
//! Only one shipyard board is transcribed. The seven boards share every
//! space effect and differ in construction costs and in which fleet their
//! Wonder symbol sits on, so every seat uses that board (docs/references.md).

use crate::effects::Effect;
use crate::military::Fought;
use crate::resources::Cost;
use crate::state::{Decision, GameState};
use crate::types::{Age, CardColor, ExtendedDirection, FleetColor, IslandLevel, PlayerId};

/// The last space of every fleet track.
pub const FLEET_TOP: u8 = 6;

/// Naval strength of the Red fleet, by space.
pub const RED_NAVAL: [i16; 7] = [0, 1, 2, 3, 4, 5, 8];
/// Commercial level of the Yellow fleet, by space.
pub const COMMERCIAL: [u8; 7] = [0, 1, 1, 2, 2, 3, 4];
/// Coins gained when the Yellow fleet reaches a space.
pub const YELLOW_COINS: [u16; 7] = [0, 0, 2, 3, 4, 5, 0];
/// Tax raised when the Yellow fleet reaches a space.
pub const YELLOW_TAX: [u8; 7] = [0, 0, 1, 0, 2, 0, 4];
/// Naval strength of the last Yellow space.
pub const YELLOW_TOP_NAVAL: i16 = 2;
/// Victory points of the Blue fleet, by space.
pub const BLUE_POINTS: [i16; 7] = [0, 1, 2, 4, 6, 8, 10];
/// Naval strength of the last Blue space.
pub const BLUE_TOP_NAVAL: i16 = 1;
/// Naval conflict points per Age: (last, first, second).
pub const NAVAL_TOKENS: [(i16, i16, i16); 3] = [(-1, 3, 1), (-2, 5, 3), (-3, 7, 5)];
/// Island cards offered per exploration at most.
pub const EXPLORATION_OFFER_MAX: usize = 4;

/// The Island level a Green fleet explores on arriving at `space`.
pub fn exploration_level(space: u8) -> Option<IslandLevel> {
    match space {
        2 => Some(IslandLevel::One),
        4 => Some(IslandLevel::Two),
        6 => Some(IslandLevel::Three),
        _ => None,
    }
}

/// One shipyard board: the naval construction cost to reach each space,
/// per fleet, and the fleet its Wonder symbol sits on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ShipyardBoard {
    /// `costs[fleet][space - 1]`: what moving onto `space` costs.
    pub costs: [[Cost; 6]; 4],
    pub wonder_fleet: FleetColor,
}

/// An Island card.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IslandDefinition {
    pub id: u8,
    pub name: &'static str,
    pub level: IslandLevel,
    pub effects: Vec<Effect>,
}

/// A player's Armada state.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ArmadaState {
    /// Space of each fleet, indexed by [`FleetColor::index`].
    pub fleets: [u8; 4],
    /// Naval strength from cards, Wonder stages and islands.
    pub naval_shields: i16,
    /// Points won and lost in Naval Conflicts.
    pub naval_points: i16,
    /// Island cards owned, by id.
    pub islands: Vec<u8>,
    /// Players this player gave a Boarding token this Age.
    pub boardings: Vec<PlayerId>,
    /// Explorations owed at the end of the turn, per Island level.
    pub explorations: [u8; 3],
    /// Extra copies of the most-owned science symbol at game end.
    pub science_most_owned: u8,
    /// Resources a turn bought for 1 coin from the seat two away:
    /// `[RightRight, LeftLeft]` (Emporiums).
    pub far_trade: [u8; 2],
    /// Taxes and Pirates take nothing (Foggy Island).
    pub pirate_immune: bool,
    /// May sit out Naval Conflicts (Forgotten Oasis).
    pub naval_opt_out: bool,
    /// Naval constructions cost one resource less (Ancient Oasis).
    pub naval_discount: bool,
    /// One coin per fleet advance (Wonderous Oasis).
    pub coin_per_advance: bool,
    /// Wonder stages advance a fleet of choice, never by construction
    /// (Lost Island).
    pub wonder_any_fleet: bool,
}

impl ArmadaState {
    pub fn fleet(&self, fleet: FleetColor) -> u8 {
        self.fleets[fleet.index()]
    }

    /// Naval strength for Naval Conflicts.
    pub fn naval_strength(&self) -> i16 {
        let top = |fleet: FleetColor| self.fleet(fleet) == FLEET_TOP;
        self.naval_shields
            + RED_NAVAL[self.fleet(FleetColor::Red) as usize]
            + if top(FleetColor::Yellow) {
                YELLOW_TOP_NAVAL
            } else {
                0
            }
            + if top(FleetColor::Blue) {
                BLUE_TOP_NAVAL
            } else {
                0
            }
    }

    pub fn commercial_level(&self) -> u8 {
        COMMERCIAL[self.fleet(FleetColor::Yellow) as usize]
    }

    pub fn blue_points(&self) -> i16 {
        BLUE_POINTS[self.fleet(FleetColor::Blue) as usize]
    }
}

/// The fleet a card colour builds with naval construction.
pub fn fleet_of(color: CardColor) -> Option<FleetColor> {
    match color {
        CardColor::Red => Some(FleetColor::Red),
        CardColor::Yellow => Some(FleetColor::Yellow),
        CardColor::Blue => Some(FleetColor::Blue),
        CardColor::Green => Some(FleetColor::Green),
        _ => None,
    }
}

/// The seat two away from `player` in `direction`.
pub fn far_seat(state: &GameState, player: PlayerId, direction: ExtendedDirection) -> PlayerId {
    match direction {
        ExtendedDirection::LeftLeft => state.left(state.left(player)),
        ExtendedDirection::RightRight => state.right(state.right(player)),
    }
}

/// What `player` pays to advance `fleet` one space by naval construction,
/// or `None` when the fleet is at the top.
pub fn construction_cost(state: &GameState, player: PlayerId, fleet: FleetColor) -> Option<&Cost> {
    let space = state.player(player).armada.fleet(fleet);
    if space >= FLEET_TOP {
        return None;
    }
    let board = state
        .cards
        .shipyard
        .as_ref()
        .expect("Armada has a shipyard");
    Some(&board.costs[fleet.index()][space as usize])
}

/// Move `fleet` one space and apply the space it reaches. Coins arrive at
/// once; taxes and explorations wait for the end of the turn.
pub fn advance_fleet(state: &mut GameState, player: PlayerId, fleet: FleetColor) {
    let armada = &mut state.player_mut(player).armada;
    let space = armada.fleet(fleet);
    assert!(space < FLEET_TOP, "{fleet:?} fleet is already at the top");
    let space = space + 1;
    armada.fleets[fleet.index()] = space;
    let mut coins = u16::from(armada.coin_per_advance);
    match fleet {
        FleetColor::Yellow => {
            coins += YELLOW_COINS[space as usize];
            raise_tax(state, player, YELLOW_TAX[space as usize]);
        }
        FleetColor::Green => {
            if let Some(level) = exploration_level(space) {
                armada.explorations[level as usize] += 1;
            }
        }
        FleetColor::Red | FleetColor::Blue => {}
    }
    let p = state.player_mut(player);
    p.coins = p.coins.saturating_add(coins);
}

/// The fleets that can still advance, as a mask over [`FleetColor::index`].
pub fn open_fleets(state: &GameState, player: PlayerId) -> u8 {
    let armada = &state.player(player).armada;
    FleetColor::ALL
        .iter()
        .filter(|&&fleet| armada.fleet(fleet) < FLEET_TOP)
        .fold(0, |mask, fleet| mask | 1 << fleet.index())
}

/// Only the highest tax raised in a turn is collected; every player who
/// raised it is exempt.
fn raise_tax(state: &mut GameState, player: PlayerId, amount: u8) {
    if amount == 0 {
        return;
    }
    let tax = &mut state.tax;
    if amount > tax.amount {
        tax.amount = amount;
        tax.raisers = 0;
    }
    if amount == tax.amount {
        tax.raisers |= 1 << player;
    }
}

/// Collect the turn's tax: everyone else pays it minus their commercial
/// level. Called at the very end of the turn, with the other coin losses.
pub fn collect_tax(state: &mut GameState) {
    let tax = std::mem::take(&mut state.tax);
    if tax.amount == 0 {
        return;
    }
    for seat in 0..state.num_players() as PlayerId {
        let armada = &state.player(seat).armada;
        if tax.raisers & (1 << seat) != 0 || armada.pirate_immune {
            continue;
        }
        let owed = tax.amount.saturating_sub(armada.commercial_level());
        crate::apply::lose_coins(state, seat, u16::from(owed));
    }
}

/// Pirate: every other player loses coins equal to their commercial level.
pub fn pirate(state: &mut GameState, player: PlayerId) {
    for seat in (0..state.num_players() as PlayerId).filter(|&seat| seat != player) {
        let armada = &state.player(seat).armada;
        if armada.pirate_immune {
            continue;
        }
        let owed = armada.commercial_level();
        crate::apply::lose_coins(state, seat, u16::from(owed));
    }
}

/// Draw the top Island card of `level`, if any is left, and keep it.
pub fn draw_island(state: &mut GameState, player: PlayerId, level: IslandLevel) {
    if let Some(island) = state.island_decks[level as usize].pop() {
        gain_island(state, player, island);
    }
}

/// Put `island` in front of `player` and apply its lasting effects. Its
/// points are scored from the island list at game end, on their own line.
pub fn gain_island(state: &mut GameState, player: PlayerId, island: u8) {
    state.player_mut(player).armada.islands.push(island);
    let cards = std::sync::Arc::clone(&state.cards);
    let def = &cards.islands[island as usize];
    assert_eq!(def.id, island, "islands are registered by id");
    for effect in def.effects.iter().filter(|e| !is_island_points(e)) {
        if let Some(loss) = crate::apply::apply_immediate(state, player, effect) {
            assert!(loss.is_coin_loss(), "island effect {loss:?} is deferred");
            state.pending_losses.push((player, loss));
        }
    }
}

/// Island effects scored at game end rather than applied.
pub fn is_island_points(effect: &Effect) -> bool {
    matches!(
        effect,
        Effect::VictoryPoints(_)
            | Effect::PointsPerCommercialLevel { .. }
            | Effect::PointsPerIsland(_)
            | Effect::PointsPerChosenColor
    )
}

/// Open the next pending exploration, lowest level first: each explorer is
/// offered up to four cards of that level, split evenly when the deck runs
/// short, and keeps one. Returns whether any offer was made.
pub fn open_exploration(state: &mut GameState) -> bool {
    for level in 0..3 {
        let explorers: Vec<PlayerId> = (0..state.num_players() as PlayerId)
            .filter(|&p| state.player(p).armada.explorations[level] > 0)
            .collect();
        if explorers.is_empty() {
            continue;
        }
        let share = state.island_decks[level].len() / explorers.len();
        let offered = share.min(EXPLORATION_OFFER_MAX);
        for &p in &explorers {
            let explorations = &mut state.player_mut(p).armada.explorations[level];
            // An empty deck ends every exploration of the level.
            *explorations = if offered == 0 { 0 } else { *explorations - 1 };
            if offered == 0 {
                continue;
            }
            let deck = &mut state.island_decks[level];
            let offer = deck.split_off(deck.len() - offered);
            state.player_mut(p).decisions.push(Decision::Island(offer));
        }
        if offered > 0 {
            return true;
        }
    }
    false
}

/// `player` keeps `island` from `offer`; the rest go back and the deck is
/// shuffled.
pub fn keep_island(state: &mut GameState, player: PlayerId, offer: &[u8], island: u8) {
    let level = state.cards.islands[island as usize].level as usize;
    let deck = &mut state.island_decks[level];
    deck.extend(offer.iter().copied().filter(|&id| id != island));
    state.rng.shuffle(deck);
    gain_island(state, player, island);
}

/// Resolve the Naval Conflict of `age`. The strongest player scores the
/// first-place points (tied strongest each score the second-place points
/// instead), the next strongest the second-place points if alone and not
/// also weakest, and every weakest player loses points. Nothing happens when
/// all are equal. A Forgotten Oasis owner sits out exactly when they would
/// lose.
pub fn resolve_naval_conflict(state: &mut GameState, age: Age) {
    let n = state.num_players();
    let strength: Vec<i16> = (0..n as PlayerId)
        .map(|p| state.player(p).armada.naval_strength())
        .collect();
    let mut playing = vec![true; n];
    let mut ranks = naval_ranks(&strength, &playing);
    // Each pass removes at least one player, so this ends within n passes.
    for _ in 0..n {
        let mut changed = false;
        for p in 0..n {
            let opts_out = state.player(p as PlayerId).armada.naval_opt_out;
            if playing[p] && opts_out && ranks[p] == NavalRank::Last {
                playing[p] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        ranks = naval_ranks(&strength, &playing);
    }
    let (last, first, second) = NAVAL_TOKENS[age.index()];
    for (p, rank) in ranks.into_iter().enumerate() {
        let points = match rank {
            NavalRank::First => first,
            NavalRank::Second => second,
            NavalRank::Last => last,
            NavalRank::None => 0,
        };
        state.players[p].armada.naval_points += points;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NavalRank {
    First,
    Second,
    Last,
    None,
}

/// Rank the `playing` players by naval strength.
fn naval_ranks(strength: &[i16], playing: &[bool]) -> Vec<NavalRank> {
    let mut ranks = vec![NavalRank::None; strength.len()];
    let values = || {
        (0..strength.len())
            .filter(|&p| playing[p])
            .map(|p| strength[p])
    };
    let (Some(max), Some(min)) = (values().max(), values().min()) else {
        return ranks;
    };
    if max == min {
        return ranks;
    }
    let count = |s: i16| values().filter(|&v| v == s).count();
    let tied_max = count(max) > 1;
    let below = values().filter(|&v| v < max).max();
    let second = below.filter(|&s| !tied_max && s > min && count(s) == 1);
    for p in (0..strength.len()).filter(|&p| playing[p]) {
        ranks[p] = match strength[p] {
            s if s == max && tied_max => NavalRank::Second,
            s if s == max => NavalRank::First,
            s if s == min => NavalRank::Last,
            s if Some(s) == second => NavalRank::Second,
            _ => NavalRank::None,
        };
    }
    ranks
}

/// Resolve every Boarding token of the Age: one extra military conflict
/// between the giver and the receiver, after the regular conflicts.
/// Diplomacy does not skip it, and either side can win it. Seats in
/// `fought` already faced each other this Age and do not fight again.
pub fn resolve_boardings(state: &mut GameState, age: Age, mut fought: Fought) {
    for giver in 0..state.num_players() as PlayerId {
        let targets = std::mem::take(&mut state.player_mut(giver).armada.boardings);
        for target in targets {
            let both = crate::military::pair(giver, target);
            if fought & both != 0 {
                continue;
            }
            fought |= both;
            let (a, b) = (
                state.player(giver).shields(),
                state.player(target).shields(),
            );
            let (winner, loser) = match a.cmp(&b) {
                std::cmp::Ordering::Greater => (giver, target),
                std::cmp::Ordering::Less => (target, giver),
                std::cmp::Ordering::Equal => continue,
            };
            crate::military::gain_victory_token(state, winner, age);
            crate::military::gain_defeat_token(state, loser);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(strength: &[i16]) -> Vec<NavalRank> {
        naval_ranks(strength, &vec![true; strength.len()])
    }

    #[test]
    fn naval_ranks_follow_the_rulebook() {
        use NavalRank::*;
        assert_eq!(ranks(&[3, 3, 3]), vec![None, None, None]);
        assert_eq!(ranks(&[5, 3, 1, 1]), vec![First, Second, Last, Last]);
        // Tied strongest share second place; nobody else is second.
        assert_eq!(ranks(&[5, 5, 3, 1]), vec![Second, Second, None, Last]);
        // A tied runner-up is not second.
        assert_eq!(ranks(&[5, 3, 3, 1]), vec![First, None, None, Last]);
        // Two strengths: the weaker are last, never second.
        assert_eq!(ranks(&[5, 1, 1]), vec![First, Last, Last]);
    }
}
