//! Action model and the legal-action generator (spec sections 17, 19, 20).
//!
//! 7 Wonders is a simultaneous game: every player chooses one action per
//! drafting turn without seeing the others' choices. The engine therefore
//! exposes [`legal_actions`] per player and resolves a full [`JointAction`]
//! at once via [`resolve_actions`].
//!
//! The generator is the one source of truth: an action is valid exactly
//! when the generator offers it, so pricing (discounts, rebates, Leader and
//! Armada powers) lives in one place.

use crate::apply::{apply_immediate, apply_leader_effect, remove_leader_effect, resolve_deferred};
use crate::armada::FLEET_TOP;
use crate::effects::Effect;
use crate::error::GameError;

use crate::payment::{FreeReason, PaymentContext, PaymentPlan, Purchase};
use crate::resources::Cost;
use crate::state::{Decision, GamePhase, GameState};
use crate::types::{
    Age, CardCategory, CardColor, CardId, FleetColor, LeaderId, PlayerId, StageIndex,
};

/// A single player action (spec section 17).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Action {
    /// Build a structure from the hand, paying `payment`. With `naval`, the
    /// same payment also advances the card colour's fleet (Armada naval
    /// construction); a free build then pays only the naval part.
    BuildCard {
        card: CardId,
        payment: PaymentPlan,
        naval: bool,
    },
    /// Bury `card` to build the next wonder `stage`, paying `payment`. With
    /// `naval`, also advance the Wonder's fleet (Armada); with `edifice`,
    /// also pay to take a Participation pawn (Edifice). `option` is the
    /// effect taken where the stage offers two (Carthage), else 0: the
    /// builder commits to it with the card, before seeing the other plays.
    BuildWonder {
        card: CardId,
        stage: StageIndex,
        option: u8,
        payment: PaymentPlan,
        naval: bool,
        edifice: bool,
    },
    /// Discard `card` to the discard pile and gain 3 coins.
    Discard { card: CardId },
    /// Armada: sell `card` and advance the Yellow fleet instead of taking
    /// the coins.
    DiscardForFleet { card: CardId },
    /// Babel expansion: discard `card` to build Babel tile `tile` onto the
    /// Babel board.
    BuildBabelTile { card: CardId, tile: u8 },
    /// Answer the player's first pending [`Decision`].
    Choose(Pick),
    /// Play a leader in a leader phase ([`GamePhase::is_leader_phase`]). Only
    /// [`decisions_into`] lists these, and only
    /// [`crate::rules::advance_decisions`] plays them.
    Leader(LeaderRecruitAction),
}

/// An answer to a [`Decision`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pick {
    /// The fleets to advance, as a mask over [`FleetColor::index`].
    Fleets(u8),
    /// The Island card to keep.
    Island(u8),
    /// The Age of the pawn to take.
    Age(Age),
    /// The built card to return.
    Card(CardId),
    /// The Military Victory tokens to return, per Age.
    Tokens([u8; 3]),
}

impl Action {
    /// The hand card this action consumes, if any.
    pub fn card(&self) -> Option<CardId> {
        match self {
            Action::BuildCard { card, .. }
            | Action::BuildWonder { card, .. }
            | Action::Discard { card }
            | Action::DiscardForFleet { card }
            | Action::BuildBabelTile { card, .. } => Some(*card),
            Action::Choose(_) | Action::Leader(_) => None,
        }
    }

    /// The leader this action plays, if any.
    pub fn leader(&self) -> Option<LeaderId> {
        match self {
            Action::Leader(play) => Some(play.leader()),
            _ => None,
        }
    }
}

/// A player paired with their chosen action.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PlayerAction {
    pub player: PlayerId,
    pub action: Action,
}

/// One action per player, resolved simultaneously.
pub type JointAction = Vec<PlayerAction>;

/// Coins granted for discarding a card.
pub const DISCARD_COIN_REWARD: u16 = 3;

/// Generate every legal action for `player` in the current state.
///
/// The returned actions are guaranteed resolvable. Distinct payment plans
/// (including left vs right purchases) are distinct actions, per the spec.
/// An empty list means the player sits this step out: their hand is empty
/// (Babylon's extra turn), they owe no discard build, or they have nothing
/// to decide.
pub fn legal_actions(state: &GameState, player: PlayerId) -> Vec<Action> {
    let mut out = Vec::new();
    legal_actions_into(state, player, &mut out);
    out
}

/// [`legal_actions`] into a reused buffer: `out` is cleared, then filled.
/// Hot loops should keep one buffer, since the list often has hundreds of
/// entries.
pub fn legal_actions_into(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    out.clear();
    match state.phase {
        GamePhase::Drafting { .. } => hand_actions(state, player, out),
        GamePhase::DiscardBuild { .. } => discard_build_actions(state, player, out),
        GamePhase::Choice { .. } | GamePhase::EdificePenalty { .. } => {
            pick_actions(state, player, out)
        }
        _ => {}
    }
}

/// Everything `player` can do in any phase, leader phases included, as one
/// list: what a policy that plays whole games chooses from.
/// [`crate::rules::advance_decisions`] plays the choices.
pub fn decisions_into(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    if state.phase.is_leader_phase() {
        out.clear();
        let plays = leader_legal_actions(state, player);
        out.extend(plays.into_iter().map(Action::Leader));
    } else {
        legal_actions_into(state, player, out);
    }
}

/// Keep one action per play in `actions`, so a policy chooses *what* to do
/// and a fixed rule chooses how to pay.
///
/// A play is the action without its payment (card, verb, stage, naval,
/// edifice). Its kept payment spends the fewest coins; among those, it pays
/// the neighbour with more points now the most, so coins go to the player
/// who needs them least. A level tie keeps the first listed. Duplicate
/// actions (two copies of a card in hand) collapse to one. Order is
/// otherwise preserved.
///
/// Measured on a strong network: it picked a non-cheapest payment in 0.3 %
/// of multi-payment decisions and split cost ties evenly, while payment
/// variants made lists of up to ~440 actions for at most ~21 plays.
pub fn canonical_payments(state: &GameState, player: PlayerId, actions: &mut Vec<Action>) {
    if actions.len() < 2 {
        return;
    }
    let left_ahead = crate::scoring::final_score(state, state.left(player))
        > crate::scoring::final_score(state, state.right(player));
    canonical_payments_given(left_ahead, actions);
}

/// `canonical_payments` for a caller that already knows whether the left
/// neighbour has more points than the right (a batch scores each seat once).
pub fn canonical_payments_given(left_ahead: bool, actions: &mut Vec<Action>) {
    if actions.len() < 2 {
        return;
    }
    let rank = |action: &Action| match payment_of(action) {
        None => (0, std::cmp::Reverse(0)),
        Some(plan) => {
            let to_leader = if left_ahead {
                plan.coins_left
            } else {
                plan.coins_right
            };
            (plan.coins, std::cmp::Reverse(to_leader))
        }
    };
    // Plays per decision are few (<= ~21), so a linear scan beats hashing.
    // Payment variants of one play are listed together, so the scan starts
    // from the newest play. `best` holds the kept index of each play: on the
    // stack, since rollouts call this for every seat at every step, and on
    // the heap only past `PLAYS_ON_STACK` plays.
    let mut stack = [0usize; PLAYS_ON_STACK];
    let mut heap: Vec<usize> = Vec::new();
    let mut plays = 0;
    for (index, action) in actions.iter().enumerate() {
        let best = if heap.is_empty() {
            &mut stack[..plays]
        } else {
            &mut heap[..]
        };
        match best
            .iter_mut()
            .rev()
            .find(|kept| same_play(&actions[**kept], action))
        {
            Some(kept) => {
                if rank(action) < rank(&actions[*kept]) {
                    *kept = index;
                }
            }
            None => {
                if plays < PLAYS_ON_STACK {
                    stack[plays] = index;
                } else {
                    if heap.is_empty() {
                        heap.extend_from_slice(&stack);
                    }
                    heap.push(index);
                }
                plays += 1;
            }
        }
    }
    let kept = if heap.is_empty() {
        &mut stack[..plays]
    } else {
        &mut heap[..]
    };
    assert_eq!(kept.len(), plays);
    // Move the kept actions to the front in list order. Sorted, the j-th kept
    // index is at least j and above every earlier one, so each swap only
    // takes an action from a slot no later kept index needs.
    kept.sort_unstable();
    for (slot, &index) in kept.iter().enumerate() {
        actions.swap(slot, index);
    }
    actions.truncate(plays);
}

/// Plays `canonical_payments_given` tracks without allocating; ~21 is the
/// most measured.
const PLAYS_ON_STACK: usize = 64;

/// How `action` pays; None for a play that costs nothing to anyone.
pub fn payment_of(action: &Action) -> Option<&PaymentPlan> {
    match action {
        Action::BuildCard { payment, .. }
        | Action::BuildWonder { payment, .. }
        | Action::Leader(LeaderRecruitAction::BuildWonderWithLeader { payment, .. }) => {
            Some(payment)
        }
        _ => None,
    }
}

/// Whether `a` and `b` are the same play, ignoring how they pay: what
/// `canonical_payments` groups by.
pub fn same_play(a: &Action, b: &Action) -> bool {
    match (a, b) {
        (
            Action::BuildCard { card, naval, .. },
            Action::BuildCard {
                card: other_card,
                naval: other_naval,
                ..
            },
        ) => card == other_card && naval == other_naval,
        (
            Action::BuildWonder {
                card,
                stage,
                option,
                naval,
                edifice,
                ..
            },
            Action::BuildWonder {
                card: other_card,
                stage: other_stage,
                option: other_option,
                naval: other_naval,
                edifice: other_edifice,
                ..
            },
        ) => {
            card == other_card
                && stage == other_stage
                && option == other_option
                && naval == other_naval
                && edifice == other_edifice
        }
        (
            Action::Leader(LeaderRecruitAction::BuildWonderWithLeader {
                leader,
                stage,
                option,
                naval,
                edifice,
                ..
            }),
            Action::Leader(LeaderRecruitAction::BuildWonderWithLeader {
                leader: other_leader,
                stage: other_stage,
                option: other_option,
                naval: other_naval,
                edifice: other_edifice,
                ..
            }),
        ) => {
            leader == other_leader
                && stage == other_stage
                && option == other_option
                && naval == other_naval
                && edifice == other_edifice
        }
        _ => a == b,
    }
}

/// One way to build a Wonder stage, whichever card is buried.
#[derive(Clone, Copy)]
struct StageOption {
    stage: StageIndex,
    option: u8,
    payment: PaymentPlan,
    naval: bool,
    edifice: bool,
}

/// Drafting turn: every way to play each card in the hand.
fn hand_actions(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    let p = state.player(player);
    let hand = &state.hands[player as usize];
    let payments = PaymentContext::new(state, player);
    let wonder_free = wonder_free_colors(state, player);
    // Per-thread scratch, so pricing does not allocate.
    let mut pool = PLAN_POOL.take();
    let mut stages = STAGE_POOL.take();
    stages.clear();
    stage_options(state, player, &payments, &mut pool, &mut stages);
    let sell_for_fleet = sells_for_fleet(state, player);
    let babel = state.config.expansions.babel;

    out.reserve(hand.len() * (3 + stages.len()));
    for &card in hand {
        // Discard is always legal.
        out.push(Action::Discard { card });
        if sell_for_fleet {
            out.push(Action::DiscardForFleet { card });
        }

        // Build structure — forbidden if the player already built a card
        // with this name (the Age I and Age II grey cards share names).
        if !has_built_same_name(state, player, card) {
            build_actions(state, player, card, &payments, wonder_free, &mut pool, out);
        }

        // Build wonder stage — always allowed (burying a duplicate is legal),
        // provided the wonder is not complete.
        out.extend(stages.iter().map(|s| Action::BuildWonder {
            card,
            stage: s.stage,
            option: s.option,
            payment: s.payment,
            naval: s.naval,
            edifice: s.edifice,
        }));

        // Babel expansion: discard card to build a Babel tile.
        if babel {
            for &tile in &p.babel_tiles {
                out.push(Action::BuildBabelTile { card, tile });
            }
        }
    }
    PLAN_POOL.set(pool);
    STAGE_POOL.set(stages);
}

/// Whether selling a card may advance the Yellow fleet instead of paying.
fn sells_for_fleet(state: &GameState, player: PlayerId) -> bool {
    state.config.expansions.armada
        && state.player(player).armada.fleet(FleetColor::Yellow) < FLEET_TOP
}

/// Whether `hand_actions` would offer `action` for `card`. Only options of
/// the action's own kind are generated, since validation runs every turn.
fn is_legal_hand_action(
    state: &GameState,
    player: PlayerId,
    card: CardId,
    action: &Action,
) -> bool {
    let p = state.player(player);
    match action {
        Action::Discard { .. } => true,
        Action::DiscardForFleet { .. } => sells_for_fleet(state, player),
        Action::BuildBabelTile { tile, .. } => {
            state.config.expansions.babel && p.babel_tiles.contains(tile)
        }
        Action::BuildCard { payment, naval, .. } => {
            if has_built_same_name(state, player, card) {
                return false;
            }
            let wonder_free = wonder_free_colors(state, player);
            // The common builds are checked directly; naval ones enumerate.
            if !naval {
                if payment.free != FreeReason::Paid {
                    return free_plan(state, player, card, wonder_free) == Some(*payment);
                }
                let payments = PaymentContext::new(state, player);
                return payments.admits(&card_purchase(state, player, card), payment);
            }
            let payments = PaymentContext::new(state, player);
            let mut pool = PLAN_POOL.take();
            let mut builds = ACTION_POOL.take();
            builds.clear();
            build_actions(
                state,
                player,
                card,
                &payments,
                wonder_free,
                &mut pool,
                &mut builds,
            );
            let legal = builds.contains(action);
            PLAN_POOL.set(pool);
            ACTION_POOL.set(builds);
            legal
        }
        Action::BuildWonder {
            stage,
            option,
            payment,
            naval,
            edifice,
            ..
        } => {
            let payments = PaymentContext::new(state, player);
            let mut pool = PLAN_POOL.take();
            let mut stages = STAGE_POOL.take();
            stages.clear();
            stage_options(state, player, &payments, &mut pool, &mut stages);
            let legal = stages.iter().any(|s| {
                s.stage == *stage
                    && s.option == *option
                    && s.payment == *payment
                    && s.naval == *naval
                    && s.edifice == *edifice
            });
            PLAN_POOL.set(pool);
            STAGE_POOL.set(stages);
            legal
        }
        Action::Choose(_) | Action::Leader(_) => false,
    }
}

/// Every way `player` can build `card`: free (a chain, else a Wonder or
/// Leader power) or paid, each with or without a naval construction.
fn build_actions(
    state: &GameState,
    player: PlayerId,
    card: CardId,
    payments: &PaymentContext,
    wonder_free: u8,
    pool: &mut Vec<PaymentPlan>,
    out: &mut Vec<Action>,
) {
    let p = state.player(player);
    let def = state.card_def(card);
    let naval = naval_cost(state, player, def.color);
    if let Some(free) = free_plan(state, player, card, wonder_free) {
        out.push(Action::BuildCard {
            card,
            payment: free,
            naval: false,
        });
        if let Some(naval) = naval {
            let purchase = Purchase {
                item_fewer: p.armada.naval_discount,
                bank: p.bank_purchase,
                ..Purchase::of(naval)
            };
            pool.clear();
            payments.plans_into(&purchase, pool);
            out.extend(pool.iter().map(|&plan| Action::BuildCard {
                card,
                payment: PaymentPlan {
                    free: free.free,
                    ..plan
                },
                naval: true,
            }));
        }
    }
    // Paid builds: one action per feasible payment plan.
    let mut purchase = card_purchase(state, player, card);
    pool.clear();
    payments.plans_into(&purchase, pool);
    out.extend(pool.iter().map(|&payment| Action::BuildCard {
        card,
        payment,
        naval: false,
    }));
    if let Some(naval) = naval {
        purchase.naval = Some(naval);
        purchase.naval_fewer = p.armada.naval_discount;
        pool.clear();
        payments.plans_into(&purchase, pool);
        out.extend(pool.iter().map(|&payment| Action::BuildCard {
            card,
            payment,
            naval: true,
        }));
    }
}

/// How `player` may build `card` for free: by a chain, else by a Wonder or
/// Leader power. `wonder_free` is [`wonder_free_colors`] for this turn.
fn free_plan(
    state: &GameState,
    player: PlayerId,
    card: CardId,
    wonder_free: u8,
) -> Option<PaymentPlan> {
    let def = state.card_def(card);
    if is_chainable_from(state, player, card) {
        Some(PaymentPlan::free())
    } else if wonder_free & color_bit(def.color) != 0 && !def.cost.is_free() {
        Some(PaymentPlan::wonder())
    } else {
        None
    }
}

/// What a paid build of `card` costs `player`, with their powers.
fn card_purchase<'s>(state: &'s GameState, player: PlayerId, card: CardId) -> Purchase<'s> {
    let p = state.player(player);
    let def = state.card_def(card);
    Purchase {
        item_fewer: p.fewer_resources.iter().any(|c| c.matches_color(def.color)),
        bank: p.bank_purchase,
        ..Purchase::of(&def.cost)
    }
}

/// Every way `player` can pay for each buildable Wonder stage (the next one,
/// or any unbuilt one on Siracusa), with and without a naval construction
/// and an Edifice participation, once per effect it offers (Carthage).
fn stage_options(
    state: &GameState,
    player: PlayerId,
    payments: &PaymentContext,
    pool: &mut Vec<PaymentPlan>,
    out: &mut Vec<StageOption>,
) {
    let p = state.player(player);
    let wonder = state.wonder_def(p.wonder);
    let naval = wonder_naval_cost(state, player);
    let age = leader_age(state);
    let edifice = crate::edifice::can_participate(state, player, age)
        .then(|| crate::edifice::participation_cost(state, age));
    for stage in p.wonder_stages.buildable() {
        let cost = stage_cost(p, &wonder.stages[stage as usize].cost);
        for with_naval in [false, true] {
            if with_naval && naval.is_none() {
                continue;
            }
            for with_edifice in [false, true] {
                if with_edifice && edifice.is_none() {
                    continue;
                }
                let purchase = Purchase {
                    item: &cost,
                    item_fewer: p.fewer_resources.contains(&CardCategory::Wonder),
                    naval: naval.filter(|_| with_naval),
                    naval_fewer: p.armada.naval_discount,
                    coins: edifice.filter(|_| with_edifice).unwrap_or(0),
                    bank: p.bank_purchase,
                };
                pool.clear();
                payments.plans_into(&purchase, pool);
                for option in 0..wonder.stage_options(stage as usize) {
                    out.extend(pool.iter().map(|&payment| StageOption {
                        stage,
                        option,
                        payment,
                        naval: with_naval,
                        edifice: with_edifice,
                    }));
                }
            }
        }
    }
}

/// The naval construction a card of `color` may come with, if any.
fn naval_cost(state: &GameState, player: PlayerId, color: CardColor) -> Option<&Cost> {
    if !state.config.expansions.armada {
        return None;
    }
    let fleet = crate::armada::fleet_of(color)?;
    crate::armada::construction_cost(state, player, fleet)
}

/// The naval construction a Wonder stage may come with: the Wonder's fleet,
/// unless a Lost Island replaced it with a free advance.
fn wonder_naval_cost(state: &GameState, player: PlayerId) -> Option<&Cost> {
    if !state.config.expansions.armada || state.player(player).armada.wonder_any_fleet {
        return None;
    }
    crate::armada::construction_cost(state, player, wonder_fleet(state))
}

/// The fleet a Wonder stage's naval construction advances.
fn wonder_fleet(state: &GameState) -> FleetColor {
    let board = state.cards.shipyard.as_ref();
    board.expect("Armada has a shipyard").wonder_fleet
}

/// Halikarnassos step: one free build per distinct card name in the discard
/// pile that the player has not built yet. Never with a naval construction.
fn discard_build_actions(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    if discard_builder(state) != Some(player) {
        return;
    }
    let p = state.player(player);
    let mut seen: Vec<&'static str> = Vec::new();
    for &card in &state.discarded {
        let name = state.card_def(card).name;
        if p.has_built_name(name) || seen.contains(&name) {
            continue;
        }
        seen.push(name);
        out.push(Action::BuildCard {
            card,
            payment: PaymentPlan::discard(),
            naval: false,
        });
    }
}

/// The seat whose owed discard build resolves next: the earliest power in
/// [`DiscardBuild`] order, then the lowest seat.
pub(crate) fn discard_builder(state: &GameState) -> Option<PlayerId> {
    (0..state.num_players() as PlayerId)
        .filter(|&p| state.player(p).discard_builds_owed != 0)
        .min_by_key(|&p| (state.player(p).discard_builds_owed.trailing_zeros(), p))
}

/// Whether `player` has any card in the discard pile they could build.
pub(crate) fn has_discard_build(state: &GameState, player: PlayerId) -> bool {
    let p = state.player(player);
    state
        .discarded
        .iter()
        .any(|&card| !p.has_built_name(state.card_def(card).name))
}

/// Every answer to `player`'s first pending decision.
fn pick_actions(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    let p = state.player(player);
    let Some(decision) = p.decisions.first() else {
        return;
    };
    match decision {
        Decision::Fleets(n) => {
            let open = crate::armada::open_fleets(state, player);
            let count = u32::from(*n).min(open.count_ones());
            out.extend(
                (1..16u8)
                    .filter(|&mask| mask & !open == 0 && mask.count_ones() == count)
                    .map(|mask| Action::Choose(Pick::Fleets(mask))),
            );
        }
        Decision::Island(offer) => {
            out.extend(offer.iter().map(|&id| Action::Choose(Pick::Island(id))));
        }
        Decision::PawnAge => {
            out.extend(Age::ALL.map(|age| Action::Choose(Pick::Age(age))));
        }
        Decision::RemoveCard(color) => out.extend(
            p.built_cards
                .iter()
                .filter(|&id| state.card_def(id).color == *color)
                .map(|id| Action::Choose(Pick::Card(id))),
        ),
        Decision::LoseVictoryTokens(n) => {
            let held = p.victory_tokens;
            for first in 0..=held[0].min(*n) {
                for second in 0..=held[1].min(n - first) {
                    let third = n - first - second;
                    if third <= held[2] {
                        out.push(Action::Choose(Pick::Tokens([first, second, third])));
                    }
                }
            }
        }
    }
}

/// Whether `player`'s first pending decision has any answer.
pub(crate) fn has_pick(state: &GameState, player: PlayerId) -> bool {
    let mut picks = Vec::new();
    pick_actions(state, player, &mut picks);
    !picks.is_empty()
}

/// The card colours a Wonder or Leader power lets `player` build for free
/// this turn, as a bitmask of [`color_bit`]: Olympia's powers, Ramses
/// (Purple cards) or Caligula (one Black card per Age). Computed once per
/// turn, since it does not depend on the card beyond its colour.
fn wonder_free_colors(state: &GameState, player: PlayerId) -> u8 {
    let p = state.player(player);
    let mut colors = olympia_free_colors(state, player);
    if p.free_purple_cards {
        colors |= color_bit(CardColor::Purple);
    }
    if p.free_black_per_age && !p.free_black_used {
        colors |= color_bit(CardColor::Black);
    }
    colors
}

/// Whether a free build of `card` spends Caligula's once-per-Age power:
/// it is Black, the power is unused, and no Olympia power covers it.
fn uses_caligula(state: &GameState, player: PlayerId, card: CardId) -> bool {
    let p = state.player(player);
    let black = color_bit(CardColor::Black);
    p.free_black_per_age
        && !p.free_black_used
        && state.card_def(card).color == CardColor::Black
        && olympia_free_colors(state, player) & black == 0
}

/// The colours an Olympia power makes free for `player` this turn: every
/// colour for the first or last card of an Age, else the colours not built
/// yet.
fn olympia_free_colors(state: &GameState, player: PlayerId) -> u8 {
    let p = state.player(player);
    let first_of_age = p.free_first_of_age && !p.built_card_this_age;
    let last_of_age =
        p.free_last_of_age && state.turn == crate::rules::turns_for_age(&state.config);
    if first_of_age || last_of_age {
        return u8::MAX;
    }
    if !p.free_first_of_color {
        return 0;
    }
    let built = p
        .built_cards
        .iter()
        .fold(0, |built, id| built | color_bit(state.card_def(id).color));
    !built
}

/// One bit per card colour, for colour sets.
fn color_bit(color: CardColor) -> u8 {
    const _: () = assert!(CardColor::ALL.len() <= 8, "colour sets are a u8");
    1 << color as u8
}

/// Whether `player` built a card named like `card`, which forbids building
/// it (the Age I and Age II grey cards share names).
fn has_built_same_name(state: &GameState, player: PlayerId, card: CardId) -> bool {
    state
        .cards
        .same_name(card)
        .intersects(&state.player(player).built_cards)
}

/// What `p` pays for a Wonder stage printed with `printed`: the Architect
/// Firm waives the resources but not the coins.
fn stage_cost(p: &crate::state::PlayerState, printed: &Cost) -> Cost {
    if p.free_wonder_stages {
        Cost::coins(printed.coins)
    } else {
        printed.clone()
    }
}

thread_local! {
    static PLAN_POOL: std::cell::Cell<Vec<PaymentPlan>> = const { std::cell::Cell::new(Vec::new()) };
    static STAGE_POOL: std::cell::Cell<Vec<StageOption>> = const { std::cell::Cell::new(Vec::new()) };
    static ACTION_POOL: std::cell::Cell<Vec<Action>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Whether `player` may build `card` for free via chaining: either one of the
/// player's built cards lists its name in `chains_to`, or its `chains_from`
/// names a card the player has built.
fn is_chainable_from(state: &GameState, player: PlayerId, card: CardId) -> bool {
    state
        .cards
        .chain_sources(card)
        .intersects(&state.player(player).built_cards)
}

/// Check one drafting action against the generator, with an error that
/// says what is wrong.
fn validate_hand_action(state: &GameState, pa: &PlayerAction) -> Result<(), GameError> {
    let player = pa.player;
    let Some(card) = pa.action.card() else {
        return Err(GameError::IllegalAction { player });
    };
    if !state.hands[player as usize].contains(&card) {
        return Err(GameError::CardNotInHand { player, card });
    }
    if is_legal_hand_action(state, player, card, &pa.action) {
        return Ok(());
    }
    let p = state.player(player);
    Err(match &pa.action {
        Action::BuildCard { .. } if has_built_same_name(state, player, card) => {
            GameError::AlreadyBuilt { player, card }
        }
        Action::BuildWonder { stage, .. } if !p.wonder_stages.can_build(*stage) => {
            GameError::WonderComplete { player }
        }
        Action::BuildCard { payment, .. } | Action::BuildWonder { payment, .. }
            if payment.free == FreeReason::Paid =>
        {
            GameError::PaymentInfeasible { player, card }
        }
        Action::BuildCard { .. } | Action::BuildWonder { .. } => {
            GameError::InvalidFreeBuild { player, card }
        }
        _ => GameError::IllegalAction { player },
    })
}

/// Resolve a simultaneous joint action, mutating `state`.
///
/// All actions are validated against the pre-turn state first; if any is
/// invalid the state is left unchanged and an error is returned. Then, in
/// the Armada rulebook's order: every cost is paid, fleets advance, card
/// and stage effects apply, and coin effects resolve last against the
/// post-build state (gains now, losses at the end of the turn).
pub fn resolve_actions(state: &mut GameState, joint: &JointAction) -> Result<(), GameError> {
    // ---- Phase 0: validate every action against the pre-turn state. -------
    // Exactly the seats holding cards act, once each.
    check_seats(state, joint, |state, player| {
        !state.hands[player as usize].is_empty()
    })?;
    for pa in joint {
        validate_hand_action(state, pa)?;
    }

    // Pay and advance fleets before any effect applies, so an effect that
    // takes coins never meets a payment validated against the old treasury.
    for pa in joint {
        let card = pa.action.card().expect("validated: a hand action");
        let hand = &mut state.hands[pa.player as usize];
        if let Some(pos) = hand.iter().position(|c| *c == card) {
            hand.remove(pos);
        }
        if let Action::BuildCard { payment, .. } | Action::BuildWonder { payment, .. } = &pa.action
        {
            apply_payment(state, pa.player, payment);
        }
        let fleet = match &pa.action {
            Action::BuildCard {
                card, naval: true, ..
            } => crate::armada::fleet_of(state.card_def(*card).color),
            Action::BuildWonder { naval: true, .. } => Some(wonder_fleet(state)),
            Action::DiscardForFleet { .. } => Some(FleetColor::Yellow),
            _ => None,
        };
        if let Some(fleet) = fleet {
            crate::armada::advance_fleet(state, pa.player, fleet);
        }
    }

    let mut deferred_coins: Vec<(PlayerId, Vec<Effect>)> = Vec::new();
    let mut participants = Vec::new();
    for pa in joint {
        match &pa.action {
            Action::BuildCard { card, payment, .. } => {
                if payment.free == FreeReason::Wonder && uses_caligula(state, pa.player, *card) {
                    state.player_mut(pa.player).free_black_used = true;
                }
                let deferred = build_card(state, pa.player, *card);
                if payment.free == FreeReason::Chain {
                    let p = state.player_mut(pa.player);
                    p.gain_from_bank(p.coins_per_chain_build);
                }
                deferred_coins.push((pa.player, deferred));
            }
            Action::BuildWonder {
                stage,
                option,
                edifice,
                ..
            } => {
                let deferred = build_wonder_stage(state, pa.player, *stage, *option);
                deferred_coins.push((pa.player, deferred));
                if *edifice {
                    participants.push(pa.player);
                }
            }
            Action::Discard { card } => {
                state.discarded.push(*card);
                let p = state.player_mut(pa.player);
                p.gain_from_bank(DISCARD_COIN_REWARD);
            }
            Action::DiscardForFleet { card } => state.discarded.push(*card),
            Action::BuildBabelTile { card, tile } => {
                // Discard the card (no coin reward) and build the tile.
                state.discarded.push(*card);
                // Remove the tile from the player's hand.
                let p = state.player_mut(pa.player);
                if let Some(pos) = p.babel_tiles.iter().position(|&t| t == *tile) {
                    p.babel_tiles.remove(pos);
                }
                p.babel_tiles_built += 1;
                // Queue the tile for the Babel board (placed after all actions resolve).
                state.active_babel_tiles.push(*tile);
            }
            Action::Choose(_) | Action::Leader(_) => unreachable!("validated: a hand action"),
        }
    }
    let age = state.age;
    crate::edifice::participate(state, &participants, age);

    resolve_deferred(state, &deferred_coins);
    Ok(())
}

/// Resolve the Halikarnassos or Solomon step: each player owing a discard build takes
/// one card from the discard pile and builds it for free.
pub fn resolve_discard_build(state: &mut GameState, joint: &JointAction) -> Result<(), GameError> {
    check_seats(state, joint, |state, player| {
        discard_builder(state) == Some(player)
    })?;
    for pa in joint {
        let Action::BuildCard {
            card,
            payment,
            naval,
        } = &pa.action
        else {
            return Err(GameError::WrongPhase);
        };
        if payment.free != FreeReason::Discard || *naval {
            return Err(GameError::InvalidFreeBuild {
                player: pa.player,
                card: *card,
            });
        }
        if !state.discarded.contains(card) {
            return Err(GameError::CardNotInHand {
                player: pa.player,
                card: *card,
            });
        }
        if state
            .player(pa.player)
            .has_built_name(state.card_def(*card).name)
        {
            return Err(GameError::AlreadyBuilt {
                player: pa.player,
                card: *card,
            });
        }
    }
    let mut deferred_coins = Vec::new();
    for pa in joint {
        let card = pa.action.card().expect("validated: a build");
        // One seat builds per step, so nobody races for the same copy.
        let pos = state.discarded.iter().position(|&c| c == card);
        let pos = pos.expect("validated: card is in the discard pile");
        state.discarded.remove(pos);
        let owed = &mut state.player_mut(pa.player).discard_builds_owed;
        *owed &= *owed - 1;
        deferred_coins.push((pa.player, build_card(state, pa.player, card)));
    }
    resolve_deferred(state, &deferred_coins);
    Ok(())
}

/// Resolve one round of decisions: every seat with a pending decision
/// answers its first one.
pub fn resolve_choices(state: &mut GameState, joint: &JointAction) -> Result<(), GameError> {
    check_seats(state, joint, |state, player| {
        !state.player(player).decisions.is_empty()
    })?;
    for pa in joint {
        let mut legal = Vec::new();
        pick_actions(state, pa.player, &mut legal);
        if !legal.contains(&pa.action) {
            return Err(GameError::IllegalAction { player: pa.player });
        }
    }
    for pa in joint {
        let Action::Choose(pick) = pa.action else {
            unreachable!("validated: a pick");
        };
        let decision = state.player_mut(pa.player).decisions.remove(0);
        apply_pick(state, pa.player, decision, pick);
    }
    Ok(())
}

/// Carry out `pick`, a validated answer to `decision`.
fn apply_pick(state: &mut GameState, player: PlayerId, decision: Decision, pick: Pick) {
    match (decision, pick) {
        (Decision::Fleets(_), Pick::Fleets(mask)) => {
            for fleet in FleetColor::ALL {
                if mask & 1 << fleet.index() != 0 {
                    crate::armada::advance_fleet(state, player, fleet);
                }
            }
        }
        (Decision::Island(offer), Pick::Island(island)) => {
            crate::armada::keep_island(state, player, &offer, island);
        }
        (Decision::PawnAge, Pick::Age(age)) => crate::edifice::gain_pawn(state, player, age),
        (Decision::RemoveCard(_), Pick::Card(card)) => {
            crate::apply::remove_card(state, player, card)
        }
        (Decision::LoseVictoryTokens(_), Pick::Tokens(tokens)) => {
            let p = state.player_mut(player);
            for age in 0..3 {
                p.victory_tokens[age] -= tokens[age];
            }
        }
        (decision, pick) => unreachable!("validated: {pick:?} answers {decision:?}"),
    }
}

/// Check that `joint` holds one action for every seat where `must_act` holds
/// and none for any other seat.
fn check_seats(
    state: &GameState,
    joint: &JointAction,
    must_act: impl Fn(&GameState, PlayerId) -> bool,
) -> Result<(), GameError> {
    let mut acted = [false; 8];
    for pa in joint {
        let seat = pa.player as usize;
        if seat >= state.num_players() || !must_act(state, pa.player) {
            return Err(GameError::IllegalAction { player: pa.player });
        }
        if acted[seat] {
            return Err(GameError::DuplicateAction { player: pa.player });
        }
        acted[seat] = true;
    }
    for player in 0..state.num_players() as PlayerId {
        if !acted[player as usize] && must_act(state, player) {
            return Err(GameError::MissingAction { player });
        }
    }
    Ok(())
}

/// Build `player`'s wonder stage `stage` (already paid for) and apply the
/// immediate effects of its `option`. Returns the effects deferred to the
/// coin phase.
fn build_wonder_stage(
    state: &mut GameState,
    player: PlayerId,
    stage: StageIndex,
    option: u8,
) -> Vec<Effect> {
    let wonders = std::sync::Arc::clone(&state.wonders);
    let stage_effects = wonders
        .get(state.player(player).wonder)
        .stage_effects(stage as usize, option);
    let mut deferred = Vec::new();
    for eff in stage_effects {
        if let Some(deferred_eff) = apply_immediate(state, player, eff) {
            deferred.push(deferred_eff);
        }
    }
    let p = state.player_mut(player);
    p.wonder_stages.build(stage, option);
    // Octavia: 2 coins, and every other player loses 1.
    if p.wonder_stage_coins {
        p.gain_from_bank(2);
        deferred.push(Effect::MonetaryLoss(1));
    }
    // Lost Island: every stage advances a fleet of choice for free.
    if p.armada.wonder_any_fleet {
        p.decisions.push(Decision::Fleets(1));
    }
    deferred
}

/// Give `player` a city of `cards` and the first `stages` of its wonder, as if
/// built but unpaid; `second_mask` marks the stages whose second effect was
/// taken ([`crate::wonders::StageState::second_mask`]). Coins and anything owed are the caller's to set: this
/// rebuilds a table seen as it stands, it is not a move.
pub fn place_without_cost(
    state: &mut GameState,
    player: PlayerId,
    cards: &[CardId],
    stages: u8,
    second_mask: u8,
) {
    for &card in cards {
        build_card(state, player, card);
    }
    for stage in 0..stages {
        build_wonder_stage(state, player, stage, second_mask >> stage & 1);
    }
}

/// Put `card` into `player`'s city and apply its immediate effects. Returns
/// the effects deferred to the coin phase.
fn build_card(state: &mut GameState, player: PlayerId, card: CardId) -> Vec<Effect> {
    // Borrow the definition from a registry handle so effects can mutate the
    // state without cloning them.
    let cards = std::sync::Arc::clone(&state.cards);
    let def = cards.get(card);
    let mut deferred = Vec::new();
    for eff in &def.effects {
        if let Some(deferred_eff) = apply_immediate(state, player, eff) {
            deferred.push(deferred_eff);
        }
    }
    let p = state.player_mut(player);
    // Neighbours may buy only what Brown and Grey cards (and the starting
    // resource) produce.
    if matches!(def.color, CardColor::Brown | CardColor::Grey) {
        for eff in &def.effects {
            match eff {
                Effect::Produce(r) => p.trade_production.add_fixed(*r, 1),
                Effect::ProduceChoice(choice) => p.trade_production.add_choice(choice.clone()),
                other => panic!("{other:?} on a Brown or Grey card"),
            }
        }
    }
    p.built_cards.insert(card);
    p.built_names.push(def.name);
    p.built_card_this_age = true;
    match def.color {
        CardColor::Yellow => p.gain_from_bank(p.coins_per_yellow),
        CardColor::Black => p.gain_from_bank(p.coins_per_black),
        _ => {}
    }
    // Babel expansion: Great Project participation.
    try_great_project_participate(state, player, def.color);
    deferred
}

/// Pay `plan`: purchases go to the neighbours (and, for Emporium purchases,
/// the seats two away, 1 coin each); the rest goes to the bank. Free plans
/// cost nothing unless they carry a naval construction.
pub(crate) fn apply_payment(state: &mut GameState, player: PlayerId, plan: &PaymentPlan) {
    let sum = |counts: &[u8; 7]| counts.iter().map(|&c| u16::from(c)).sum::<u16>();
    let p = state.player_mut(player);
    assert!(p.coins >= plan.coins, "validated: the plan is affordable");
    p.coins -= plan.coins;
    let payees = [
        (state.left(player), plan.coins_left),
        (state.right(player), plan.coins_right),
        (
            crate::armada::far_seat(state, player, crate::types::ExtendedDirection::LeftLeft),
            sum(&plan.far_left),
        ),
        (
            crate::armada::far_seat(state, player, crate::types::ExtendedDirection::RightRight),
            sum(&plan.far_right),
        ),
    ];
    for (seat, coins) in payees {
        if coins > 0 {
            let payee = state.player_mut(seat);
            payee.coins = payee.coins.saturating_add(coins);
        }
    }
    let p = state.player_mut(player);
    if p.trade_refund {
        // The card says neighbours; BGA also counts the bank (Bilkis).
        let paid = [plan.coins_left > 0, plan.coins_right > 0, plan.bank > 0];
        let sellers = paid.into_iter().map(u16::from).sum();
        p.gain_from_bank(sellers);
    }
}

/// Babel expansion: attempt Great Project participation when `player` builds a
/// card of `color`. Auto-participates (simplified: no player choice) if the
/// Great Project for the current age matches `color`, tokens remain, the player
/// hasn't participated this turn, and the participation cost is affordable.
fn try_great_project_participate(
    state: &mut GameState,
    player: PlayerId,
    color: crate::types::CardColor,
) {
    if !state.config.expansions.babel {
        return;
    }
    let age_idx = state.age.index();
    let gp_id = match state.great_project_cards[age_idx] {
        Some(id) => id,
        None => return,
    };
    // Extract all needed data from the Great Project definition to avoid
    // holding an immutable borrow across the mutable state updates.
    let (gp_color, gp_cost, gp_reward) = {
        let gp = state.great_projects.get(gp_id);
        (gp.color, gp.participation_cost.clone(), gp.reward.clone())
    };
    if gp_color != color {
        return;
    }
    if state.player(player).great_project_participated {
        return;
    }
    if state.great_project_tokens_remaining[age_idx] == 0 {
        return;
    }
    // Simplified: auto-participate if the coin portion of the participation
    // cost is affordable. Resource costs are checked against fixed production.
    let p = state.player(player);
    if p.coins < gp_cost.coins {
        return;
    }
    // Check fixed production covers the resource cost (simplified — no
    // neighbor purchases for participation).
    for (i, &need) in gp_cost.resources.iter().enumerate() {
        if p.production.fixed[i] < need {
            return;
        }
    }
    // Participate: deduct coins, take a token.
    let coin_cost = gp_cost.coins;
    state.player_mut(player).coins -= coin_cost;
    state.player_mut(player).great_project_participated = true;
    state.player_mut(player).great_project_tokens += 1;
    state.great_project_tokens_remaining[age_idx] -= 1;

    // If this was the last token, the project succeeds: grant rewards to all
    // participants immediately.
    if state.great_project_tokens_remaining[age_idx] == 0 {
        for p in 0..state.num_players() {
            let pid = p as PlayerId;
            let tokens = state.player(pid).great_project_tokens;
            for _ in 0..tokens {
                for eff in &gp_reward {
                    apply_immediate(state, pid, eff);
                }
            }
        }
    }
}

/// A compact mask over an action list, for ML consumption (Phase 10).
pub type ActionMask = Vec<bool>;

/// Build a mask of which entries in `actions` are legal for `player`.
pub fn action_mask(state: &GameState, player: PlayerId, actions: &[Action]) -> ActionMask {
    let legal = legal_actions(state, player);
    actions.iter().map(|a| legal.contains(a)).collect()
}

// ──────────────────────────────────────────────────────────────────────────
//  Leader recruitment (Phase 17 — Leaders expansion)
// ──────────────────────────────────────────────────────────────────────────

/// An action in a leader phase ([`GamePhase::is_leader_phase`]).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum LeaderRecruitAction {
    /// Draft: keep this leader from the passed hand.
    Keep { leader: LeaderId },
    /// Recruitment or Roma's power: pay the leader's cost and put it in play.
    Recruit { leader: LeaderId },
    /// Recruitment: sell the leader for 3 coins.
    Discard { leader: LeaderId },
    /// Recruitment: use the leader to build the next wonder stage, with the
    /// same options as a card ([`Action::BuildWonder`]).
    BuildWonderWithLeader {
        leader: LeaderId,
        stage: StageIndex,
        option: u8,
        payment: PaymentPlan,
        naval: bool,
        edifice: bool,
    },
    /// Abu Simbel's power: entomb this recruited leader.
    Entomb { leader: LeaderId },
}

impl LeaderRecruitAction {
    /// The leader this plays.
    pub fn leader(&self) -> LeaderId {
        match self {
            LeaderRecruitAction::Keep { leader }
            | LeaderRecruitAction::Recruit { leader }
            | LeaderRecruitAction::Discard { leader }
            | LeaderRecruitAction::BuildWonderWithLeader { leader, .. }
            | LeaderRecruitAction::Entomb { leader } => *leader,
        }
    }
}

/// A player paired with their chosen leader action.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct LeaderPlayerAction {
    pub player: PlayerId,
    pub action: LeaderRecruitAction,
}

/// One leader action per acting player, resolved simultaneously.
pub type LeaderJointAction = Vec<LeaderPlayerAction>;

/// The Age a leader cost is priced in: the coming Age during recruitment,
/// otherwise the current one.
pub fn leader_age(state: &GameState) -> crate::types::Age {
    match state.phase {
        GamePhase::LeaderRecruitment { age } => age,
        _ => state.age,
    }
}

/// Coins `player` pays to recruit `leader` now, after Maecenas, Roma Day
/// and Roma Night.
pub fn leader_cost(state: &GameState, player: PlayerId, leader: LeaderId) -> u16 {
    let p = state.player(player);
    if p.free_leader_recruitment {
        return 0;
    }
    let printed = state.leader_def(leader).cost.coins(leader_age(state));
    printed.saturating_sub(p.leader_discount)
}

/// Every legal leader action for `player` in the current leader phase. An
/// empty list means the player sits this step out.
pub fn leader_legal_actions(state: &GameState, player: PlayerId) -> Vec<LeaderRecruitAction> {
    let p = state.player(player);
    let mut out = Vec::new();
    match state.phase {
        GamePhase::LeaderDraft { .. } => {
            out.extend(
                p.leader_draft
                    .iter()
                    .map(|&leader| LeaderRecruitAction::Keep { leader }),
            );
        }
        GamePhase::LeaderRecruitment { .. } => recruitment_actions(state, player, &mut out),
        GamePhase::LeaderPower { .. } => {
            if p.entombs_pending > 0 {
                out.extend(
                    p.recruited_leaders
                        .iter()
                        .map(|&leader| LeaderRecruitAction::Entomb { leader }),
                );
            } else if p.leader_recruits_pending > 0 {
                out.extend(affordable_recruits(state, player));
            }
        }
        _ => {}
    }
    out
}

/// Recruitment before an Age: recruit, sell or build a stage with each
/// leader in hand.
fn recruitment_actions(state: &GameState, player: PlayerId, out: &mut Vec<LeaderRecruitAction>) {
    let p = state.player(player);
    let mut stages = Vec::new();
    let payments = PaymentContext::new(state, player);
    stage_options(state, player, &payments, &mut Vec::new(), &mut stages);
    out.extend(affordable_recruits(state, player));
    for &leader in &p.leader_hand {
        out.push(LeaderRecruitAction::Discard { leader });
        out.extend(
            stages
                .iter()
                .map(|s| LeaderRecruitAction::BuildWonderWithLeader {
                    leader,
                    stage: s.stage,
                    option: s.option,
                    payment: s.payment,
                    naval: s.naval,
                    edifice: s.edifice,
                }),
        );
    }
}

fn affordable_recruits(
    state: &GameState,
    player: PlayerId,
) -> impl Iterator<Item = LeaderRecruitAction> + '_ {
    let p = state.player(player);
    p.leader_hand
        .iter()
        .filter(move |&&leader| leader_cost(state, player, leader) <= p.coins)
        .map(|&leader| LeaderRecruitAction::Recruit { leader })
}

/// Resolve one step of a leader phase: validate every action against the
/// legal list, then apply them in seat order. Wonder stages built with a
/// leader resolve like card-turn stages, coin effects last.
pub fn resolve_leader_actions(
    state: &mut GameState,
    joint: &LeaderJointAction,
) -> Result<(), GameError> {
    let mut acted = [false; 8];
    for pa in joint {
        let seat = pa.player as usize;
        if seat >= state.num_players() {
            return Err(GameError::IllegalAction { player: pa.player });
        }
        if acted[seat] {
            return Err(GameError::DuplicateAction { player: pa.player });
        }
        acted[seat] = true;
        if !leader_legal_actions(state, pa.player).contains(&pa.action) {
            return Err(GameError::IllegalAction { player: pa.player });
        }
    }
    for player in 0..state.num_players() as PlayerId {
        if !acted[player as usize] && !leader_legal_actions(state, player).is_empty() {
            return Err(GameError::MissingAction { player });
        }
    }

    // Pay (and advance fleets) first, so an effect that takes coins from
    // other players (Arsinoe, Octavia) never meets a payment validated against the old treasury.
    let power = matches!(state.phase, GamePhase::LeaderPower { .. });
    let age = leader_age(state);
    for pa in joint {
        let p = state.player_mut(pa.player);
        match &pa.action {
            LeaderRecruitAction::Keep { leader } => {
                remove_leader(&mut p.leader_draft, *leader);
                p.leader_hand.push(*leader);
            }
            LeaderRecruitAction::Recruit { leader } => {
                remove_leader(&mut p.leader_hand, *leader);
                if power {
                    p.leader_recruits_pending -= 1;
                }
                // The cost depends only on the leader and board powers.
                let cost = leader_cost(state, pa.player, *leader);
                state.player_mut(pa.player).coins -= cost;
            }
            LeaderRecruitAction::Discard { leader } => {
                remove_leader(&mut p.leader_hand, *leader);
                p.gain_from_bank(DISCARD_COIN_REWARD);
            }
            LeaderRecruitAction::BuildWonderWithLeader {
                leader,
                payment,
                naval,
                ..
            } => {
                remove_leader(&mut p.leader_hand, *leader);
                apply_payment(state, pa.player, payment);
                if *naval {
                    crate::armada::advance_fleet(state, pa.player, wonder_fleet(state));
                }
            }
            LeaderRecruitAction::Entomb { leader } => {
                remove_leader(&mut p.recruited_leaders, *leader);
                p.entombed_leaders.push(*leader);
                p.entombs_pending -= 1;
            }
        }
    }

    let leaders = std::sync::Arc::clone(&state.leaders);
    let mut deferred_coins = Vec::new();
    let mut participants = Vec::new();
    for pa in joint {
        let player = pa.player;
        match &pa.action {
            LeaderRecruitAction::Recruit { leader } => {
                apply_leader_effect(state, player, &leaders.get(*leader).effect, *leader);
                state.player_mut(player).recruited_leaders.push(*leader);
            }
            LeaderRecruitAction::BuildWonderWithLeader {
                stage,
                option,
                edifice,
                ..
            } => {
                let deferred = build_wonder_stage(state, player, *stage, *option);
                deferred_coins.push((player, deferred));
                if *edifice {
                    participants.push(player);
                }
            }
            LeaderRecruitAction::Entomb { leader } => {
                remove_leader_effect(state, player, &leaders.get(*leader).effect);
            }
            LeaderRecruitAction::Keep { .. } | LeaderRecruitAction::Discard { .. } => {}
        }
    }
    crate::edifice::participate(state, &participants, age);
    resolve_deferred(state, &deferred_coins);
    Ok(())
}

fn remove_leader(leaders: &mut Vec<LeaderId>, leader: LeaderId) {
    let pos = leaders.iter().position(|&l| l == leader);
    leaders.remove(pos.expect("validated: the leader is held"));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(card: u32, coins: u16, coins_left: u16) -> Action {
        Action::BuildCard {
            card: CardId(card),
            payment: PaymentPlan {
                coins,
                coins_left,
                coins_right: coins - coins_left,
                ..PaymentPlan::free()
            },
            naval: false,
        }
    }

    /// The rule written plainly: per play, the first listed action of the
    /// lowest rank, kept in list order.
    fn canonical_reference(left_ahead: bool, actions: &[Action]) -> Vec<Action> {
        let rank = |action: &Action| {
            payment_of(action).map_or((0, std::cmp::Reverse(0)), |plan| {
                let to_leader = if left_ahead {
                    plan.coins_left
                } else {
                    plan.coins_right
                };
                (plan.coins, std::cmp::Reverse(to_leader))
            })
        };
        let kept: Vec<usize> = (0..actions.len())
            .filter(|&index| {
                actions.iter().enumerate().all(|(other, action)| {
                    !same_play(action, &actions[index])
                        || rank(&actions[index]) < rank(action)
                        || (rank(&actions[index]) == rank(action) && index <= other)
                })
            })
            .collect();
        kept.iter().map(|&index| actions[index].clone()).collect()
    }

    #[test]
    fn canonical_payments_keeps_the_cheapest_variant_of_each_play_in_order() {
        // Card 1's cheaper variant comes later and its copy is listed apart;
        // card 2 ties on coins and the left neighbour, when ahead, gets more.
        let actions = vec![
            build(1, 3, 0),
            build(1, 2, 2),
            Action::Discard { card: CardId(1) },
            build(2, 2, 0),
            build(2, 2, 2),
            build(1, 2, 1),
            Action::Discard { card: CardId(1) },
        ];
        for left_ahead in [true, false] {
            let mut canonical = actions.clone();
            canonical_payments_given(left_ahead, &mut canonical);
            assert_eq!(canonical, canonical_reference(left_ahead, &actions));
        }
        let mut canonical = actions.clone();
        canonical_payments_given(true, &mut canonical);
        assert_eq!(
            canonical,
            vec![
                build(1, 2, 2),
                Action::Discard { card: CardId(1) },
                build(2, 2, 2)
            ]
        );
    }

    #[test]
    fn canonical_payments_handles_more_plays_than_fit_on_the_stack() {
        // Two variants per play, the cheaper second, over the stack's limit.
        let plays = PLAYS_ON_STACK as u32 + 9;
        let actions: Vec<Action> = (0..plays)
            .flat_map(|card| [build(card, 4, 0), build(card, 1, 0)])
            .chain([build(0, 0, 0)])
            .collect();
        let mut canonical = actions.clone();
        canonical_payments_given(true, &mut canonical);
        assert_eq!(canonical.len(), plays as usize);
        assert_eq!(canonical, canonical_reference(true, &actions));
    }
}
