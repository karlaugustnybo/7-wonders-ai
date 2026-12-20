//! Frozen copy of the legal-action generator before the speedup, kept
//! only so a differential test can compare the two over many states.
//! Do not change it.

mod payment;

use crate::actions::{Action, LeaderRecruitAction, Pick, leader_age, leader_cost};
use crate::armada::FLEET_TOP;
use crate::payment::{PaymentPlan, Purchase};
use crate::resources::Cost;
use crate::state::{Decision, GamePhase, GameState};
use crate::types::{Age, CardCategory, CardColor, CardId, FleetColor, PlayerId, StageIndex};
use payment::PaymentContext;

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

/// One way to build a Wonder stage, whichever card is buried.
#[derive(Clone, Copy)]
struct StageOption {
    stage: StageIndex,
    payment: PaymentPlan,
    naval: bool,
    edifice: bool,
}

/// Drafting turn: every way to play each card in the hand.
fn hand_actions(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    let p = state.player(player);
    let hand = &state.hands[player as usize];
    let payments = PaymentContext::new(state, player);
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
        if !p.has_built_name(state.card_def(card).name) {
            build_actions(state, player, card, &payments, &mut pool, out);
        }

        // Build wonder stage — always allowed (burying a duplicate is legal),
        // provided the wonder is not complete.
        out.extend(stages.iter().map(|s| Action::BuildWonder {
            card,
            stage: s.stage,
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

thread_local! {
    static PLAN_POOL: std::cell::Cell<Vec<PaymentPlan>> = const { std::cell::Cell::new(Vec::new()) };
    static STAGE_POOL: std::cell::Cell<Vec<StageOption>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Whether selling a card may advance the Yellow fleet instead of paying.
fn sells_for_fleet(state: &GameState, player: PlayerId) -> bool {
    state.config.expansions.armada
        && state.player(player).armada.fleet(FleetColor::Yellow) < FLEET_TOP
}

/// Every way `player` can build `card`: free (a chain, else a Wonder or
/// Leader power) or paid, each with or without a naval construction.
fn build_actions(
    state: &GameState,
    player: PlayerId,
    card: CardId,
    payments: &PaymentContext,
    pool: &mut Vec<PaymentPlan>,
    out: &mut Vec<Action>,
) {
    let p = state.player(player);
    let def = state.card_def(card);
    let naval = naval_cost(state, player, def.color);
    if let Some(free) = free_plan(state, player, card) {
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
/// Leader power.
fn free_plan(state: &GameState, player: PlayerId, card: CardId) -> Option<PaymentPlan> {
    if is_chainable_from(state, player, card) {
        Some(PaymentPlan::free())
    } else if !state.card_def(card).cost.is_free() && is_wonder_free(state, player, card) {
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
/// and an Edifice participation.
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
                out.extend(pool.iter().map(|&payment| StageOption {
                    stage,
                    payment,
                    naval: with_naval,
                    edifice: with_edifice,
                }));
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
fn discard_builder(state: &GameState) -> Option<PlayerId> {
    (0..state.num_players() as PlayerId)
        .filter(|&p| state.player(p).discard_builds_owed != 0)
        .min_by_key(|&p| (state.player(p).discard_builds_owed.trailing_zeros(), p))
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
        Decision::OneOf(options) => {
            out.extend((0..options.len() as u8).map(|i| Action::Choose(Pick::Option(i))));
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

/// Whether a Wonder or Leader power makes `card` free for `player` this
/// turn: Olympia's powers, Ramses (Purple cards) or Caligula (one Black
/// card per Age).
fn is_wonder_free(state: &GameState, player: PlayerId, card: CardId) -> bool {
    let purple = state.card_def(card).color == CardColor::Purple;
    let ramses = purple && state.player(player).free_purple_cards;
    ramses || uses_caligula(state, player, card) || is_olympia_free(state, player, card)
}

/// Whether a free build of `card` spends Caligula's once-per-Age power:
/// it is Black, the power is unused, and no Olympia power covers it.
fn uses_caligula(state: &GameState, player: PlayerId, card: CardId) -> bool {
    let p = state.player(player);
    p.free_black_per_age
        && !p.free_black_used
        && state.card_def(card).color == CardColor::Black
        && !is_olympia_free(state, player, card)
}

/// Whether an Olympia power makes `card` free for `player` this turn.
fn is_olympia_free(state: &GameState, player: PlayerId, card: CardId) -> bool {
    let p = state.player(player);
    if p.free_first_of_age && !p.built_card_this_age {
        return true;
    }
    if p.free_last_of_age && state.turn == crate::rules::turns_for_age(&state.config) {
        return true;
    }
    if p.free_first_of_color {
        let color = state.card_def(card).color;
        return !p
            .built_cards
            .iter()
            .any(|id| state.card_def(id).color == color);
    }
    false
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

/// Whether `player` may build `card` for free via chaining: either one of the
/// player's built cards lists its name in `chains_to`, or its `chains_from`
/// names a card the player has built.
fn is_chainable_from(state: &GameState, player: PlayerId, card: CardId) -> bool {
    state
        .cards
        .chain_sources(card)
        .intersects(&state.player(player).built_cards)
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
