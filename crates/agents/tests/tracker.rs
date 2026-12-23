//! The tracker rebuilds engine games from one seat's log: at every step the
//! rebuilt world must look the same to that seat as the real one.

use agents::snapshot::{
    self, EdificeSeat, EdificeStep, Edifices, LeaderStep, Leaders, Seat, Snapshot,
};
use agents::tracker::{
    LeaderPlay, LeaderPlayKind, Log, Play, PlayKind, Step, open_last_card, track, track_before,
};
use agents::{Agent, HeuristicAgent};
use content::BaseContent;
use engine::actions::{
    Action, LeaderPlayerAction, LeaderRecruitAction, Pick, PlayerAction, decisions_into,
    leader_legal_actions, legal_actions,
};
use engine::rules::{
    LEADERS_STARTING_COINS, advance, advance_leader_recruitment, decline_discard_build, setup,
    setup_with_leaders,
};
use engine::schema_v3::{action_tensors_v3, observation_tensor_v3};
use engine::scoring::score_breakdown;
use engine::state::{GameConfig, GamePhase, GameState, WonderSidePolicy};
use engine::types::{Age, CardId, ExpansionSet, LeaderId, PlayerId, Seed};
use engine::wonders::WonderSide;

/// A base game, with Carthage among the boards dealt.
fn new_game(players: u8, sides: WonderSidePolicy, seed: u64) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(players);
    config.wonder_sides = sides;
    config.expansions.additional_wonders = true;
    setup(
        config,
        content.cards.clone(),
        content.wonders.clone(),
        Seed(seed),
    )
    .unwrap()
}

/// A Leaders game on the given boards, clockwise from seat 0. Odd seeds
/// shuffle in the Expert leaders.
fn new_leaders_game(boards: &[(&str, WonderSide)], seed: u64) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(boards.len() as u8);
    config.expansions = ExpansionSet {
        expert_leaders: seed % 2 == 1,
        ..ExpansionSet::LEADERS
    };
    config.starting_coins = LEADERS_STARTING_COINS;
    let ids = boards
        .iter()
        .map(|&(name, side)| content.wonders.find(name, side).expect("board exists"))
        .collect();
    config.forced_wonders = Some(ids);
    setup_with_leaders(
        config,
        content.cards,
        content.wonders,
        content.leaders,
        content.edifice,
        content.babel,
        content.great_projects,
        Seed(seed),
    )
    .unwrap()
}

/// An Edifice game on the given boards, with Leaders or without.
fn new_edifice_game(boards: &[(&str, WonderSide)], leaders: bool, seed: u64) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(boards.len() as u8);
    config.expansions.edifice = true;
    if leaders {
        config.expansions.leaders = true;
        config.starting_coins = LEADERS_STARTING_COINS;
    }
    let ids = boards
        .iter()
        .map(|&(name, side)| content.wonders.find(name, side).expect("board exists"))
        .collect();
    config.forced_wonders = Some(ids);
    setup_with_leaders(
        config,
        content.cards,
        content.wonders,
        content.leaders,
        content.edifice,
        content.babel,
        content.great_projects,
        Seed(seed),
    )
    .unwrap()
}

/// The Edifices on `state`'s table, as a log names them.
fn edifices_of(state: &GameState) -> Option<[u8; 3]> {
    let laid = state.edifice_cards;
    laid[0].map(|_| laid.map(|id| id.expect("an Edifice for every Age")))
}

fn rebuild(state: &GameState, log: &Log, context: &str) -> GameState {
    track(
        log,
        state.cards.clone(),
        state.wonders.clone(),
        state.leaders.clone(),
        state.edifice.clone(),
    )
    .unwrap_or_else(|error| panic!("{context}: log step {}: {}", error.step, error.message))
}

/// What `viewer` logs of one joint action. `drawn` is filled in once the
/// turn is played.
fn log_turn(state: &GameState, viewer: PlayerId, joint: &[PlayerAction]) -> Step {
    let plays = joint
        .iter()
        .map(|chosen| log_play(chosen, viewer))
        .collect();
    let hand = state.hands[viewer as usize].clone();
    Step::Turn {
        hand: (!hand.is_empty()).then_some(hand),
        plays,
        drawn: Vec::new(),
    }
}

/// What `viewer` logs of one leader step, before it is played.
fn log_leader_step(state: &GameState, viewer: PlayerId, joint: &[LeaderPlayerAction]) -> Step {
    let me = &state.players[viewer as usize];
    if let GamePhase::LeaderDraft { .. } = state.phase {
        let keep = joint
            .iter()
            .find_map(|chosen| match chosen.action {
                LeaderRecruitAction::Keep { leader } if chosen.player == viewer => Some(leader),
                _ => None,
            })
            .expect("the viewer keeps a leader each draft round");
        return Step::Draft {
            hand: me.leader_draft.clone(),
            keep: Some(keep),
        };
    }
    let plays = joint
        .iter()
        .map(|chosen| log_leader_play(chosen, viewer))
        .collect();
    match &state.phase {
        GamePhase::LeaderRecruitment { .. } => Step::Recruit {
            hand: me.leader_hand.clone(),
            plays,
            drawn: Vec::new(),
        },
        GamePhase::LeaderPower { .. } => Step::LeaderPower { plays },
        other => panic!("not a leader phase: {other:?}"),
    }
}

fn log_leader_play(chosen: &LeaderPlayerAction, viewer: PlayerId) -> LeaderPlay {
    let seen = chosen.player == viewer;
    let (kind, leader, payment) = match &chosen.action {
        LeaderRecruitAction::Recruit { leader } => (LeaderPlayKind::Recruit, Some(*leader), None),
        LeaderRecruitAction::Entomb { leader } => (LeaderPlayKind::Entomb, Some(*leader), None),
        LeaderRecruitAction::Discard { leader } => {
            (LeaderPlayKind::Discard, seen.then_some(*leader), None)
        }
        LeaderRecruitAction::BuildWonderWithLeader {
            leader,
            option,
            payment,
            edifice,
            ..
        } => (
            LeaderPlayKind::Wonder {
                option: *option,
                joins: *edifice,
            },
            seen.then_some(*leader),
            Some(payment),
        ),
        other => panic!("not a recruitment play: {other:?}"),
    };
    LeaderPlay {
        seat: chosen.player,
        kind,
        leader,
        coins_left: payment.map_or(0, |p| p.coins_left),
        coins_right: payment.map_or(0, |p| p.coins_right),
    }
}

/// Record on `step` the leaders the viewer drew while it was played.
fn note_draws(step: &mut Step, before: &[LeaderId], after: &[LeaderId]) {
    let new: Vec<LeaderId> = after
        .iter()
        .filter(|leader| !before.contains(leader))
        .copied()
        .collect();
    match step {
        Step::Turn { drawn, .. } | Step::Recruit { drawn, .. } => *drawn = new,
        // A draft round adds the kept leader.
        Step::Draft { .. } => {}
        _ => assert!(new.is_empty(), "the viewer drew leaders on {step:?}"),
    }
}

fn card_of(action: &Action) -> CardId {
    match action {
        Action::BuildCard { card, .. }
        | Action::BuildWonder { card, .. }
        | Action::Discard { card } => *card,
        other => panic!("not a base-game play: {other:?}"),
    }
}

fn log_play(chosen: &PlayerAction, viewer: PlayerId) -> Play {
    let seen = chosen.player == viewer;
    let (kind, card, payment) = match &chosen.action {
        Action::BuildCard { card, payment, .. } => (PlayKind::Build, Some(*card), Some(payment)),
        Action::BuildWonder {
            card,
            option,
            payment,
            edifice,
            ..
        } => (
            PlayKind::Wonder {
                option: *option,
                joins: *edifice,
            },
            seen.then_some(*card),
            Some(payment),
        ),
        Action::Discard { card } => (PlayKind::Discard, seen.then_some(*card), None),
        other => panic!("not a base-game play: {other:?}"),
    };
    Play {
        seat: chosen.player,
        kind,
        card,
        coins_left: payment.map_or(0, |p| p.coins_left),
        coins_right: payment.map_or(0, |p| p.coins_right),
        wonder_free: payment.is_some_and(|p| p.free == engine::payment::FreeReason::Wonder),
    }
}

/// Everything public about every seat, plus what the viewer alone sees
/// when it is to play: between its turns it may hold a hand not yet logged.
fn assert_same_view(
    real: &GameState,
    rebuilt: &GameState,
    viewer: Option<PlayerId>,
    context: &str,
) {
    assert_eq!(real.phase, rebuilt.phase, "{context}: phase");
    for seat in 0..real.num_players() {
        assert_same_seat(real, rebuilt, seat, &format!("{context}: seat {seat}"));
    }
    assert_eq!(
        real.discarded.len(),
        rebuilt.discarded.len(),
        "{context}: discard pile"
    );
    assert_eq!(
        real.leader_box.len(),
        rebuilt.leader_box.len(),
        "{context}: leader box"
    );
    let Some(viewer) = viewer else { return };
    if real.phase.is_leader_phase() {
        assert_same_leader_choices(real, rebuilt, viewer, context);
    } else {
        assert_same_card_choices(real, rebuilt, viewer, context);
    }
}

fn assert_same_seat(real: &GameState, rebuilt: &GameState, seat: usize, context: &str) {
    let (a, b) = (&real.players[seat], &rebuilt.players[seat]);
    assert_eq!(a.coins, b.coins, "{context} coins");
    assert_eq!(a.built_cards, b.built_cards, "{context} cards");
    assert_eq!(a.wonder_stages, b.wonder_stages, "{context} stages");
    assert_eq!(a.edifice, b.edifice, "{context} Edifice pawns and debts");
    assert_eq!(a.decisions, b.decisions, "{context} choices owed");
    assert_eq!(a.victory_tokens, b.victory_tokens, "{context} victories");
    let points = |state: &GameState| score_breakdown(state, seat as PlayerId).total();
    assert_eq!(points(real), points(rebuilt), "{context} points");
    assert_eq!(
        real.hands[seat].len(),
        rebuilt.hands[seat].len(),
        "{context} hand size"
    );
    assert_eq!(
        a.recruited_leaders, b.recruited_leaders,
        "{context} recruited leaders"
    );
    assert_eq!(
        a.entombed_leaders, b.entombed_leaders,
        "{context} entombed leaders"
    );
    assert_eq!(
        a.leader_hand.len(),
        b.leader_hand.len(),
        "{context} leaders in hand"
    );
    assert_eq!(
        a.leader_draft.len(),
        b.leader_draft.len(),
        "{context} draft hand size"
    );
    assert_eq!(
        a.leader_recruits_pending, b.leader_recruits_pending,
        "{context} pending recruits"
    );
}

fn sorted_cards(cards: &[CardId]) -> Vec<u32> {
    let mut ids: Vec<u32> = cards.iter().map(|card| card.0).collect();
    ids.sort_unstable();
    ids
}

fn sorted_names<'a>(names: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut names: Vec<&str> = names.collect();
    names.sort();
    names
}

fn assert_same_card_choices(
    real: &GameState,
    rebuilt: &GameState,
    viewer: PlayerId,
    context: &str,
) {
    let mut rebuilt = rebuilt.clone();
    if matches!(real.phase, GamePhase::DiscardBuild { .. }) {
        // The hand passed on this turn is not seen until the pile is built from.
        rebuilt.hands[viewer as usize].clone_from(&real.hands[viewer as usize]);
    }
    let rebuilt = &rebuilt;
    let names = |state: &GameState| {
        sorted_names(
            state.hands[viewer as usize]
                .iter()
                .map(|c| state.card_def(*c).name),
        )
    };
    assert_eq!(names(real), names(rebuilt), "{context}: viewer hand");
    assert_eq!(
        observation_tensor_v3(real, viewer),
        observation_tensor_v3(rebuilt, viewer),
        "{context}: viewer observation"
    );
    let actions = |state: &GameState| {
        let legal = legal_actions(state, viewer);
        if legal.is_empty() {
            return Vec::new();
        }
        let (features, ids) = action_tensors_v3(state, viewer, &legal);
        let mut rows: Vec<String> = features
            .chunks(features.len() / legal.len().max(1))
            .zip(ids)
            .map(|(row, id)| format!("{id} {row:?}"))
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(actions(real), actions(rebuilt), "{context}: viewer actions");
}

fn assert_same_leader_choices(
    real: &GameState,
    rebuilt: &GameState,
    viewer: PlayerId,
    context: &str,
) {
    let seat = viewer as usize;
    let names = |state: &GameState, leaders: &[LeaderId]| {
        sorted_names(leaders.iter().map(|l| state.leader_def(*l).name))
    };
    assert_eq!(
        names(real, &real.players[seat].leader_hand),
        names(rebuilt, &rebuilt.players[seat].leader_hand),
        "{context}: viewer leaders"
    );
    assert_eq!(
        names(real, &real.players[seat].leader_draft),
        names(rebuilt, &rebuilt.players[seat].leader_draft),
        "{context}: viewer draft hand"
    );
    let actions = |state: &GameState| {
        let mut rows: Vec<String> = leader_legal_actions(state, viewer)
            .iter()
            .map(|action| format!("{action:?}"))
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(
        actions(real),
        actions(rebuilt),
        "{context}: viewer leader actions"
    );
}

/// How often a game reached the rules a test means to cover.
#[derive(Default)]
struct Seen {
    discard_builds: usize,
    /// Discard builds the viewer made seeing the whole pile.
    piles: usize,
    extra_turns: usize,
    draws: usize,
    leader_powers: usize,
    entombs: usize,
    /// Stages built for their first and for their second effect, of those
    /// that offer two (Carthage).
    effects_taken: [usize; 2],
    /// Stages built joining an Edifice, and picks made: a pawn's Age, a card
    /// and tokens given up.
    joined: usize,
    pawn_ages: usize,
    cards_returned: usize,
    tokens_returned: usize,
    /// Discard builds of a card a penalty had sent to the pile.
    returned_built: usize,
    /// Steps where hidden cards decided what came next (see `hidden_fork`).
    hidden_forks: usize,
}

/// Known gap: hidden cards can decide what comes after a step, and the
/// rebuilt game guesses them. Halikarnassos builds from the discard pile
/// only if the face-down discards hold a card it can build, and Roma
/// recruits with its power only if it can afford a leader it holds. Until
/// the next step is logged the guess may differ from the real game; logging
/// it settles the guess, and the next rebuild checks that.
fn hidden_fork(real: &GameState, rebuilt: &GameState) -> bool {
    let discard_build = |state: &GameState| matches!(state.phase, GamePhase::DiscardBuild { .. });
    let power = |state: &GameState| matches!(state.phase, GamePhase::LeaderPower { .. });
    let skipped_build = discard_build(real) && !discard_build(rebuilt);
    let lost_power = !power(real) && power(rebuilt);
    skipped_build || lost_power
}

/// Play `state` to the end with the tuned heuristic in every seat,
/// rebuilding it from `viewer`'s log before every step and once at the end.
/// The seat on board `eager`, if any, builds a wonder stage whenever it can.
fn check_game(mut state: GameState, viewer: PlayerId, eager: Option<&str>, label: &str) -> Seen {
    let leaders = matches!(state.phase, GamePhase::LeaderDraft { .. });
    let mut log = Log {
        wonders: state.players.iter().map(|p| p.wonder).collect(),
        viewer,
        steps: Vec::new(),
        hand: None,
        leaders,
        expert_leaders: state.config.expansions.expert_leaders,
        leaders_unseen: false,
        leader_hand: None,
        pile: None,
        fill_seed: None,
        last_card_first: false,
        edifices: edifices_of(&state),
    };
    let mut agent = HeuristicAgent::tuned();
    let mut seen = Seen::default();
    for step in 0..200 {
        if state.phase == GamePhase::GameOver {
            break;
        }
        let context = format!("{label} step {step}");
        let acting = set_pending(&state, &mut log);
        let rebuilt = rebuild(&state, &log, &context);
        if let Some(pile) = &log.pile {
            assert_eq!(
                sorted_cards(pile),
                sorted_cards(&rebuilt.discarded),
                "{context}: the pile seen"
            );
            seen.piles += 1;
        }
        if hidden_fork(&state, &rebuilt) {
            seen.hidden_forks += 1;
        } else {
            assert_same_view(&state, &rebuilt, acting, &context);
        }
        let before: Vec<Vec<LeaderId>> = state
            .players
            .iter()
            .map(|p| p.leader_hand.clone())
            .collect();
        let mut logged = play_step(&mut state, &mut agent, viewer, eager);
        let after = &state.players[viewer as usize].leader_hand;
        note_draws(&mut logged, &before[viewer as usize], after);
        let drew = state
            .players
            .iter()
            .zip(&before)
            .any(|(p, b)| p.leader_hand.iter().any(|l| !b.contains(l)));
        if drew && !matches!(logged, Step::Draft { .. }) {
            seen.draws += 1;
        }
        log.steps.push(logged);
    }
    assert_eq!(state.phase, GamePhase::GameOver, "{label}");
    log.hand = None;
    log.leader_hand = None;
    log.pile = None;
    let context = format!("{label} end");
    assert_same_view(&state, &rebuild(&state, &log, &context), None, &context);
    if leaders {
        // What anyone watching knows is enough for the final scores.
        let watched = rebuild(&state, &from_outside(&log), &format!("{context}, watched"));
        for seat in 0..state.num_players() as PlayerId {
            assert_eq!(
                score_breakdown(&watched, seat),
                score_breakdown(&state, seat),
                "{context}: seat {seat} as watched"
            );
        }
    }
    for player in &state.players {
        let (wonder, stages) = (state.wonder_def(player.wonder), &player.wonder_stages);
        for stage in (0..stages.max).filter(|&stage| stages.is_built(stage)) {
            if wonder.stage_options(usize::from(stage)) == 2 {
                seen.effects_taken[usize::from(stages.option(stage))] += 1;
            }
        }
    }
    let mut turns = 0;
    let mut returned = Vec::new();
    for step in &log.steps {
        match step {
            Step::DiscardBuild { card, .. } => {
                seen.discard_builds += 1;
                let from_penalty = card.is_some_and(|card| returned.contains(&card));
                seen.returned_built += usize::from(from_penalty);
            }
            Step::Turn { plays, .. } => {
                turns += 1;
                let joins =
                    |play: &&Play| matches!(play.kind, PlayKind::Wonder { joins: true, .. });
                seen.joined += plays.iter().filter(joins).count();
            }
            Step::Choose { picks } => {
                for (_, pick) in picks {
                    match pick {
                        Pick::Age(_) => seen.pawn_ages += 1,
                        Pick::Card(card) => {
                            seen.cards_returned += 1;
                            returned.push(*card);
                        }
                        Pick::Tokens(_) => seen.tokens_returned += 1,
                        other => panic!("not an Edifice choice: {other:?}"),
                    }
                }
            }
            Step::LeaderPower { plays } => {
                seen.leader_powers += 1;
                let entombs = plays.iter().filter(|p| p.kind == LeaderPlayKind::Entomb);
                seen.entombs += entombs.count();
            }
            Step::Draft { .. } | Step::Recruit { .. } => {}
        }
    }
    seen.extra_turns = turns - 18;
    seen
}

/// The log as someone who sits at no seat sees it: no hands, no draft, and
/// the viewer's face-down plays hidden like everyone's.
fn from_outside(log: &Log) -> Log {
    let hide = |plays: &[LeaderPlay]| -> Vec<LeaderPlay> {
        let face_up = [LeaderPlayKind::Recruit, LeaderPlayKind::Entomb];
        plays
            .iter()
            .map(|play| LeaderPlay {
                leader: play.leader.filter(|_| face_up.contains(&play.kind)),
                ..play.clone()
            })
            .collect()
    };
    let steps = log.steps.iter().map(|step| match step {
        Step::Turn { plays, .. } => Step::Turn {
            hand: None,
            plays: plays
                .iter()
                .map(|play| Play {
                    card: play.card.filter(|_| play.kind == PlayKind::Build),
                    ..play.clone()
                })
                .collect(),
            drawn: Vec::new(),
        },
        Step::Draft { .. } => Step::Draft {
            hand: Vec::new(),
            keep: None,
        },
        Step::Recruit { plays, .. } => Step::Recruit {
            hand: Vec::new(),
            plays: hide(plays),
            drawn: Vec::new(),
        },
        Step::LeaderPower { plays } => Step::LeaderPower { plays: hide(plays) },
        Step::DiscardBuild { .. } | Step::Choose { .. } => step.clone(),
    });
    Log {
        steps: steps.collect(),
        leaders_unseen: true,
        ..log.clone()
    }
}

/// Set the viewer's pending hand for the step about to be played. Returns
/// the viewer when it acts on what the log can know.
fn set_pending(state: &GameState, log: &mut Log) -> Option<PlayerId> {
    let viewer = log.viewer;
    let me = &state.players[viewer as usize];
    let hand = &state.hands[viewer as usize];
    let recruits = !leader_legal_actions(state, viewer).is_empty();
    log.hand = None;
    log.leader_hand = None;
    log.pile = None;
    match state.phase {
        GamePhase::Drafting { .. } if !hand.is_empty() => log.hand = Some(hand.clone()),
        GamePhase::LeaderDraft { .. } => log.leader_hand = Some(me.leader_draft.clone()),
        GamePhase::LeaderRecruitment { .. } if recruits => {
            log.leader_hand = Some(me.leader_hand.clone());
        }
        // The seat that builds from the pile sees all of it, as BGA shows it.
        GamePhase::DiscardBuild { .. } if !legal_actions(state, viewer).is_empty() => {
            log.pile = Some(state.discarded.clone());
            return Some(viewer);
        }
        // A leader power acts on leaders the log already holds.
        GamePhase::LeaderPower { .. } if recruits => return Some(viewer),
        _ => {}
    }
    (log.hand.is_some() || log.leader_hand.is_some()).then_some(viewer)
}

/// Play one step and return what `viewer` logs of it.
fn play_step(
    state: &mut GameState,
    agent: &mut HeuristicAgent,
    viewer: PlayerId,
    eager: Option<&str>,
) -> Step {
    let players = state.num_players() as PlayerId;
    let eager = |state: &GameState, seat: PlayerId| {
        eager == Some(state.wonder_def(state.player(seat).wonder).name)
    };
    if state.phase.is_leader_phase() {
        let mut joint = Vec::new();
        for seat in 0..players {
            let legal = leader_legal_actions(state, seat);
            if !legal.is_empty() {
                let stage = legal.iter().rfind(|action| {
                    matches!(action, LeaderRecruitAction::BuildWonderWithLeader { .. })
                });
                let action = match stage {
                    Some(stage) if eager(state, seat) => stage.clone(),
                    _ => agent.choose_leader_action(state, seat, &legal),
                };
                joint.push(LeaderPlayerAction {
                    player: seat,
                    action,
                });
            }
        }
        let logged = log_leader_step(state, viewer, &joint);
        advance_leader_recruitment(state, &joint).unwrap();
        return logged;
    }
    let drafting = matches!(state.phase, GamePhase::Drafting { .. });
    let mut joint = Vec::new();
    for seat in 0..players {
        let legal = legal_actions(state, seat);
        if !legal.is_empty() {
            // By turns the first and the last way, so both of Carthage's effects.
            let mut stages = legal
                .iter()
                .filter(|action| matches!(action, Action::BuildWonder { .. }));
            let stage = match state.turn % 2 {
                0 => stages.next(),
                _ => stages.next_back(),
            };
            let action = match stage {
                Some(stage) if eager(state, seat) => stage.clone(),
                _ => agent.choose(state, seat, &legal),
            };
            joint.push(PlayerAction {
                player: seat,
                action,
            });
        }
    }
    let chosen = |action: &PlayerAction| match action.action {
        Action::Choose(pick) => Some((action.player, pick)),
        _ => None,
    };
    let picks: Vec<_> = joint.iter().filter_map(chosen).collect();
    let logged = if drafting {
        log_turn(state, viewer, &joint)
    } else if !picks.is_empty() {
        Step::Choose { picks }
    } else {
        let [chosen] = joint.as_slice() else {
            panic!("one seat builds from the discard pile")
        };
        Step::DiscardBuild {
            seat: chosen.player,
            card: Some(card_of(&chosen.action)),
        }
    };
    advance(state, &joint).unwrap();
    logged
}

#[test]
fn rebuilds_games_from_one_seat() {
    for (players, sides, seed) in [
        (3, WonderSidePolicy::Day, 1),
        (4, WonderSidePolicy::Night, 2),
        (5, WonderSidePolicy::Random, 3),
        (7, WonderSidePolicy::Day, 4),
        (7, WonderSidePolicy::Night, 5),
        (7, WonderSidePolicy::Random, 6),
    ] {
        let label = format!("{players}p {sides:?} seed {seed}");
        let viewer = (seed % players as u64) as PlayerId;
        check_game(new_game(players, sides, seed), viewer, None, &label);
    }
}

/// A log tells which of its two effects Carthage took with each stage, for
/// cards and leaders alike, and the rebuilt table has that one.
#[test]
fn rebuilds_carthages_choices() {
    for side in [WonderSide::Day, WonderSide::Night] {
        let mut taken = [0; 2];
        for seed in 0..12 {
            let boards = [
                ("Gizah", WonderSide::Day),
                ("Carthage", side),
                ("Rhodos", WonderSide::Night),
            ];
            let label = format!("Carthage {side:?} seed {seed}");
            let state = new_leaders_game(&boards, seed);
            let seen = check_game(state, (seed % 3) as PlayerId, Some("Carthage"), &label);
            taken[0] += seen.effects_taken[0];
            taken[1] += seen.effects_taken[1];
        }
        assert!(taken[0] > 0 && taken[1] > 0, "{side:?} took {taken:?}");
    }
}

/// Edifice tables: who joined, Ur's pawns, the penalties of an unfinished
/// Edifice, and a card given up that Halikarnassos then builds.
#[test]
fn rebuilds_edifice_games() {
    let boards = [
        ("Ur", WonderSide::Day),
        ("Halikarnassos", WonderSide::Night),
        ("Ur", WonderSide::Night),
        ("Gizah", WonderSide::Night),
        ("Babylon", WonderSide::Night),
        ("Carthage", WonderSide::Day),
    ];
    let mut total = Seen::default();
    for seed in 0..60 {
        let players = 3 + (seed % 4) as usize;
        let state = new_edifice_game(&boards[..players], seed % 3 == 0, seed);
        let viewer = (seed / 4 % players as u64) as PlayerId;
        let eager = ["Ur", "Halikarnassos", "Gizah"][(seed / 3 % 3) as usize];
        let label = format!("Edifice, {players}p seed {seed}");
        let seen = check_game(state, viewer, Some(eager), &label);
        total.joined += seen.joined;
        total.pawn_ages += seen.pawn_ages;
        total.cards_returned += seen.cards_returned;
        total.tokens_returned += seen.tokens_returned;
        total.returned_built += seen.returned_built;
    }
    assert!(total.joined > 40, "only {} joined", total.joined);
    assert!(total.pawn_ages > 5, "Ur chose {} Ages", total.pawn_ages);
    assert!(total.cards_returned > 40, "{}", total.cards_returned);
    assert!(total.tokens_returned > 5, "{}", total.tokens_returned);
    assert!(total.returned_built > 0, "no returned card was built");
}

/// A log names an Edifice for each Age, and picks a seat could make.
#[test]
fn rejects_edifices_and_choices_that_do_not_fit() {
    let state = new_edifice_game(&[("Ur", WonderSide::Day); 3], false, 1);
    let plays = (0..3).map(|seat| discard(seat, None)).collect();
    let mut log = first_turn_log(&state, state.hands[0].clone(), plays);
    let Step::Turn { plays, .. } = &mut log.steps[0] else {
        unreachable!("a turn log starts with a turn")
    };
    plays[0].card = Some(state.hands[0][0]);
    log.edifices = edifices_of(&state);
    let track = |log: &Log| {
        track(
            log,
            state.cards.clone(),
            state.wonders.clone(),
            state.leaders.clone(),
            state.edifice.clone(),
        )
    };
    assert!(track(&log).is_ok());
    let picks = vec![(0, Pick::Age(Age::I))];
    log.steps.push(Step::Choose { picks });
    let error = track(&log).unwrap_err();
    assert_eq!(
        (error.step, error.message.as_str()),
        (1, "a turn comes next")
    );
    log.steps.pop();
    log.edifices = log
        .edifices
        .map(|[first, second, third]| [second, first, third]);
    assert!(track(&log).unwrap_err().message.contains("Age I Edifice"));
}

/// Halikarnassos and Babylon (Night) need their stages built to matter, so
/// play enough Night games that both happen.
#[test]
fn rebuilds_discard_builds_and_extra_turns() {
    let (mut discard_builds, mut extra_turns, mut piles) = (0, 0, 0);
    for seed in 10..22 {
        let state = new_game(7, WonderSidePolicy::Night, seed);
        let label = format!("7p Night seed {seed}");
        let seen = check_game(state, (seed % 7) as PlayerId, None, &label);
        discard_builds += seen.discard_builds;
        extra_turns += seen.extra_turns;
        piles += seen.piles;
    }
    assert!(discard_builds > 0, "no game built from the discard pile");
    assert!(piles > 0, "the viewer never built from the discard pile");
    assert!(extra_turns > 0, "no game had Babylon's extra turn");
}

/// People may pass up a build from the discard pile, which the agents never
/// do: the log says so and the game goes on, pile untouched.
#[test]
fn rebuilds_games_with_declined_discard_builds() {
    let mut declined = 0;
    for seed in 10..16 {
        let mut state = new_game(7, WonderSidePolicy::Night, seed);
        let mut log = Log {
            wonders: state.players.iter().map(|p| p.wonder).collect(),
            viewer: (seed % 7) as PlayerId,
            steps: Vec::new(),
            hand: None,
            leaders: false,
            expert_leaders: false,
            leaders_unseen: false,
            leader_hand: None,
            pile: None,
            fill_seed: None,
            last_card_first: false,
            edifices: None,
        };
        let mut agent = HeuristicAgent::tuned();
        for step in 0..200 {
            if state.phase == GamePhase::GameOver {
                break;
            }
            let context = format!("declining, seed {seed} step {step}");
            let acting = set_pending(&state, &mut log);
            let rebuilt = rebuild(&state, &log, &context);
            if !hidden_fork(&state, &rebuilt) {
                assert_same_view(&state, &rebuilt, acting, &context);
            }
            let builder = (0..7).find(|&seat| !legal_actions(&state, seat).is_empty());
            if matches!(state.phase, GamePhase::DiscardBuild { .. }) {
                let pile = state.discarded.len();
                decline_discard_build(&mut state).unwrap();
                assert!(
                    state.discarded.len() >= pile,
                    "{context}: a card left the pile"
                );
                log.steps.push(Step::DiscardBuild {
                    seat: builder.unwrap(),
                    card: None,
                });
                declined += 1;
            } else {
                assert!(decline_discard_build(&mut state).is_err(), "{context}");
                let logged = play_step(&mut state, &mut agent, log.viewer, None);
                log.steps.push(logged);
            }
        }
        assert_eq!(state.phase, GamePhase::GameOver);
    }
    assert!(declined > 0, "nobody could decline");
}

/// BGA has Babylon (Night) play its last card before Halikarnassos picks from
/// the pile, so a card it discards can be picked.
#[test]
fn rebuilds_games_in_bgas_order_at_an_ages_end() {
    let (mut reordered, mut picked) = (0, 0);
    for seed in 10..60 {
        let mut state = new_game(7, WonderSidePolicy::Night, seed);
        let mut log = Log {
            wonders: state.players.iter().map(|p| p.wonder).collect(),
            viewer: (seed % 7) as PlayerId,
            steps: Vec::new(),
            hand: None,
            leaders: false,
            expert_leaders: false,
            leaders_unseen: false,
            leader_hand: None,
            pile: None,
            fill_seed: None,
            last_card_first: true,
            edifices: None,
        };
        let mut agent = HeuristicAgent::tuned();
        let mut last_discard = None;
        for step in 0..200 {
            if state.phase == GamePhase::GameOver {
                break;
            }
            let picks = matches!(state.phase, GamePhase::DiscardBuild { .. });
            open_last_card(&mut state);
            let moved = picks && matches!(state.phase, GamePhase::Drafting { .. });
            reordered += usize::from(moved);
            let context = format!("BGA's order, seed {seed} step {step}");
            // Mid-age, whoever builds from the pile has not seen its next hand.
            let unseen_hand = matches!(state.phase, GamePhase::DiscardBuild { .. })
                && !state.hands[log.viewer as usize].is_empty();
            let acting = set_pending(&state, &mut log).filter(|_| !unseen_hand);
            let rebuilt = rebuild(&state, &log, &context);
            if !hidden_fork(&state, &rebuilt) {
                assert_same_view(&state, &rebuilt, acting, &context);
            }
            if let Some(card) = last_discard.take() {
                // The card just discarded is on offer unless its name is built.
                let builder = (0..7)
                    .find(|&seat| !legal_actions(&state, seat).is_empty())
                    .unwrap();
                let offered = legal_actions(&state, builder)
                    .iter()
                    .any(|action| card_of(action) == card);
                let built = state
                    .player(builder)
                    .has_built_name(state.card_def(card).name);
                assert!(offered || built, "{context}: the last card is not offered");
                picked += usize::from(offered);
            }
            let pile = state.discarded.len();
            let logged = play_step(&mut state, &mut agent, log.viewer, None);
            let opened = matches!(state.phase, GamePhase::DiscardBuild { .. });
            if moved && opened && state.discarded.len() > pile {
                last_discard = state.discarded.last().copied();
            }
            log.steps.push(logged);
        }
        assert_eq!(state.phase, GamePhase::GameOver);
    }
    assert!(reordered > 0, "no age ended with both powers");
    assert!(picked > 0, "Babylon's discard was never on offer");
}

/// A table rebuilt from what lies on it offers the viewer the same moves at
/// the same prices, shows the same cities, and plays on to the end.
#[test]
fn a_snapshot_is_the_same_table_to_play() {
    let mut steps = SnapshotSteps::default();
    for seed in 10..34 {
        let players = 3 + (seed % 5) as u8;
        let state = new_game(players, WonderSidePolicy::Night, seed);
        // The seat that may build from the pile, where there is one.
        let viewer = (0..players)
            .find(|&seat| state.wonder_def(state.player(seat).wonder).name == "Halikarnassos")
            .unwrap_or((seed % u64::from(players)) as PlayerId);
        check_snapshots(state, viewer, "Roma", seed, &mut steps);
    }
    assert!(steps.turns > 400, "too few turns were checked");
    assert!(steps.piles > 0, "no build from the pile was checked");
}

/// The same at Leaders tables: recruitments, both boards' leader powers and
/// Solomon's pick among the steps, the draft aside.
#[test]
fn a_snapshot_is_the_same_leaders_table_to_play() {
    let boards = [
        ("Roma", WonderSide::Night),
        ("Abu Simbel", WonderSide::Night),
        ("Babylon", WonderSide::Night),
        ("Halikarnassos", WonderSide::Night),
        ("Roma", WonderSide::Day),
        ("Carthage", WonderSide::Night),
    ];
    let mut steps = SnapshotSteps::default();
    for seed in 0..32 {
        let players = 3 + (seed % 4) as usize;
        let state = new_leaders_game(&boards[..players], seed);
        let viewer = (seed / 4 % players as u64) as PlayerId;
        check_snapshots(state, viewer, "Roma", seed, &mut steps);
    }
    assert!(steps.turns > 400, "too few turns were checked");
    assert!(steps.piles > 0, "no build from the pile was checked");
    assert!(steps.recruitments > 80, "too few recruitments were checked");
    assert!(steps.powers > 10, "too few leader powers were checked");
}

/// The same at Edifice tables, base and Leaders: Ur's pick of an Age and the
/// penalties among the steps.
#[test]
fn a_snapshot_is_the_same_edifice_table_to_play() {
    let boards = [
        ("Ur", WonderSide::Day),
        ("Halikarnassos", WonderSide::Night),
        ("Ur", WonderSide::Night),
        ("Babylon", WonderSide::Night),
        ("Carthage", WonderSide::Night),
        ("Roma", WonderSide::Day),
    ];
    let mut steps = SnapshotSteps::default();
    for seed in 0..48 {
        let players = 3 + (seed % 4) as usize;
        let leaders = seed % 3 == 0 || players == boards.len();
        let state = new_edifice_game(&boards[..players], leaders, seed);
        let viewer = (seed / 4 % players as u64) as PlayerId;
        check_snapshots(state, viewer, "Ur", seed, &mut steps);
    }
    assert!(steps.turns > 400, "too few turns were checked");
    assert!(steps.pawn_ages > 5, "too few of Ur's picks were checked");
    assert!(steps.penalties > 10, "too few penalties were checked");
}

/// How many of each kind of step a snapshot was compared on.
#[derive(Default)]
struct SnapshotSteps {
    turns: usize,
    piles: usize,
    recruitments: usize,
    powers: usize,
    pawn_ages: usize,
    penalties: usize,
}

/// Play a game out, comparing it with its own snapshot at every step the
/// viewer is asked for.
/// `eager` boards build stages when they can.
fn check_snapshots(
    mut state: GameState,
    viewer: PlayerId,
    eager: &str,
    seed: u64,
    steps: &mut SnapshotSteps,
) {
    let mut agent = HeuristicAgent::tuned();
    for step in 0..200 {
        open_last_card(&mut state); // a snapshot comes from BGA, in its order
        let context = format!("snapshot, seed {seed} step {step}");
        if let Some(table) = snapshot_of(&state, viewer, seed) {
            let rebuilt = snapshot::rebuild(
                &table,
                state.cards.clone(),
                state.wonders.clone(),
                state.leaders.clone(),
                state.edifice.clone(),
            )
            .unwrap_or_else(|message| panic!("{context}: {message}"));
            assert_same_snapshot(&state, &rebuilt, viewer, &context);
            match state.phase {
                GamePhase::Drafting { .. } => steps.turns += 1,
                GamePhase::DiscardBuild { .. } => steps.piles += 1,
                GamePhase::LeaderRecruitment { .. } => steps.recruitments += 1,
                GamePhase::LeaderPower { .. } => steps.powers += 1,
                GamePhase::Choice { .. } => steps.pawn_ages += 1,
                GamePhase::EdificePenalty { .. } => steps.penalties += 1,
                _ => {}
            }
            let mut on = rebuilt;
            for _ in 0..200 {
                if on.phase == GamePhase::GameOver {
                    break;
                }
                play_step(&mut on, &mut agent, viewer, Some(eager));
            }
            assert_eq!(on.phase, GamePhase::GameOver, "{context}: plays on");
        }
        if state.phase == GamePhase::GameOver {
            return;
        }
        play_step(&mut state, &mut agent, viewer, Some(eager));
    }
    panic!("seed {seed}: the game does not end");
}

/// What the viewer would copy from the table, None while it waits for
/// another seat or drafts leaders.
fn snapshot_of(state: &GameState, viewer: PlayerId, seed: u64) -> Option<Snapshot> {
    let (age, turn, leader_step) = match state.phase {
        GamePhase::LeaderDraft { .. } => return None,
        GamePhase::Drafting { age, turn } => (age, turn, None),
        GamePhase::DiscardBuild { age, turn } => (age, turn, None),
        GamePhase::LeaderRecruitment { age } => (age, 0, Some(LeaderStep::Recruitment)),
        GamePhase::LeaderPower { age, turn } => (age, turn, Some(LeaderStep::Power)),
        GamePhase::Choice { age, turn } => (age, turn, None),
        GamePhase::EdificePenalty { age } => (age, state.turn, None),
        GamePhase::GameOver => (Age::III, 0, None),
        _ => panic!("{:?} in a game with neither Babel nor Armada", state.phase),
    };
    let edifice_step = match state.phase {
        GamePhase::Choice { .. } => Some(EdificeStep::PawnAge),
        GamePhase::EdificePenalty { .. } => Some(EdificeStep::Penalty),
        _ => None,
    };
    let building = matches!(state.phase, GamePhase::DiscardBuild { .. });
    let asked = match leader_step {
        Some(_) => !leader_legal_actions(state, viewer).is_empty(),
        None if edifice_step.is_some() => !state.player(viewer).decisions.is_empty(),
        None => !building || !legal_actions(state, viewer).is_empty(),
    };
    let drafting = matches!(state.phase, GamePhase::Drafting { .. });
    let me = state.player(viewer);
    asked.then(|| Snapshot {
        wonders: state.players.iter().map(|p| p.wonder).collect(),
        viewer,
        age,
        turn,
        seats: state
            .players
            .iter()
            .map(|p| Seat {
                cards: p.built_cards.iter().collect(),
                stages: p.wonder_stages.built(),
                second_effects: p.wonder_stages.second_mask,
                coins: p.coins,
                victories: p.victory_tokens,
                defeats: p.defeat_tokens,
                leaders: p.recruited_leaders.clone(),
                entombed: p.entombed_leaders.clone(),
            })
            .collect(),
        hands: (0..state.num_players())
            .map(|seat| match drafting && seat == viewer as usize {
                true => state.hands[seat].clone(),
                false => Vec::new(),
            })
            .collect(),
        discarded: state.discarded.len(),
        pile: building.then(|| state.discarded.clone()),
        leaders: state.config.expansions.leaders.then(|| Leaders {
            expert: state.config.expansions.expert_leaders,
            hand: me.leader_hand.clone(),
            seen: Vec::new(),
            step: leader_step,
        }),
        edifices: edifices_of(state).map(|cards| Edifices {
            cards,
            pawns_left: state.edifice_pawns_remaining,
            seats: state
                .players
                .iter()
                .map(|p| EdificeSeat {
                    pawns: p.edifice.pawns,
                    participated: p.edifice.participated,
                    debts: p.edifice.debts,
                })
                .collect(),
            step: edifice_step,
        }),
        seed,
    })
}

fn assert_same_snapshot(real: &GameState, rebuilt: &GameState, viewer: PlayerId, context: &str) {
    assert_eq!(real.phase, rebuilt.phase, "{context}");
    for seat in 0..real.num_players() {
        // How many leaders Roma (Night) drew and used is a guess.
        let (mut real, mut rebuilt) = (real.clone(), rebuilt.clone());
        if seat != viewer as usize && real.player(seat as PlayerId).leader_discount == 2 {
            real.players[seat].leader_hand.clear();
            rebuilt.players[seat].leader_hand.clear();
        }
        if seat != viewer as usize {
            // Their powers wait their turn; only the viewer's is asked for.
            real.players[seat].leader_recruits_pending = 0;
        }
        for state in [&mut real, &mut rebuilt] {
            // Rewards add up in any order.
            let scoring = &mut state.players[seat].edifice.scoring;
            scoring.sort_by_key(|effect| format!("{effect:?}"));
        }
        assert_same_seat(&real, &rebuilt, seat, &format!("{context}: seat {seat}"));
    }
    let moves = |state: &GameState| {
        let mut picks = Vec::new();
        decisions_into(state, viewer, &mut picks);
        let mut moves: Vec<String> = match state.phase.is_leader_phase() {
            _ if !picks.is_empty() => picks.iter().map(|pick| format!("{pick:?}")).collect(),
            true => leader_legal_actions(state, viewer)
                .iter()
                .map(|action| format!("{action:?}"))
                .collect(),
            false => legal_actions(state, viewer)
                .iter()
                .map(|action| format!("{action:?}"))
                .collect(),
        };
        moves.sort();
        moves
    };
    assert_eq!(moves(real), moves(rebuilt), "{context}: moves");
}

/// Rating a past turn needs the table just before it: every seat's play on
/// that turn must be legal there, which only a guess made from the whole
/// log promises. Asking past the log's end, or with a pending hand, fails.
#[test]
fn rebuilds_the_table_before_a_step() {
    let mut state = new_game(5, WonderSidePolicy::Night, 7);
    let mut log = Log {
        wonders: state.players.iter().map(|p| p.wonder).collect(),
        viewer: 2,
        steps: Vec::new(),
        hand: None,
        leaders: false,
        expert_leaders: false,
        leaders_unseen: false,
        leader_hand: None,
        pile: None,
        fill_seed: None,
        last_card_first: false,
        edifices: None,
    };
    let mut agent = HeuristicAgent::tuned();
    for _ in 0..200 {
        if state.phase == GamePhase::GameOver {
            break;
        }
        let step = play_step(&mut state, &mut agent, log.viewer, None);
        log.steps.push(step);
    }
    assert_eq!(state.phase, GamePhase::GameOver);
    let rebuild_before = |log: &Log, index: usize| {
        track_before(
            log,
            index,
            state.cards.clone(),
            state.wonders.clone(),
            state.leaders.clone(),
            state.edifice.clone(),
        )
    };
    let mut turns = 0;
    for (index, step) in log.steps.iter().enumerate() {
        let Step::Turn { hand, plays, .. } = step else {
            continue;
        };
        turns += 1;
        let before = rebuild_before(&log, index)
            .unwrap_or_else(|error| panic!("before step {index}: {}", error.message));
        let sorted = |mut cards: Vec<CardId>| {
            cards.sort_by_key(|card| card.0);
            cards
        };
        assert_eq!(
            sorted(before.hands[log.viewer as usize].clone()),
            sorted(hand.clone().unwrap_or_default()),
            "step {index}: the viewer's hand"
        );
        for play in plays {
            let held = &before.hands[play.seat as usize];
            match play.card {
                Some(card) => assert!(
                    held.contains(&card),
                    "step {index}: seat {} plays a card it does not hold",
                    play.seat
                ),
                None => assert!(
                    !held.is_empty(),
                    "step {index}: seat {} plays from an empty hand",
                    play.seat
                ),
            }
        }
    }
    assert!(turns >= 18, "the game logged {turns} turns");
    let end = log.steps.len();
    assert!(
        rebuild_before(&log, end).is_err(),
        "there is no step at the log's end"
    );
    log.hand = Some(Vec::new());
    assert!(
        rebuild_before(&log, 0).is_err(),
        "a pending hand has no place before a step"
    );
}

fn first_turn_log(state: &GameState, hand: Vec<CardId>, plays: Vec<Play>) -> Log {
    Log {
        wonders: state.players.iter().map(|p| p.wonder).collect(),
        viewer: 0,
        steps: vec![Step::Turn {
            hand: Some(hand),
            plays,
            drawn: Vec::new(),
        }],
        hand: None,
        leaders: false,
        expert_leaders: false,
        leaders_unseen: false,
        leader_hand: None,
        pile: None,
        fill_seed: None,
        last_card_first: false,
        edifices: None,
    }
}

fn discard(seat: PlayerId, card: Option<CardId>) -> Play {
    Play {
        seat,
        kind: PlayKind::Discard,
        card,
        coins_left: 0,
        coins_right: 0,
        wonder_free: false,
    }
}

#[test]
fn rejects_logs_no_game_fits() {
    let state = new_game(3, WonderSidePolicy::Day, 1);
    let hand = state.hands[0].clone();
    let others = || vec![discard(1, None), discard(2, None)];
    let error = |log: &Log| {
        track(
            log,
            state.cards.clone(),
            state.wonders.clone(),
            state.leaders.clone(),
            state.edifice.clone(),
        )
        .unwrap_err()
    };

    // A hand of the wrong size.
    let log = first_turn_log(&state, hand[..6].to_vec(), others());
    assert!(
        error(&log).message.contains("holds 7 cards, not 6"),
        "{:?}",
        error(&log)
    );

    // The viewer plays a card it was not holding.
    let missing = state.hands[1]
        .iter()
        .find(|card| !hand.contains(card))
        .copied()
        .unwrap();
    let mut plays = others();
    plays.push(discard(0, Some(missing)));
    let log = first_turn_log(&state, hand.clone(), plays);
    assert!(
        error(&log).message.contains("did not hold it"),
        "{:?}",
        error(&log)
    );

    // A seat pays coins no plan asks for.
    let mut plays = others();
    plays.push(Play {
        seat: 0,
        kind: PlayKind::Build,
        card: Some(hand[0]),
        coins_left: 9,
        coins_right: 0,
        wonder_free: false,
    });
    let log = first_turn_log(&state, hand.clone(), plays);
    assert!(
        error(&log).message.contains("cannot build"),
        "{:?}",
        error(&log)
    );

    // A seat's play is missing.
    let log = first_turn_log(
        &state,
        hand.clone(),
        vec![discard(0, Some(hand[0])), discard(1, None)],
    );
    assert!(
        error(&log).message.contains("seat 2's play is missing"),
        "{:?}",
        error(&log)
    );

    // The same valid turn is accepted.
    let mut plays = others();
    plays.push(discard(0, Some(hand[0])));
    let log = first_turn_log(&state, hand.clone(), plays);
    assert!(
        track(
            &log,
            state.cards.clone(),
            state.wonders.clone(),
            state.leaders.clone(),
            state.edifice.clone(),
        )
        .is_ok()
    );
}

#[test]
fn rejects_cards_from_another_age() {
    let state = new_game(3, WonderSidePolicy::Day, 1);
    let age_two = state
        .cards
        .all()
        .iter()
        .find(|def| def.age == engine::types::Age::II)
        .unwrap()
        .id;
    let mut hand = state.hands[0].clone();
    hand[0] = age_two;
    let log = first_turn_log(
        &state,
        hand.clone(),
        vec![
            discard(0, Some(hand[1])),
            discard(1, None),
            discard(2, None),
        ],
    );
    let error = track(
        &log,
        state.cards.clone(),
        state.wonders.clone(),
        state.leaders.clone(),
        state.edifice.clone(),
    )
    .unwrap_err();
    assert!(
        error.message.contains("is not in the Age I deck"),
        "{error:?}"
    );
    // Reported where the card was logged, not where the age's window ends.
    assert_eq!(error.step, 0, "{error:?}");
}

const LEADER_BOARDS: [(&str, WonderSide); 7] = [
    ("Roma", WonderSide::Night),
    ("Abu Simbel", WonderSide::Night),
    ("Halikarnassos", WonderSide::Night),
    ("Babylon", WonderSide::Night),
    ("Gizah", WonderSide::Day),
    ("Olympia", WonderSide::Night),
    ("Rhodos", WonderSide::Day),
];

/// Leaders games with Roma (Night), which draws leaders from the box, and
/// Abu Simbel, which entombs recruited ones. The boards rotate so the
/// viewer sits on each of them in turn. The tuned bot never builds Abu
/// Simbel's entombing stages, so that seat builds stages whenever it can.
#[test]
fn rebuilds_leaders_games_from_one_seat() {
    let mut total = Seen::default();
    for seed in 0..20_u64 {
        let players = 3 + (seed % 5) as usize;
        let mut boards = LEADER_BOARDS[..players].to_vec();
        boards.rotate_left(seed as usize % players);
        if seed % 2 == 1 {
            let abu = boards
                .iter_mut()
                .find(|(name, _)| *name == "Abu Simbel")
                .unwrap();
            abu.1 = WonderSide::Day;
        }
        let viewer = (seed / 2 % players as u64) as PlayerId;
        let label = format!("leaders {players}p seed {seed} viewer {viewer}");
        let state = new_leaders_game(&boards, seed);
        let seen = check_game(state, viewer, Some("Abu Simbel"), &label);
        total.draws += seen.draws;
        total.leader_powers += seen.leader_powers;
        total.entombs += seen.entombs;
        total.discard_builds += seen.discard_builds;
        total.hidden_forks += seen.hidden_forks;
    }
    assert!(total.draws > 0, "Roma never drew leaders");
    assert!(total.entombs > 0, "Abu Simbel never entombed a leader");
    assert!(
        total.leader_powers > total.entombs,
        "Roma never recruited with its power"
    );
    assert!(
        total.discard_builds > 0,
        "no game built from the discard pile"
    );
}

/// Play the leader draft of a 3-player Leaders game and log it from seat 0.
fn drafted_log() -> (GameState, Log) {
    let boards = &LEADER_BOARDS[2..5];
    let mut state = new_leaders_game(boards, 1);
    let mut log = Log {
        wonders: state.players.iter().map(|p| p.wonder).collect(),
        viewer: 0,
        steps: Vec::new(),
        hand: None,
        leaders: true,
        expert_leaders: state.config.expansions.expert_leaders,
        leaders_unseen: false,
        leader_hand: None,
        pile: None,
        fill_seed: None,
        last_card_first: false,
        edifices: None,
    };
    let mut agent = HeuristicAgent::tuned();
    while let GamePhase::LeaderDraft { .. } = state.phase {
        log.steps.push(play_step(&mut state, &mut agent, 0, None));
    }
    (state, log)
}

#[test]
fn rejects_leader_logs_no_game_fits() {
    let (state, log) = drafted_log();
    let error = |log: &Log| {
        let result = track(
            log,
            state.cards.clone(),
            state.wonders.clone(),
            state.leaders.clone(),
            state.edifice.clone(),
        );
        result.expect_err("the log cannot be a real game")
    };
    let Step::Draft { hand, keep } = log.steps[0].clone() else {
        panic!("the draft comes first")
    };
    let first_round = |hand: Vec<LeaderId>, keep: LeaderId| Log {
        steps: vec![Step::Draft {
            hand,
            keep: Some(keep),
        }],
        ..log.clone()
    };

    // A draft hand of the wrong size.
    let short = first_round(hand[..3].to_vec(), hand[0]);
    assert!(error(&short).message.contains("holds 4 leaders, not 3"));

    // The viewer keeps a leader the hand does not hold.
    let other = state.players[1].leader_hand[0];
    let error_keep = error(&first_round(hand.clone(), other));
    assert!(
        error_keep.message.contains("does not hold"),
        "{error_keep:?}"
    );

    // Another seat recruits the leader the viewer kept in round one.
    let mut recruit = log.clone();
    let plays = (0..3)
        .map(|seat| LeaderPlay {
            seat,
            kind: LeaderPlayKind::Recruit,
            leader: if seat == 1 {
                keep
            } else {
                Some(state.players[seat as usize].leader_hand[0])
            },
            coins_left: 0,
            coins_right: 0,
        })
        .collect();
    recruit.steps.push(Step::Recruit {
        hand: state.players[0].leader_hand.clone(),
        plays,
        drawn: Vec::new(),
    });
    let stolen = error(&recruit);
    assert!(stolen.message.contains("seat 1 cannot hold"), "{stolen:?}");
    assert_eq!(stolen.step, 4, "{stolen:?}");

    // The draft as played is accepted.
    let rebuilt = rebuild(&state, &log, "drafted");
    assert_same_view(&state, &rebuilt, None, "drafted");
}

/// BGA's log may lack the first draft hand and still name the leader kept
/// from it: the round is logged with an empty hand, and the leader is held.
#[test]
fn a_draft_round_may_know_only_the_kept_leader() {
    let (state, log) = drafted_log();
    let mut unseen = log.clone();
    let Step::Draft { hand, keep } = &mut unseen.steps[0] else {
        panic!("the draft comes first")
    };
    hand.clear();
    let first_keep = keep.expect("the viewer keeps a leader");

    // The whole draft, and the draft cut off after the unseen round.
    let rebuilt = rebuild(&state, &unseen, "first hand unseen");
    assert_same_view(&state, &rebuilt, Some(0), "first hand unseen");
    let one_round = Log {
        steps: unseen.steps[..1].to_vec(),
        ..unseen.clone()
    };
    let rebuilt = rebuild(&state, &one_round, "one round, hand unseen");
    assert_eq!(rebuilt.players[0].leader_hand, vec![first_keep]);

    // The same leader cannot be kept in two rounds.
    let mut twice = unseen.clone();
    twice.steps[1] = twice.steps[0].clone();
    let error = track(
        &twice,
        state.cards.clone(),
        state.wonders.clone(),
        state.leaders.clone(),
        state.edifice.clone(),
    )
    .expect_err("a leader is kept once");
    assert!(error.message.contains("was kept twice"), "{error:?}");
    assert_eq!(error.step, 1);
}

/// A spectator (BGA's replays) sees no hand, and no card behind a wonder
/// stage or a discard. When Halikarnassos (Night) builds from the pile after
/// an age's sixth turn and Babylon (Night) then plays its seventh card, the
/// card Babylon keeps is not in the pile: the tracker must not hand it to
/// the discard build. Both seats rush their stages so the case comes up; on
/// this seating the old tracker failed by seed 25 (and on 8 BGA tables).
#[test]
fn rebuilds_spectator_logs_with_babylon_and_halikarnassos() {
    let content = BaseContent::build();
    let boards = ["Alexandria", "Babylon", "Olympia", "Halikarnassos"];
    let (mut same_age, mut seeded_differ) = (0, 0);
    for seed in 0..100 {
        let mut config = GameConfig::standard(boards.len() as u8);
        config.forced_wonders = Some(
            boards
                .iter()
                .map(|name| {
                    content
                        .wonders
                        .find(name, WonderSide::Night)
                        .expect("board exists")
                })
                .collect(),
        );
        let mut state = setup(
            config,
            content.cards.clone(),
            content.wonders.clone(),
            Seed(seed),
        )
        .unwrap();
        let mut log = Log {
            wonders: state.players.iter().map(|p| p.wonder).collect(),
            viewer: 0,
            steps: Vec::new(),
            hand: None,
            leaders: false,
            expert_leaders: false,
            leaders_unseen: false,
            leader_hand: None,
            pile: None,
            fill_seed: None,
            last_card_first: false,
            edifices: None,
        };
        let mut agent = HeuristicAgent::tuned();
        let rushes = |seat: PlayerId| seat == 1 || seat == 3;
        while state.phase != GamePhase::GameOver {
            let drafting = matches!(state.phase, GamePhase::Drafting { .. });
            let mut joint = Vec::new();
            for seat in 0..boards.len() as PlayerId {
                let legal = legal_actions(&state, seat);
                if legal.is_empty() {
                    continue;
                }
                let stage = legal
                    .iter()
                    .find(|action| matches!(action, Action::BuildWonder { .. }));
                let action = match stage {
                    Some(stage) if rushes(seat) => stage.clone(),
                    _ => agent.choose(&state, seat, &legal),
                };
                joint.push(PlayerAction {
                    player: seat,
                    action,
                });
            }
            let step = if drafting {
                Step::Turn {
                    hand: None,
                    plays: joint
                        .iter()
                        .map(|chosen| log_play(chosen, PlayerId::MAX))
                        .collect(),
                    drawn: Vec::new(),
                }
            } else {
                let [chosen] = joint.as_slice() else {
                    panic!("one seat builds from the discard pile")
                };
                Step::DiscardBuild {
                    seat: chosen.player,
                    card: Some(card_of(&chosen.action)),
                }
            };
            log.steps.push(step);
            advance(&mut state, &joint).unwrap();
        }
        same_age += discard_build_before_extra_turn(&log.steps);
        let label = format!("4p Night spectator seed {seed}");
        rebuild(&state, &log, &label);
        // A seeded guess must fit the log too, and repeat itself.
        let piles: Vec<Vec<u32>> = [seed, seed, seed + 1000]
            .into_iter()
            .map(|fill_seed| {
                let seeded = Log {
                    fill_seed: Some(fill_seed),
                    ..log.clone()
                };
                sorted_cards(&rebuild(&state, &seeded, &label).discarded)
            })
            .collect();
        assert_eq!(piles[0], piles[1], "{label}: one seed, two guesses");
        seeded_differ += usize::from(piles[0] != piles[2]);
    }
    assert!(
        seeded_differ > 0,
        "two seeds never guessed different face-down discards"
    );
    assert!(
        same_age > 0,
        "no game built from the pile just before Babylon's extra turn"
    );
}

/// How many discard builds directly precede a turn only one seat plays.
fn discard_build_before_extra_turn(steps: &[Step]) -> usize {
    steps
        .windows(2)
        .filter(|pair| {
            matches!(&pair[0], Step::DiscardBuild { .. })
                && matches!(&pair[1], Step::Turn { plays, .. } if plays.len() == 1)
        })
        .count()
}
