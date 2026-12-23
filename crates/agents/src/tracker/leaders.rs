//! Leaders in the tracker: solve the hidden leader draft, then replay the
//! draft rounds, recruitments and leader powers.
//!
//! The draft deals seat `c` a hand of four leaders, the chain `c`. In round
//! `r` seat `s` holds chain `s + r` and keeps its position `r`. The viewer
//! sees one chain per round and keeps one leader of it, which pins what
//! that chain holds from then on, as card sightings do in an age. Positions
//! before the viewer first sees a chain take any leader nothing pins.
//!
//! A leader recruited face up belongs to the seat that recruited it, so it
//! may only fill a position that seat kept. A bipartite matching of
//! positions to leaders places those leaders first, then fills every other
//! position. Roma (Night) draws leaders from the box during the game, so a
//! leader a Roma seat recruits after its draw might come from the box
//! instead. The draft holds only as many of those as leave the seat a
//! leader for every face-down play before the draw; the rest stay in the
//! box, and the replay draws them.

use engine::actions::{LeaderPlayerAction, LeaderRecruitAction, leader_cost, leader_legal_actions};
use engine::effects::Effect;
use engine::rules::advance_leader_recruitment;
use engine::state::{GamePhase, GameState};
use engine::types::{LeaderId, PlayerId};

use super::{
    LeaderPlay, LeaderPlayKind, Log, PlayKind, Step, TrackError, expected_step, play_discard_build,
};

/// Rounds of the leader draft: each seat keeps one leader per round.
pub const DRAFT_ROUNDS: usize = 4;

/// The leaders dealt to each seat for the draft, by the round each is kept.
pub type Draft = Vec<[LeaderId; DRAFT_ROUNDS]>;

/// Reject leader ids outside the registry before the engine indexes with
/// them.
pub fn check_ids(state: &GameState, log: &Log) -> Result<(), TrackError> {
    let known = |leader: &LeaderId| {
        (leader.0 as usize) < state.leaders.count() && !state.leader_def(*leader).name.is_empty()
    };
    let pending = log.leader_hand.iter().flatten().copied().collect();
    let logged = log.steps.iter().map(leaders_of).chain([pending]);
    for (index, leaders) in logged.enumerate() {
        if let Some(leader) = leaders.iter().find(|leader| !known(leader)) {
            return Err(TrackError {
                step: index,
                message: format!("unknown leader id {}", leader.0),
            });
        }
    }
    Ok(())
}

/// Every leader a step names.
fn leaders_of(step: &Step) -> Vec<LeaderId> {
    let named = |plays: &[LeaderPlay]| plays.iter().filter_map(|play| play.leader).collect();
    match step {
        Step::Draft { hand, keep } => hand.iter().copied().chain(*keep).collect(),
        Step::Recruit { hand, plays, drawn } => hand
            .iter()
            .chain(drawn)
            .copied()
            .chain(named(plays))
            .collect(),
        Step::LeaderPower { plays } => named(plays),
        Step::Turn { drawn, .. } => drawn.clone(),
        Step::DiscardBuild { .. } | Step::Choose { .. } => Vec::new(),
    }
}

/// Assign every position of every draft hand.
pub fn solve_draft(state: &GameState, log: &Log) -> Result<Draft, TrackError> {
    let players = state.num_players();
    let sightings = read_draft(state, log)?;
    let kept = kept_unseen(state, log)?;
    let drawn = viewer_draws(log);
    let mut excluded = vec![false; state.leaders.count()];
    for &(_, leader) in &kept {
        excluded[leader.0 as usize] = true;
    }
    for leader in sightings.iter().flatten().flat_map(|seen| &seen.leaders) {
        excluded[leader.0 as usize] = true;
    }
    for leader in &drawn {
        excluded[leader.0 as usize] = true;
    }
    let pool: Vec<usize> = deck(state)
        .into_iter()
        .map(|leader| leader.0 as usize)
        .filter(|&id| !excluded[id])
        .collect();
    let mut candidates = vec![Vec::new(); players * DRAFT_ROUNDS];
    for (chain, seen) in sightings.iter().enumerate() {
        chain_candidates(state, chain, seen, &pool, &mut candidates)?;
    }
    for &(position, leader) in &kept {
        candidates[position] = vec![leader.0 as usize];
    }
    let mut seen = vec![false; state.leaders.count()];
    for leader in sightings
        .iter()
        .flatten()
        .flat_map(|sighting| &sighting.leaders)
    {
        seen[leader.0 as usize] = true;
    }
    let (required, preferred) = owned_leaders(state, log, &drawn, &seen, &mut candidates)?;
    let mut matching = Matching::new(candidates, state.leaders.count());
    for &(leader, seat, step) in &required {
        if !matching.place_leader(leader.0 as usize) {
            return Err(TrackError {
                step,
                message: format!(
                    "seat {seat} cannot hold {}: the draft hands you logged put it elsewhere",
                    state.leader_def(leader).name
                ),
            });
        }
    }
    for (room, leaders) in preferred {
        let mut placed = 0;
        for leader in leaders {
            let id = leader.0 as usize;
            if placed < room && matching.place_leader(id) {
                placed += 1;
            } else {
                // The Roma seat draws it from the box instead.
                matching.forbid(id);
            }
        }
    }
    for position in 0..players * DRAFT_ROUNDS {
        if !matching.fill_position(position) {
            return Err(TrackError {
                step: log.steps.len().min(DRAFT_ROUNDS).saturating_sub(1),
                message: "the draft hands you logged do not fit together".into(),
            });
        }
    }
    let draft = (0..players)
        .map(|chain| {
            std::array::from_fn(|round| {
                let leader = matching.leader_at[chain * DRAFT_ROUNDS + round];
                LeaderId(leader.expect("every position is filled") as u32)
            })
        })
        .collect();
    Ok(draft)
}

/// One draft hand the viewer saw: a chain's leaders from `round` on, and
/// the one the viewer kept (`None` for the hand now being picked from).
struct Sighting {
    round: usize,
    leaders: Vec<LeaderId>,
    keep: Option<LeaderId>,
    step: usize,
}

/// The viewer's draft hands, by chain and then by round.
fn read_draft(state: &GameState, log: &Log) -> Result<Vec<Vec<Sighting>>, TrackError> {
    let players = state.num_players();
    let mut seen = Vec::new();
    for (index, step) in log.steps.iter().enumerate() {
        let fail = |message: &str| TrackError {
            step: index,
            message: message.into(),
        };
        match step {
            Step::Draft { hand, keep } if index < DRAFT_ROUNDS => match keep {
                Some(_) if hand.is_empty() => {} // see `kept_unseen`
                Some(keep) => seen.push(Sighting {
                    round: index,
                    leaders: hand.clone(),
                    keep: Some(*keep),
                    step: index,
                }),
                None if log.leaders_unseen && hand.is_empty() => {}
                None => return Err(fail("which leader did you keep?")),
            },
            Step::Draft { .. } => return Err(fail("the leader draft has four rounds")),
            _ if index < DRAFT_ROUNDS => {
                return Err(fail(
                    "the leader draft comes first: keep a leader each round",
                ));
            }
            _ => {}
        }
    }
    if let (true, Some(hand)) = (log.steps.len() < DRAFT_ROUNDS, &log.leader_hand) {
        seen.push(Sighting {
            round: log.steps.len(),
            leaders: hand.clone(),
            keep: None,
            step: log.steps.len(),
        });
    }
    let in_deck = deck(state);
    let mut chains: Vec<Vec<Sighting>> = (0..players).map(|_| Vec::new()).collect();
    for sighting in seen {
        check_sighting(state, &sighting, &in_deck).map_err(|message| TrackError {
            step: sighting.step,
            message,
        })?;
        chains[(log.viewer as usize + sighting.round) % players].push(sighting);
    }
    Ok(chains)
}

/// Rounds the viewer logged only the kept leader of, with an empty hand: the
/// draft position each fills, and the leader.
fn kept_unseen(state: &GameState, log: &Log) -> Result<Vec<(usize, LeaderId)>, TrackError> {
    let players = state.num_players();
    let in_deck = deck(state);
    let mut kept: Vec<(usize, LeaderId)> = Vec::new();
    for (round, step) in log.steps.iter().enumerate().take(DRAFT_ROUNDS) {
        let Step::Draft {
            hand,
            keep: Some(keep),
        } = step
        else {
            continue;
        };
        if !hand.is_empty() {
            continue;
        }
        let fail = |problem: &str| TrackError {
            step: round,
            message: format!("{} {problem}", state.leader_def(*keep).name),
        };
        if !in_deck.contains(keep) {
            return Err(fail("is not in the Leaders deck"));
        }
        if kept.iter().any(|(_, leader)| leader == keep) {
            return Err(fail("was kept twice"));
        }
        let chain = (log.viewer as usize + round) % players;
        kept.push((chain * DRAFT_ROUNDS + round, *keep));
    }
    Ok(kept)
}

fn check_sighting(state: &GameState, seen: &Sighting, deck: &[LeaderId]) -> Result<(), String> {
    let name = |leader: &LeaderId| state.leader_def(*leader).name;
    let size = DRAFT_ROUNDS - seen.round;
    if seen.leaders.len() != size {
        return Err(format!(
            "the draft hand in round {} holds {size} leaders, not {}",
            seen.round + 1,
            seen.leaders.len()
        ));
    }
    for (index, leader) in seen.leaders.iter().enumerate() {
        if !deck.contains(leader) {
            return Err(format!("{} is not in the Leaders deck", name(leader)));
        }
        if seen.leaders[..index].contains(leader) {
            return Err(format!("{} is in the draft hand twice", name(leader)));
        }
    }
    match seen.keep {
        Some(keep) if !seen.leaders.contains(&keep) => Err(format!(
            "you kept {}, which the hand does not hold",
            name(&keep)
        )),
        _ => Ok(()),
    }
}

/// The leaders each position of `chain` may hold, from its sightings.
fn chain_candidates(
    state: &GameState,
    chain: usize,
    seen: &[Sighting],
    pool: &[usize],
    candidates: &mut [Vec<usize>],
) -> Result<(), TrackError> {
    let name = |leader: &LeaderId| state.leader_def(*leader).name;
    let first = seen.first().map_or(DRAFT_ROUNDS, |sighting| sighting.round);
    for round in 0..first {
        candidates[chain * DRAFT_ROUNDS + round] = pool.to_vec();
    }
    for (index, sighting) in seen.iter().enumerate() {
        let later = seen.get(index + 1);
        let until = later.map_or(DRAFT_ROUNDS, |later| later.round);
        // The positions up to the next sighting share what left the hand.
        let mut segment = sighting.leaders.clone();
        if let Some(later) = later {
            if let Some(extra) = later.leaders.iter().find(|l| !segment.contains(l)) {
                return Err(TrackError {
                    step: later.step,
                    message: format!(
                        "the draft hand in round {} holds {}, which the same hand in round {} did not",
                        later.round + 1,
                        name(extra),
                        sighting.round + 1
                    ),
                });
            }
            segment.retain(|leader| !later.leaders.contains(leader));
        }
        let mut free = sighting.round..until;
        if let Some(keep) = sighting.keep {
            if !segment.contains(&keep) {
                let later = later.expect("a kept leader left the hand unless seen again");
                return Err(TrackError {
                    step: later.step,
                    message: format!(
                        "you kept {} in round {}, but it came back in round {}",
                        name(&keep),
                        sighting.round + 1,
                        later.round + 1
                    ),
                });
            }
            candidates[chain * DRAFT_ROUNDS + sighting.round] = vec![keep.0 as usize];
            segment.retain(|&leader| leader != keep);
            free.start += 1;
        }
        let ids: Vec<usize> = segment.iter().map(|leader| leader.0 as usize).collect();
        for round in free {
            candidates[chain * DRAFT_ROUNDS + round] = ids.clone();
        }
    }
    Ok(())
}

/// Leaders other seats recruited face up: each may only fill a position
/// its seat kept. Returns the ones the draft must hold, with the seat and
/// step that showed them, and for each Roma seat the ones it may have drawn
/// instead, with how many of those its draft has room for.
#[allow(clippy::type_complexity)]
fn owned_leaders(
    state: &GameState,
    log: &Log,
    drawn: &[LeaderId],
    seen: &[bool],
    candidates: &mut [Vec<usize>],
) -> Result<
    (
        Vec<(LeaderId, PlayerId, usize)>,
        Vec<(usize, Vec<LeaderId>)>,
    ),
    TrackError,
> {
    let players = state.num_players();
    let mut required = Vec::new();
    let mut boxable: Vec<Vec<LeaderId>> = vec![Vec::new(); players];
    let mut owner: Vec<Option<PlayerId>> = vec![None; state.leaders.count()];
    let draws: Vec<Option<usize>> = (0..players as PlayerId)
        .map(|seat| draw_step(state, log, seat))
        .collect();
    for (step, seat, leader) in revealed(log, players) {
        if log.sees_leaders_of(seat) {
            continue;
        }
        let name = state.leader_def(leader).name;
        if drawn.contains(&leader) {
            return Err(TrackError {
                step,
                message: format!("seat {seat} recruited {name}, which you drew"),
            });
        }
        match owner[leader.0 as usize] {
            Some(earlier) if earlier == seat => continue,
            Some(earlier) => {
                return Err(TrackError {
                    step,
                    message: format!("seat {seat} recruited {name}, which seat {earlier} holds"),
                });
            }
            None => owner[leader.0 as usize] = Some(seat),
        }
        for (position, allowed) in candidates.iter_mut().enumerate() {
            let (chain, round) = (position / DRAFT_ROUNDS, position % DRAFT_ROUNDS);
            if keeper(chain, round, players) != seat as usize {
                allowed.retain(|&id| id != leader.0 as usize);
            }
        }
        let after_draw = draws[seat as usize].is_some_and(|draw| draw < step);
        if after_draw && !seen[leader.0 as usize] {
            boxable[seat as usize].push(leader);
        } else {
            required.push((leader, seat, step));
        }
    }
    let preferred = boxable
        .into_iter()
        .enumerate()
        .filter(|(_, leaders)| !leaders.is_empty())
        .map(|(seat, leaders)| {
            let draw = draws[seat].expect("only a seat that draws has leaders from the box");
            let owned = required.iter().filter(|r| r.1 as usize == seat).count();
            let hidden = face_down_until(log, seat as PlayerId, draw);
            (DRAFT_ROUNDS.saturating_sub(owned + hidden), leaders)
        })
        .collect();
    Ok((required, preferred))
}

/// The seat that keeps position `round` of chain `chain`.
fn keeper(chain: usize, round: usize, players: usize) -> usize {
    (chain + players - round % players) % players
}

/// The step on which `seat` draws leaders from the box (Roma, Night): the
/// wonder play that builds its drawing stage, if the log has one. Stages
/// are built in order, so it is the seat's play of that stage's number.
fn draw_step(state: &GameState, log: &Log, seat: PlayerId) -> Option<usize> {
    let wonder = state.wonder_def(state.player(seat).wonder);
    let stage = wonder.stages.iter().position(|stage| {
        stage
            .effects
            .iter()
            .any(|effect| matches!(effect, Effect::DrawLeaders(_)))
    })?;
    let wonder_plays = log.steps.iter().enumerate().flat_map(|(index, step)| {
        let card_plays = match step {
            Step::Turn { plays, .. } => plays
                .iter()
                .filter(|play| play.seat == seat && matches!(play.kind, PlayKind::Wonder { .. }))
                .count(),
            _ => 0,
        };
        let leader_plays = leader_plays(step)
            .iter()
            .filter(|play| play.seat == seat && matches!(play.kind, LeaderPlayKind::Wonder { .. }))
            .count();
        std::iter::repeat_n(index, card_plays + leader_plays)
    });
    wonder_plays.into_iter().nth(stage)
}

/// How many leaders `seat` played face down up to and including step
/// `until`.
fn face_down_until(log: &Log, seat: PlayerId, until: usize) -> usize {
    log.steps[..=until]
        .iter()
        .flat_map(leader_plays)
        .filter(|play| play.seat == seat && play.leader.is_none())
        .count()
}

/// `(step, seat, leader)` for every leader recruited face up.
fn revealed(log: &Log, players: usize) -> impl Iterator<Item = (usize, PlayerId, LeaderId)> + '_ {
    log.steps
        .iter()
        .enumerate()
        .flat_map(|(index, step)| leader_plays(step).iter().map(move |play| (index, play)))
        .filter(move |(_, play)| {
            play.kind == LeaderPlayKind::Recruit && (play.seat as usize) < players
        })
        .filter_map(|(index, play)| play.leader.map(|leader| (index, play.seat, leader)))
}

fn leader_plays(step: &Step) -> &[LeaderPlay] {
    match step {
        Step::Recruit { plays, .. } | Step::LeaderPower { plays } => plays,
        _ => &[],
    }
}

/// Leaders the viewer drew from the box (Roma, Night): no draft hand held
/// them.
fn viewer_draws(log: &Log) -> Vec<LeaderId> {
    log.steps.iter().flat_map(drawn_on).copied().collect()
}

/// The leaders the viewer logged drawing on `step`.
fn drawn_on(step: &Step) -> &[LeaderId] {
    match step {
        Step::Turn { drawn, .. } | Step::Recruit { drawn, .. } => drawn,
        _ => &[],
    }
}

/// `(step, hand)` for every hand the viewer logged at a recruitment,
/// including the one now being played.
fn recruit_hands(log: &Log) -> impl Iterator<Item = (usize, &[LeaderId])> {
    let logged = log
        .steps
        .iter()
        .enumerate()
        .filter_map(|(index, step)| match step {
            Step::Recruit { hand, .. } => Some((index, hand.as_slice())),
            _ => None,
        });
    let pending = log
        .leader_hand
        .as_deref()
        .filter(|_| log.steps.len() >= DRAFT_ROUNDS)
        .map(|hand| (log.steps.len(), hand));
    logged.chain(pending)
}

/// The leaders of the Leaders deck: the standard ones, with the Expert ones
/// when they are in play, without Cities'.
pub fn deck(state: &GameState) -> Vec<LeaderId> {
    let expert = state.config.expansions.expert_leaders;
    let in_deck = |expansion: &str| expansion.is_empty() || expert && expansion == "leaders-expert";
    state
        .leaders
        .all()
        .iter()
        .filter(|def| !def.name.is_empty() && in_deck(def.expansion))
        .map(|def| def.id)
        .collect()
}

/// A matching of draft positions to leaders. Augmenting paths keep every
/// matched leader matched, so the leaders placed first stay placed while
/// the positions are filled.
struct Matching {
    /// Leader ids each position may hold, lowest first.
    candidates: Vec<Vec<usize>>,
    /// Positions each leader may fill.
    positions: Vec<Vec<usize>>,
    leader_at: Vec<Option<usize>>,
    position_of: Vec<Option<usize>>,
}

impl Matching {
    fn new(mut candidates: Vec<Vec<usize>>, leaders: usize) -> Matching {
        let mut positions = vec![Vec::new(); leaders];
        for (position, allowed) in candidates.iter_mut().enumerate() {
            allowed.sort_unstable();
            for &leader in allowed.iter() {
                positions[leader].push(position);
            }
        }
        Matching {
            leader_at: vec![None; candidates.len()],
            position_of: vec![None; leaders],
            candidates,
            positions,
        }
    }

    /// Keep an unplaced leader out of every position.
    fn forbid(&mut self, leader: usize) {
        assert!(
            self.position_of[leader].is_none(),
            "a placed leader stays placed"
        );
        for &position in &self.positions[leader] {
            self.candidates[position].retain(|&id| id != leader);
        }
        self.positions[leader].clear();
    }

    fn place_leader(&mut self, leader: usize) -> bool {
        if self.position_of[leader].is_some() {
            return true;
        }
        let mut seen = vec![false; self.leader_at.len()];
        self.augment_from_leader(leader, &mut seen)
    }

    fn fill_position(&mut self, position: usize) -> bool {
        if self.leader_at[position].is_some() {
            return true;
        }
        let mut seen = vec![false; self.position_of.len()];
        self.augment_from_position(position, &mut seen)
    }

    /// Kuhn's augmenting path from a leader. The recursion visits each
    /// position at most once, so its depth is at most 28.
    fn augment_from_leader(&mut self, leader: usize, seen: &mut [bool]) -> bool {
        for index in 0..self.positions[leader].len() {
            let position = self.positions[leader][index];
            if seen[position] {
                continue;
            }
            seen[position] = true;
            let free = match self.leader_at[position] {
                None => true,
                Some(other) => self.augment_from_leader(other, seen),
            };
            if free {
                self.leader_at[position] = Some(leader);
                self.position_of[leader] = Some(position);
                return true;
            }
        }
        false
    }

    /// Kuhn's augmenting path from a position; each leader is visited at
    /// most once.
    fn augment_from_position(&mut self, position: usize, seen: &mut [bool]) -> bool {
        for index in 0..self.candidates[position].len() {
            let leader = self.candidates[position][index];
            if seen[leader] {
                continue;
            }
            seen[leader] = true;
            let free = match self.position_of[leader] {
                None => true,
                Some(other) => self.augment_from_position(other, seen),
            };
            if free {
                self.leader_at[position] = Some(leader);
                self.position_of[leader] = Some(position);
                return true;
            }
        }
        false
    }
}

/// Deal the solved draft in place of the random one; the rest of the deck
/// stays in the box.
pub fn deal_draft(state: &mut GameState, draft: &Draft) {
    let dealt: Vec<LeaderId> = draft.iter().flatten().copied().collect();
    let undealt = deck(state)
        .into_iter()
        .filter(|leader| !dealt.contains(leader))
        .collect();
    // The random deal this replaces was never seen.
    for player in &mut state.players {
        player.leaders_seen = 0;
    }
    state.give_leader_drafts(draft.iter().map(|chain| chain.to_vec()).collect());
    state.leader_box = undealt;
}

/// Replay a step outside an age's turns: a draft round, a recruitment, a
/// leader power, or Solomon's build from the discard pile.
pub fn replay_between(
    state: &mut GameState,
    log: &Log,
    draft: &Draft,
    index: usize,
) -> Result<(), String> {
    match &log.steps[index] {
        Step::Draft { .. } => draft_round(state, draft),
        Step::Recruit { hand, plays, .. } => {
            let GamePhase::LeaderRecruitment { .. } = state.phase else {
                return Err(expected_step(state));
            };
            if log.sees_leaders_of(log.viewer) {
                check_hand(state, log.viewer, hand)?;
            }
            leader_step(state, log, index, plays)
        }
        Step::LeaderPower { plays } => power(state, log, index, plays),
        Step::DiscardBuild { seat, card } => {
            play_discard_build(state, *seat, *card, &mut Vec::new())
        }
        Step::Choose { picks } => super::choose(state, picks),
        Step::Turn { .. } => Err(expected_step(state)),
    }
}

/// Every seat keeps the leader the solved draft gives it this round.
fn draft_round(state: &mut GameState, draft: &Draft) -> Result<(), String> {
    let GamePhase::LeaderDraft { round } = state.phase else {
        return Err(expected_step(state));
    };
    let players = state.num_players();
    let round = round as usize;
    let joint: Vec<LeaderPlayerAction> = (0..players)
        .map(|seat| LeaderPlayerAction {
            player: seat as PlayerId,
            action: LeaderRecruitAction::Keep {
                leader: draft[(seat + round) % players][round],
            },
        })
        .collect();
    advance_leader_recruitment(state, &joint)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Replay a leader power: Roma recruits, Abu Simbel entombs.
pub fn power(
    state: &mut GameState,
    log: &Log,
    index: usize,
    plays: &[LeaderPlay],
) -> Result<(), String> {
    let GamePhase::LeaderPower { .. } = state.phase else {
        return Err(expected_step(state));
    };
    leader_step(state, log, index, plays)
}

/// The joint leader action of a recruitment or power, played.
fn leader_step(
    state: &mut GameState,
    log: &Log,
    index: usize,
    plays: &[LeaderPlay],
) -> Result<(), String> {
    let players = state.num_players();
    if let Some(play) = plays.iter().find(|play| play.seat as usize >= players) {
        return Err(format!("seat {} is not at the table", play.seat));
    }
    let mut joint = Vec::with_capacity(plays.len());
    for seat in 0..players as PlayerId {
        let legal = leader_legal_actions(state, seat);
        let mine: Vec<&LeaderPlay> = plays.iter().filter(|play| play.seat == seat).collect();
        match (legal.is_empty(), mine.as_slice()) {
            (true, []) => {}
            (true, [_, ..]) => return Err(format!("seat {seat} has no leader to play")),
            (false, []) => return Err(format!("seat {seat}'s leader play is missing")),
            (false, [_, _, ..]) => return Err(format!("seat {seat} played two leaders")),
            (false, [play]) => {
                let leader = played_leader(state, log, index, play)?;
                let action = find_leader_action(&legal, play, leader)
                    .ok_or_else(|| no_leader_action(state, play, leader))?;
                joint.push(LeaderPlayerAction {
                    player: seat,
                    action,
                });
            }
        }
    }
    play_settled(state, log, index, |state| {
        let before = hands(state);
        advance_leader_recruitment(state, &joint).map_err(|e| e.to_string())?;
        patch_draws(state, &before, log, index)
    })
}

/// Play step `index` with `play`. The engine opens Roma's recruit power
/// when the seat can afford a leader it holds. When the log's next step
/// shows no power came, the seat could afford none of its leaders: swap
/// the hidden ones it could afford for leaders from the box it cannot, and
/// play the step again.
pub fn play_settled(
    state: &mut GameState,
    log: &Log,
    index: usize,
    play: impl Fn(&mut GameState) -> Result<(), String>,
) -> Result<(), String> {
    let before = state.clone();
    play(state)?;
    let GamePhase::LeaderPower { .. } = state.phase else {
        return Ok(());
    };
    match log.steps.get(index + 1) {
        // A log that ends here leaves the power open; the next step settles it.
        None | Some(Step::LeaderPower { .. }) => return Ok(()),
        Some(_) => {}
    }
    let mut retry = before;
    for seat in 0..state.num_players() as PlayerId {
        let player = state.player(seat);
        if player.entombs_pending > 0 {
            return Err(format!(
                "seat {seat} entombs a recruited leader after this step"
            ));
        }
        if player.leader_recruits_pending > 0 {
            swap_affordable(state, &mut retry, log, index, seat)?;
        }
    }
    *state = retry;
    play(state)
}

/// In `retry`, replace each leader `seat` holds and could afford after step
/// `index` (as `state` shows) with a leader from the box it cannot afford
/// and no one is known to hold.
fn swap_affordable(
    state: &GameState,
    retry: &mut GameState,
    log: &Log,
    index: usize,
    seat: PlayerId,
) -> Result<(), String> {
    let coins = state.player(seat).coins;
    let affordable = |leader: &LeaderId| leader_cost(state, seat, *leader) <= coins;
    let known = known_leaders(log, index);
    let held: Vec<LeaderId> = state.player(seat).leader_hand.clone();
    let mut spares = state
        .leader_box
        .iter()
        .filter(|leader| !affordable(leader) && !known.contains(leader))
        // Before Age III the step itself returns other seats' last leaders.
        .filter(|leader| retry.leader_box.contains(leader))
        .copied()
        .collect::<Vec<_>>();
    spares.sort_by_key(|leader| leader.0);
    let mut spares = spares.into_iter();
    for leader in held.iter().filter(|leader| affordable(leader)) {
        let name = state.leader_def(*leader).name;
        let seen = log.sees_leaders_of(seat) || known.contains(leader);
        let spare = match (seen, spares.next()) {
            (false, Some(spare)) => spare,
            _ => {
                return Err(format!(
                    "seat {seat} can afford {name}, so it recruits a leader after this step"
                ));
            }
        };
        let player = retry.player_mut(seat);
        let at = player.leader_hand.iter().position(|l| l == leader);
        player.leader_hand[at.expect("the seat held it before the step")] = spare;
        let at = retry.leader_box.iter().position(|&l| l == spare);
        retry.leader_box[at.expect("the spare is in the box")] = *leader;
    }
    Ok(())
}

/// Leaders the log ties to a seat: every one the viewer saw in its draft
/// hands, recruitment hands and draws, and every one recruited after step
/// `index`.
fn known_leaders(log: &Log, index: usize) -> Vec<LeaderId> {
    let mut known: Vec<LeaderId> = log
        .steps
        .iter()
        .flat_map(|step| match step {
            Step::Draft { hand, .. } | Step::Recruit { hand, .. } => hand.as_slice(),
            _ => &[],
        })
        .chain(log.steps.iter().filter_map(|step| match step {
            Step::Draft { keep, .. } => keep.as_ref(),
            _ => None,
        }))
        .chain(log.steps.iter().flat_map(drawn_on))
        .chain(log.leader_hand.iter().flatten())
        .copied()
        .collect();
    known.extend(
        revealed(log, usize::MAX)
            .filter(|&(step, _, _)| step > index)
            .map(|(_, _, leader)| leader),
    );
    known
}

/// The leader `play` names, or for one played face down, a leader its seat
/// holds and does not recruit later.
fn played_leader(
    state: &GameState,
    log: &Log,
    index: usize,
    play: &LeaderPlay,
) -> Result<LeaderId, String> {
    let seat = play.seat;
    match (play.leader, play.kind) {
        (Some(leader), _) => Ok(leader),
        (None, LeaderPlayKind::Recruit) => {
            Err(format!("seat {seat} recruited a leader: which one?"))
        }
        (None, LeaderPlayKind::Entomb) => Err(format!("seat {seat} entombed a leader: which one?")),
        (None, LeaderPlayKind::Wonder { .. } | LeaderPlayKind::Discard) => {
            // Prefer a leader the seat does not recruit later.
            let later = recruited_after(log, seat, index);
            state
                .player(seat)
                .leader_hand
                .iter()
                .min_by_key(|leader| (later.contains(leader), leader.0))
                .copied()
                .ok_or_else(|| format!("seat {seat} has no leader in hand"))
        }
    }
}

/// Leaders `seat` recruits face up after step `index`.
fn recruited_after(log: &Log, seat: PlayerId, index: usize) -> Vec<LeaderId> {
    revealed(log, usize::MAX)
        .filter(|&(step, by, _)| step > index && by == seat)
        .map(|(_, _, leader)| leader)
        .collect()
}

/// The legal leader action that matches `play` of `leader`.
fn find_leader_action(
    legal: &[LeaderRecruitAction],
    play: &LeaderPlay,
    leader: LeaderId,
) -> Option<LeaderRecruitAction> {
    let coins = |left: u16, right: u16| left == play.coins_left && right == play.coins_right;
    legal
        .iter()
        .find(|action| match (play.kind, action) {
            (LeaderPlayKind::Recruit, LeaderRecruitAction::Recruit { leader: l })
            | (LeaderPlayKind::Discard, LeaderRecruitAction::Discard { leader: l })
            | (LeaderPlayKind::Entomb, LeaderRecruitAction::Entomb { leader: l }) => *l == leader,
            (
                LeaderPlayKind::Wonder { option, joins },
                LeaderRecruitAction::BuildWonderWithLeader {
                    leader: l,
                    option: o,
                    payment,
                    naval: false,
                    edifice,
                    ..
                },
            ) => {
                *l == leader
                    && *o == option
                    && *edifice == joins
                    && coins(payment.coins_left, payment.coins_right)
            }
            _ => false,
        })
        .cloned()
}

fn no_leader_action(state: &GameState, play: &LeaderPlay, leader: LeaderId) -> String {
    let seat = play.seat;
    let name = state.leader_def(leader).name;
    let player = state.player(seat);
    let held = match play.kind {
        LeaderPlayKind::Entomb => player.recruited_leaders.contains(&leader),
        _ => player.leader_hand.contains(&leader),
    };
    match play.kind {
        LeaderPlayKind::Entomb if !held => format!("seat {seat} has not recruited {name}"),
        _ if !held => format!("seat {seat} cannot hold {name} now"),
        LeaderPlayKind::Recruit => format!(
            "seat {seat} cannot afford {name}: it costs {}",
            leader_cost(state, seat, leader)
        ),
        LeaderPlayKind::Wonder { .. } => format!(
            "seat {seat} cannot build a wonder stage paying {} left and {} right",
            play.coins_left, play.coins_right
        ),
        LeaderPlayKind::Discard => format!("seat {seat} cannot sell {name}"),
        LeaderPlayKind::Entomb => format!("seat {seat} cannot entomb {name} now"),
    }
}

/// Every seat's leaders in hand, to spot the ones a step draws.
pub fn hands(state: &GameState) -> Vec<Vec<LeaderId>> {
    state
        .players
        .iter()
        .map(|player| player.leader_hand.clone())
        .collect()
}

/// Replace the leaders the engine drew at random from the box (Roma,
/// Night) on step `index` with the ones the log implies: for the viewer, the
/// ones they logged; for another seat, the leaders it recruits later, then
/// any no one needs later.
pub fn patch_draws(
    state: &mut GameState,
    before: &[Vec<LeaderId>],
    log: &Log,
    index: usize,
) -> Result<(), String> {
    let logged = drawn_on(&log.steps[index]);
    for seat in 0..state.num_players() {
        let hand = &state.players[seat].leader_hand;
        let drawn: Vec<LeaderId> = hand
            .iter()
            .filter(|leader| !before[seat].contains(leader))
            .copied()
            .collect();
        let viewer = log.sees_leaders_of(seat as PlayerId);
        if viewer && drawn.len() != logged.len() {
            return Err(format!(
                "you drew {} leaders here, not {}",
                drawn.len(),
                logged.len()
            ));
        }
        if drawn.is_empty() {
            continue;
        }
        state.players[seat]
            .leader_hand
            .retain(|leader| !drawn.contains(leader));
        state.leader_box.extend(&drawn);
        let wanted = if viewer {
            logged.to_vec()
        } else {
            hidden_draws(state, log, index, seat as PlayerId, drawn.len())
        };
        for leader in wanted {
            let Some(at) = state.leader_box.iter().position(|&l| l == leader) else {
                return Err(format!(
                    "seat {seat} drew {}, but it is not in the box",
                    state.leader_def(leader).name
                ));
            };
            state.leader_box.swap_remove(at);
            state.players[seat].leader_hand.push(leader);
        }
    }
    Ok(())
}

/// The `count` leaders another seat draws on step `index`: the ones it
/// recruits later, then ones that no seat recruits and the viewer does not
/// hold later.
fn hidden_draws(
    state: &GameState,
    log: &Log,
    index: usize,
    seat: PlayerId,
    count: usize,
) -> Vec<LeaderId> {
    let hand = &state.player(seat).leader_hand;
    let mut reserved: Vec<LeaderId> = revealed(log, usize::MAX)
        .filter(|&(step, _, _)| step > index)
        .map(|(_, _, leader)| leader)
        .collect();
    reserved.extend(log.steps.iter().skip(index + 1).flat_map(drawn_on));
    reserved.extend(
        recruit_hands(log)
            .filter(|&(step, _)| step > index)
            .flat_map(|(_, hand)| hand.iter().copied()),
    );
    let mut boxed = state.leader_box.clone();
    boxed.sort_by_key(|leader| leader.0);
    let mut wanted: Vec<LeaderId> = recruited_after(log, seat, index)
        .into_iter()
        .filter(|leader| !hand.contains(leader) && boxed.contains(leader))
        .take(count)
        .collect();
    let (free, kept): (Vec<LeaderId>, Vec<LeaderId>) = boxed
        .into_iter()
        .filter(|leader| !wanted.contains(leader))
        .partition(|leader| !reserved.contains(leader));
    let missing = count - wanted.len();
    wanted.extend(free.into_iter().chain(kept).take(missing));
    wanted
}

/// The viewer's logged leaders must be the ones they hold.
fn check_hand(state: &GameState, viewer: PlayerId, logged: &[LeaderId]) -> Result<(), String> {
    let sorted = |leaders: &[LeaderId]| {
        let mut ids: Vec<u32> = leaders.iter().map(|leader| leader.0).collect();
        ids.sort_unstable();
        ids
    };
    let held = &state.player(viewer).leader_hand;
    if sorted(held) == sorted(logged) {
        return Ok(());
    }
    let names = |leaders: &[LeaderId]| {
        let mut names: Vec<&str> = leaders
            .iter()
            .map(|leader| state.leader_def(*leader).name)
            .collect();
        names.sort_unstable();
        if names.is_empty() {
            "no leaders".to_string()
        } else {
            names.join(", ")
        }
    };
    Err(format!(
        "you hold {} here, not {}",
        names(held),
        names(logged)
    ))
}

/// The viewer's pending leaders must fit the step now being played.
pub fn check_pending(state: &GameState, log: &Log) -> Result<(), String> {
    let Some(hand) = &log.leader_hand else {
        return Ok(());
    };
    match state.phase {
        // The draft hand was solved as a sighting.
        GamePhase::LeaderDraft { .. } => Ok(()),
        GamePhase::LeaderRecruitment { .. } => check_hand(state, log.viewer, hand),
        _ => Err("no leader draft or recruitment comes next".into()),
    }
}
