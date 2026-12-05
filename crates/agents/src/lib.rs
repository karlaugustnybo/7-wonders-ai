//! Baseline agents (spec section 36): random, greedy, and heuristic.
//!
//! These exist before any ML: for engine fuzzing, benchmark baselines, and to
//! detect obviously weak trained policies later. The random agent is the
//! primary fuzzing tool; greedy/heuristic provide progressively stronger
//! reference opponents.

use engine::actions::{Action, LeaderRecruitAction};
use engine::effects::Effect;
use engine::leaders::LeaderEffect;
use engine::payment::PaymentPlan;
use engine::rng::RngState;
use engine::state::GameState;
use engine::types::{Age, CardColor, CardId, PlayerId};

/// An agent picks one legal action for `player` given the current state.
pub trait Agent: Send {
    fn choose(&mut self, state: &GameState, player: PlayerId, legal: &[Action]) -> Action;
    fn name(&self) -> &'static str;

    /// Choose a leader-recruitment action during the Leader Recruitment phase.
    /// Default: random selection.
    fn choose_leader_action(
        &mut self,
        _state: &GameState,
        _player: PlayerId,
        legal: &[LeaderRecruitAction],
    ) -> LeaderRecruitAction {
        let i = self.rng_index(legal.len());
        legal[i].clone()
    }

    /// Internal: generate a random index. Overridden by `RandomAgent`; others
    /// don't need it.
    fn rng_index(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            // Fallback deterministic split for non-random agents.
            0
        }
    }
}

// ---- Random agent --------------------------------------------------------

/// Chooses uniformly among legal actions. Used for fuzzing and as a baseline.
pub struct RandomAgent {
    pub rng: RngState,
}

impl RandomAgent {
    pub fn new(seed: u64) -> RandomAgent {
        RandomAgent {
            rng: RngState::from_seed(seed),
        }
    }
    pub fn from_game(rng: &mut RngState) -> RandomAgent {
        RandomAgent {
            rng: RngState::from_seed(rng.next_u64()),
        }
    }
}

impl Agent for RandomAgent {
    fn choose(&mut self, _state: &GameState, _player: PlayerId, legal: &[Action]) -> Action {
        let i = self.rng.range(legal.len());
        legal[i].clone()
    }
    fn name(&self) -> &'static str {
        "random"
    }
    fn rng_index(&mut self, n: usize) -> usize {
        self.rng.range(n)
    }
}

// ---- Value estimation helpers (shared by greedy / heuristic) -------------

/// Estimated immediate victory-point value of building `card` for `player`.
fn card_value(state: &GameState, player: PlayerId, card: CardId) -> f32 {
    let p = state.player(player);
    let def = state.card_def(card);
    let mut v = 0.0f32;
    let mut sci = p.science.clone();
    for eff in &def.effects {
        match eff {
            Effect::VictoryPoints(n) => v += *n as f32,
            Effect::Military(n) => v += *n as f32 * 0.8, // ~0.8 VP per shield
            Effect::Coins(n) => v += *n as f32 / 3.0,    // 3 coins ~ 1 VP
            Effect::Science(sym) => {
                let before = engine::science::science_score(&sci) as f32;
                sci.add_symbol(*sym);
                let after = engine::science::science_score(&sci) as f32;
                v += after - before;
            }
            Effect::WildcardScience => {
                let before = engine::science::science_score(&sci) as f32;
                sci.add_wildcard();
                let after = engine::science::science_score(&sci) as f32;
                v += after - before;
            }
            Effect::PointsPer {
                target,
                category,
                multiplier,
            } => {
                // Rough estimate using current counts.
                let seats = engine::apply::target_seats(state, player, *target);
                let mut cnt = 0.0f32;
                for s in seats {
                    cnt += engine::apply::count_category(state, s, *category) as f32;
                }
                v += cnt * (*multiplier as f32);
            }
            Effect::CoinsPer { .. } => v += 1.0, // small immediate coin grant
            _ => {}
        }
    }
    v
}

/// Estimated value of building the next wonder stage for `player`.
fn wonder_stage_value(state: &GameState, player: PlayerId) -> f32 {
    let p = state.player(player);
    let stage = p.wonder_stages.next_stage_index() as usize;
    let wonder = state.wonder_def(p.wonder);
    let mut v = 0.0f32;
    if let Some(s) = wonder.stage(stage) {
        for eff in &s.effects {
            match eff {
                Effect::VictoryPoints(n) => v += *n as f32,
                Effect::Coins(n) => v += *n as f32 / 3.0,
                Effect::Military(n) => v += *n as f32 * 0.8,
                Effect::BuildFromDiscard
                | Effect::PlayLastCard
                | Effect::FreeFirstCardOfEachColor
                | Effect::FreeFirstCardOfEachAge
                | Effect::FreeLastCardOfEachAge => v += 3.0,
                Effect::Produce(_) | Effect::ProduceChoice(_) => v += 1.0,
                Effect::WildcardScience => v += 4.0,
                _ => {}
            }
        }
    }
    v
}

/// Value of an action under the greedy metric (immediate points only).
fn action_value(state: &GameState, player: PlayerId, action: &Action) -> f32 {
    match action {
        Action::BuildCard { card, payment, .. } => {
            // Discount the value by coins spent (opportunity cost).
            net_of_payment(card_value(state, player, *card), payment)
        }
        Action::BuildWonder { payment, .. } => {
            net_of_payment(wonder_stage_value(state, player), payment)
        }
        Action::Discard { .. } => 1.0, // 3 coins ~ 1 VP
        Action::BuildBabelTile { .. } => {
            // Discard a card to build a Babel tile: value is the marginal
            // VP from the next tile built (2 for 1st, 3 for 2nd, 5 for 3rd).
            let built = state.player(player).babel_tiles_built;
            match built {
                0 => 2.0,
                1 => 3.0,
                _ => 5.0,
            }
        }
    }
}

/// Estimated immediate value of a leader-recruitment action.
fn leader_action_value(state: &GameState, player: PlayerId, action: &LeaderRecruitAction) -> f32 {
    match action {
        LeaderRecruitAction::Recruit { leader } => {
            let def = state.leader_def(*leader);
            let cost = if state.player(player).free_leader_recruitment {
                0
            } else {
                def.cost
            };
            let value = leader_value(state, player, &def.effect);
            value - cost as f32 / 3.0 // opportunity cost of coins
        }
        LeaderRecruitAction::Discard { .. } => 1.0, // 3 coins ≈ 1 VP
        LeaderRecruitAction::BuildWonderWithLeader { .. } => {
            // Use the same wonder stage value as card actions.
            wonder_stage_value(state, player)
        }
    }
}

/// Estimated VP value of a leader's effect for `player`.
fn leader_value(state: &GameState, player: PlayerId, effect: &LeaderEffect) -> f32 {
    let p = state.player(player);
    match effect {
        LeaderEffect::Standard(effects) => effects
            .iter()
            .map(|e| match e {
                Effect::VictoryPoints(n) => *n as f32,
                Effect::Military(n) => *n as f32 * 0.8,
                Effect::Coins(n) => *n as f32 / 3.0,
                Effect::Science(sym) => {
                    let mut sci = p.science.clone();
                    let before = engine::science::science_score(&sci) as f32;
                    sci.add_symbol(*sym);
                    let after = engine::science::science_score(&sci) as f32;
                    after - before
                }
                _ => 0.5,
            })
            .sum(),
        LeaderEffect::FlatVp(n) => *n as f32,
        LeaderEffect::VpPerCard {
            category,
            multiplier,
        } => {
            let count = engine::apply::count_category(state, player, *category);
            *multiplier as f32 * count as f32
        }
        LeaderEffect::VpPerWonderStage(n) => *n as f32 * p.wonder_stages.built() as f32,
        LeaderEffect::Science(sym) => {
            let mut sci = p.science.clone();
            let before = engine::science::science_score(&sci) as f32;
            sci.add_symbol(*sym);
            let after = engine::science::science_score(&sci) as f32;
            after - before
        }
        LeaderEffect::FreeLeaderRecruitment => 3.0, // saves coins over future recruitments
        LeaderEffect::FreeGuilds => 4.0,
        _ => 1.0, // default moderate value for other effects
    }
}

// ---- Greedy agent --------------------------------------------------------

/// Picks the action with the highest immediate estimated point gain.
pub struct GreedyAgent;

impl Agent for GreedyAgent {
    fn choose(&mut self, state: &GameState, player: PlayerId, legal: &[Action]) -> Action {
        pick_best(state, player, legal, |a| action_value(state, player, a))
    }
    fn name(&self) -> &'static str {
        "greedy"
    }

    fn choose_leader_action(
        &mut self,
        state: &GameState,
        player: PlayerId,
        legal: &[LeaderRecruitAction],
    ) -> LeaderRecruitAction {
        let mut best = &legal[0];
        let mut best_v = f32::NEG_INFINITY;
        for a in legal {
            let v = leader_action_value(state, player, a);
            if v > best_v {
                best_v = v;
                best = a;
            }
        }
        best.clone()
    }
}

// ---- Heuristic agent ------------------------------------------------------

/// Human-inspired rules (spec section 36): value resources early, encourage
/// science synergies, react to neighbour military, prefer affordable wonder
/// stages. Stronger than greedy but deliberately simple.
pub struct HeuristicAgent;

impl HeuristicAgent {
    fn value(&self, state: &GameState, player: PlayerId, action: &Action) -> f32 {
        let base = action_value(state, player, action);
        let bonus = match action {
            Action::BuildCard { card, .. } => card_bonus(state, player, *card),
            Action::BuildWonder { payment, .. } => wonder_bonus(state, player, payment),
            // Only discard if nothing better; small bonus to keep coins flowing.
            Action::Discard { .. } => 0.1,
            // Building a Babel tile is valuable — end-game VP + rule modification.
            Action::BuildBabelTile { .. } => 1.5,
        };
        base + bonus
    }
}

/// Heuristic bonus for building `card`, on top of its [`card_value`].
fn card_bonus(state: &GameState, player: PlayerId, card: CardId) -> f32 {
    let age = state.age;
    let p = state.player(player);
    // Resource foundation is valuable early.
    match state.card_def(card).color {
        CardColor::Brown | CardColor::Grey => match age {
            Age::I => 1.8,
            Age::II => 0.6,
            Age::III => -0.3,
        },
        CardColor::Green => {
            // Science synergy: commit once symbols accumulate.
            let total: u8 = p.science.counts.iter().sum();
            if total >= 1 {
                2.0 + total as f32 * 0.5
            } else {
                0.5
            }
        }
        CardColor::Red => {
            let left = state.player(state.left(player)).military_strength;
            let right = state.player(state.right(player)).military_strength;
            if p.military_strength < left.max(right) {
                1.6 // catch up
            } else {
                0.3
            }
        }
        CardColor::Yellow => match age {
            Age::I => 1.2, // trading posts / economy
            _ => 0.5,
        },
        CardColor::Blue | CardColor::Purple => match age {
            Age::III => 0.8,
            _ => 0.2,
        },
        _ => 0.0,
    }
}

/// Heuristic bonus for a wonder stage: valuable if affordable.
fn wonder_bonus(state: &GameState, player: PlayerId, payment: &PaymentPlan) -> f32 {
    if payment.is_free() || payment.coins <= state.player(player).coins {
        0.7
    } else {
        0.0
    }
}

/// `value - coins / 3` for a paid action, the same arithmetic as
/// [`action_value`].
fn net_of_payment(value: f32, payment: &PaymentPlan) -> f32 {
    if payment.is_free() {
        value
    } else {
        value - payment.coins as f32 / 3.0
    }
}

impl Agent for HeuristicAgent {
    /// Same choice as maximizing [`HeuristicAgent::value`], but payment
    /// variants share everything except the coin term, and `legal_actions`
    /// lists a card's variants together, so each card and the wonder stage
    /// are valued once.
    fn choose(&mut self, state: &GameState, player: PlayerId, legal: &[Action]) -> Action {
        let mut card_memo: Option<(CardId, f32, f32)> = None;
        let mut stage_value = None;
        let mut best = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, a) in legal.iter().enumerate() {
            let v = match a {
                Action::BuildCard { card, payment, .. } => {
                    let (value, bonus) = match card_memo {
                        Some((c, value, bonus)) if c == *card => (value, bonus),
                        _ => {
                            let value = card_value(state, player, *card);
                            let bonus = card_bonus(state, player, *card);
                            card_memo = Some((*card, value, bonus));
                            (value, bonus)
                        }
                    };
                    net_of_payment(value, payment) + bonus
                }
                Action::BuildWonder { payment, .. } => {
                    let value =
                        *stage_value.get_or_insert_with(|| wonder_stage_value(state, player));
                    net_of_payment(value, payment) + wonder_bonus(state, player, payment)
                }
                _ => self.value(state, player, a),
            };
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        legal[best].clone()
    }
    fn name(&self) -> &'static str {
        "heuristic"
    }

    fn choose_leader_action(
        &mut self,
        state: &GameState,
        player: PlayerId,
        legal: &[LeaderRecruitAction],
    ) -> LeaderRecruitAction {
        let age = state.age;
        let mut best = &legal[0];
        let mut best_v = f32::NEG_INFINITY;
        for a in legal {
            let mut v = leader_action_value(state, player, a);
            // Age-based bonus for recruit actions.
            if let LeaderRecruitAction::Recruit { leader } = a {
                let name = state.leader_def(*leader).name;
                v += match age {
                    Age::I => match name {
                        "Croesus" | "Archimedes" | "Bilkis" | "Maecenas" | "Imhotep" => 2.0,
                        _ => 0.0,
                    },
                    Age::II => match name {
                        "Euclid" | "Ptolemy" | "Pythagoras" | "Caesar" | "Hannibal" => 2.0,
                        _ => 0.0,
                    },
                    Age::III => match name {
                        "Sappho" | "Cleopatra" | "Nefertiti" | "Zenobia" | "Amytis" | "Midas" => {
                            2.0
                        }
                        _ => 0.0,
                    },
                };
            }
            if v > best_v {
                best_v = v;
                best = a;
            }
        }
        best.clone()
    }
}

fn pick_best(
    _state: &GameState,
    _player: PlayerId,
    legal: &[Action],
    value: impl Fn(&Action) -> f32,
) -> Action {
    let mut best = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, a) in legal.iter().enumerate() {
        let v = value(a);
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    legal[best].clone()
}

/// Convenience: build a boxed default agent by name.
pub fn make_agent(name: &str, seed: u64) -> Box<dyn Agent> {
    match name {
        "random" => Box::new(RandomAgent::new(seed)),
        "greedy" => Box::new(GreedyAgent),
        "heuristic" => Box::new(HeuristicAgent),
        _ => Box::new(RandomAgent::new(seed)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use content::BaseContent;
    use engine::actions::legal_actions;
    use engine::rules::setup;
    use engine::types::Seed;

    #[test]
    fn agents_pick_legal_actions() {
        let content = BaseContent::build();
        let state = setup(
            engine::state::GameConfig::standard(3),
            content.cards.clone(),
            content.wonders.clone(),
            Seed(42),
        )
        .unwrap();
        let legal0 = legal_actions(&state, 0);
        assert!(!legal0.is_empty());
        let mut random = RandomAgent::new(7);
        let choice = random.choose(&state, 0, &legal0);
        assert!(legal0.contains(&choice));

        let mut greedy = GreedyAgent;
        let choice = greedy.choose(&state, 0, &legal0);
        assert!(legal0.contains(&choice));

        let mut heur = HeuristicAgent;
        let choice = heur.choose(&state, 0, &legal0);
        assert!(legal0.contains(&choice));
    }
}
