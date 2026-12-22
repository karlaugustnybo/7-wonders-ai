//! Baseline agents (spec section 36): random, greedy, heuristic, and tuned
//! (the heuristic with tuned weights).
//!
//! These exist before any ML: for engine fuzzing, benchmark baselines, and to
//! detect obviously weak trained policies later. The random agent is the
//! primary fuzzing tool; greedy/heuristic provide progressively stronger
//! reference opponents.

mod rollout;
pub mod snapshot;
pub mod tracker;

pub use rollout::{Objective, RolloutAgent, deal_afresh, determinize};

use engine::actions::{Action, LeaderRecruitAction};
use engine::effects::Effect;
use engine::leaders::LeaderEffect;
use engine::payment::PaymentPlan;
use engine::rng::RngState;
use engine::state::GameState;
use engine::types::{Age, CardColor, CardId, PlayerId, StageIndex};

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
fn card_value(state: &GameState, player: PlayerId, card: CardId, w: &HeuristicWeights) -> f32 {
    let p = state.player(player);
    let def = state.card_def(card);
    let mut v = 0.0f32;
    let mut sci = p.science.clone();
    for eff in &def.effects {
        match eff {
            Effect::VictoryPoints(n) => v += *n as f32,
            Effect::Military(n) => v += *n as f32 * w.shield_points,
            Effect::Coins(n) => v += *n as f32 / w.coins_per_point,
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
            Effect::CoinsPer { .. } => v += w.coins_per_flat, // small immediate coin grant
            _ => {}
        }
    }
    v
}

/// Estimated value of building wonder stage `stage` for `player`, taking the
/// `option`-th of the effects it offers.
fn wonder_stage_value(
    state: &GameState,
    player: PlayerId,
    stage: StageIndex,
    option: u8,
    w: &HeuristicWeights,
) -> f32 {
    let wonder = state.wonder_def(state.player(player).wonder);
    let mut v = 0.0f32;
    for eff in wonder.stage_effects(stage as usize, option) {
        match eff {
            Effect::VictoryPoints(n) => v += *n as f32,
            Effect::Coins(n) => v += *n as f32 / w.coins_per_point,
            Effect::Military(n) => v += *n as f32 * w.shield_points,
            Effect::BuildFromDiscard
            | Effect::PlayLastCard
            | Effect::FreeFirstCardOfEachColor
            | Effect::FreeFirstCardOfEachAge
            | Effect::FreeLastCardOfEachAge => v += w.stage_ability,
            Effect::Produce(_) | Effect::ProduceChoice(_) => v += w.stage_production,
            Effect::WildcardScience => v += w.stage_science_wildcard,
            _ => {}
        }
    }
    v
}

/// Value of an action under the greedy metric (immediate points only).
fn action_value(state: &GameState, player: PlayerId, action: &Action, w: &HeuristicWeights) -> f32 {
    match action {
        Action::BuildCard { card, payment, .. } => {
            // Discount the value by coins spent (opportunity cost).
            net_of_payment(card_value(state, player, *card, w), payment, w)
        }
        Action::BuildWonder {
            stage,
            option,
            payment,
            ..
        } => {
            let value = wonder_stage_value(state, player, *stage, *option, w);
            net_of_payment(value, payment, w)
        }
        Action::Discard { .. } => 1.0, // 3 coins ~ 1 VP
        // A free Yellow advance: coins, commercial level or a Tax.
        Action::DiscardForFleet { .. } => 1.0,
        // Picks settle an earlier action's choice; all score alike.
        Action::Choose(_) => 0.0,
        Action::Leader(play) => leader_action_value(state, player, play),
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
        LeaderRecruitAction::Recruit { leader } | LeaderRecruitAction::Keep { leader } => {
            let def = state.leader_def(*leader);
            let cost = engine::actions::leader_cost(state, player, *leader);
            let value = leader_value(state, player, &def.effect);
            value - cost as f32 / 3.0 // opportunity cost of coins
        }
        // Entombing trades the leader's effect for double its cost in points.
        LeaderRecruitAction::Entomb { leader } => {
            let def = state.leader_def(*leader);
            def.cost.entomb_points() as f32 - leader_value(state, player, &def.effect)
        }
        LeaderRecruitAction::Discard { .. } => 1.0, // 3 coins ≈ 1 VP
        LeaderRecruitAction::BuildWonderWithLeader { stage, option, .. } => {
            // Use the same wonder stage value as card actions.
            wonder_stage_value(state, player, *stage, *option, &HeuristicWeights::BASELINE)
        }
    }
}

/// What the heuristic agent adds for recruiting a leader in the Age it
/// serves best.
fn recruit_bonus(state: &GameState, action: &LeaderRecruitAction) -> f32 {
    let LeaderRecruitAction::Recruit { leader } = action else {
        return 0.0;
    };
    let best_now: &[&str] = match state.age {
        Age::I => &["Croesus", "Archimedes", "Bilkis", "Maecenas", "Imhotep"],
        Age::II => &["Euclid", "Ptolemy", "Pythagoras", "Caesar", "Hannibal"],
        Age::III => &[
            "Sappho",
            "Cleopatra",
            "Nefertiti",
            "Zenobia",
            "Amytis",
            "Midas",
        ],
    };
    if best_now.contains(&state.leader_def(*leader).name) {
        2.0
    } else {
        0.0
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
        LeaderEffect::FreePurpleCards => 4.0,
        _ => 1.0, // default moderate value for other effects
    }
}

// ---- Greedy agent --------------------------------------------------------

/// Picks the action with the highest immediate estimated point gain.
pub struct GreedyAgent;

impl Agent for GreedyAgent {
    fn choose(&mut self, state: &GameState, player: PlayerId, legal: &[Action]) -> Action {
        let w = &HeuristicWeights::BASELINE;
        pick_best(state, player, legal, |a| action_value(state, player, a, w))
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

/// Defines [`HeuristicWeights`] from one list, so the named fields and the
/// flat array the tuner perturbs cannot drift apart.
macro_rules! heuristic_weights {
    ($($(#[doc = $doc:literal])* $name:ident = $baseline:literal,)+) => {
        /// Every tunable constant of the heuristic agent, in victory points
        /// unless the name says otherwise.
        #[derive(Clone, Debug, PartialEq)]
        pub struct HeuristicWeights {
            $($(#[doc = $doc])* pub $name: f32,)+
        }

        impl HeuristicWeights {
            /// Field names in array order.
            pub const NAMES: &'static [&'static str] = &[$(stringify!($name)),+];
            /// The original hand-picked values. Frozen: `heuristic` is the
            /// arena's yardstick and the imitation teacher.
            pub const BASELINE: HeuristicWeights = HeuristicWeights { $($name: $baseline,)+ };

            pub fn to_vec(&self) -> Vec<f32> {
                vec![$(self.$name),+]
            }

            /// Inverse of [`HeuristicWeights::to_vec`]; panics on a wrong length.
            pub fn from_slice(values: &[f32]) -> HeuristicWeights {
                assert_eq!(values.len(), Self::NAMES.len(), "weight count");
                let mut it = values.iter().copied();
                HeuristicWeights { $($name: it.next().unwrap(),)+ }
            }
        }
    };
}

heuristic_weights! {
    /// Points per military shield.
    shield_points = 0.8,
    /// Coins worth one point (game scoring is 3).
    coins_per_point = 3.0,
    /// Flat value of a "coins per X" card.
    coins_per_flat = 1.0,
    /// A wonder stage's special ability (build from discard, free builds).
    stage_ability = 3.0,
    /// A wonder stage that produces resources.
    stage_production = 1.0,
    /// A wonder stage that grants a science wildcard.
    stage_science_wildcard = 4.0,
    /// Brown/grey card bonus by age.
    resource_age_1 = 1.8,
    resource_age_2 = 0.6,
    resource_age_3 = -0.3,
    /// Green card bonus with no science yet.
    science_first = 0.5,
    /// Green card bonus once science is started: base plus per symbol owned.
    science_base = 2.0,
    science_per_symbol = 0.5,
    /// Red card bonus when a neighbour is stronger, and otherwise.
    military_behind = 1.6,
    military_level = 0.3,
    /// Yellow card bonus in Age I and after.
    commerce_age_1 = 1.2,
    commerce_later = 0.5,
    /// Blue/purple card bonus in Age III and before.
    civic_age_3 = 0.8,
    civic_early = 0.2,
    /// Wonder stage bonus when affordable.
    stage_affordable = 0.7,
    /// Bonus on top of discarding's 1 point.
    discard = 0.1,
}

impl HeuristicWeights {
    /// Found by `tune` (see BENCHMARK.md) against `BASELINE` opponents:
    /// `tune --generations 60 --population 32 --elite 8 --deals 300`, seed 1.
    pub const TUNED: HeuristicWeights = HeuristicWeights {
        shield_points: 1.497,
        coins_per_point: 3.265,
        coins_per_flat: 1.535,
        stage_ability: 4.226,
        stage_production: 1.095,
        stage_science_wildcard: 3.166,
        resource_age_1: 2.294,
        resource_age_2: 0.682,
        resource_age_3: -0.130,
        science_first: 1.992,
        science_base: 2.127,
        science_per_symbol: 0.060,
        military_behind: 2.560,
        military_level: 0.317,
        commerce_age_1: 0.389,
        commerce_later: 1.093,
        civic_age_3: 0.818,
        civic_early: -0.265,
        stage_affordable: -0.735,
        discard: -0.698,
    };
}

/// Human-inspired rules (spec section 36): value resources early, encourage
/// science synergies, react to neighbour military, prefer affordable wonder
/// stages. Stronger than greedy but deliberately simple. The rules are fixed;
/// [`HeuristicWeights`] sets how much each one counts.
pub struct HeuristicAgent {
    pub weights: HeuristicWeights,
    pub name: &'static str,
}

impl HeuristicAgent {
    /// The arena's yardstick, `heuristic`.
    pub fn baseline() -> HeuristicAgent {
        HeuristicAgent {
            weights: HeuristicWeights::BASELINE,
            name: "heuristic",
        }
    }

    /// The tuned variant, `tuned`.
    pub fn tuned() -> HeuristicAgent {
        HeuristicAgent {
            weights: HeuristicWeights::TUNED,
            name: "tuned",
        }
    }

    fn value(&self, state: &GameState, player: PlayerId, action: &Action) -> f32 {
        let w = &self.weights;
        let base = action_value(state, player, action, w);
        let bonus = match action {
            Action::BuildCard { card, .. } => card_bonus(state, player, *card, w),
            Action::BuildWonder { payment, .. } => wonder_bonus(state, player, payment, w),
            // Only discard if nothing better; small bonus to keep coins flowing.
            Action::Discard { .. } | Action::DiscardForFleet { .. } => w.discard,
            Action::Choose(_) => 0.0,
            Action::Leader(play) => recruit_bonus(state, play),
            // Building a Babel tile is valuable — end-game VP + rule modification.
            Action::BuildBabelTile { .. } => 1.5,
        };
        base + bonus
    }
}

/// Heuristic bonus for building `card`, on top of its [`card_value`].
fn card_bonus(state: &GameState, player: PlayerId, card: CardId, w: &HeuristicWeights) -> f32 {
    let age = state.age;
    let p = state.player(player);
    // Resource foundation is valuable early.
    match state.card_def(card).color {
        CardColor::Brown | CardColor::Grey => match age {
            Age::I => w.resource_age_1,
            Age::II => w.resource_age_2,
            Age::III => w.resource_age_3,
        },
        CardColor::Green => {
            // Science synergy: commit once symbols accumulate.
            let total: u8 = p.science.counts.iter().sum();
            if total >= 1 {
                w.science_base + total as f32 * w.science_per_symbol
            } else {
                w.science_first
            }
        }
        CardColor::Red => {
            let left = state.player(state.left(player)).military_strength;
            let right = state.player(state.right(player)).military_strength;
            if p.military_strength < left.max(right) {
                w.military_behind // catch up
            } else {
                w.military_level
            }
        }
        CardColor::Yellow => match age {
            Age::I => w.commerce_age_1, // trading posts / economy
            _ => w.commerce_later,
        },
        CardColor::Blue | CardColor::Purple => match age {
            Age::III => w.civic_age_3,
            _ => w.civic_early,
        },
        _ => 0.0,
    }
}

/// Heuristic bonus for a wonder stage: valuable if affordable.
fn wonder_bonus(
    state: &GameState,
    player: PlayerId,
    payment: &PaymentPlan,
    w: &HeuristicWeights,
) -> f32 {
    if payment.is_free() || payment.coins <= state.player(player).coins {
        w.stage_affordable
    } else {
        0.0
    }
}

/// `value - coins / coins_per_point` for a paid action, the same arithmetic
/// as [`action_value`].
fn net_of_payment(value: f32, payment: &PaymentPlan, w: &HeuristicWeights) -> f32 {
    if payment.is_free() {
        value
    } else {
        value - payment.coins as f32 / w.coins_per_point
    }
}

impl Agent for HeuristicAgent {
    /// Same choice as maximizing [`HeuristicAgent::value`], but payment
    /// variants share everything except the coin term, and `legal_actions`
    /// lists a card's variants together, so each card and the wonder stage
    /// are valued once.
    fn choose(&mut self, state: &GameState, player: PlayerId, legal: &[Action]) -> Action {
        let w = &self.weights;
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
                            let value = card_value(state, player, *card, w);
                            let bonus = card_bonus(state, player, *card, w);
                            card_memo = Some((*card, value, bonus));
                            (value, bonus)
                        }
                    };
                    net_of_payment(value, payment, w) + bonus
                }
                Action::BuildWonder {
                    stage,
                    option,
                    payment,
                    ..
                } => {
                    let value = match stage_value {
                        Some((s, o, value)) if (s, o) == (*stage, *option) => value,
                        _ => {
                            let value = wonder_stage_value(state, player, *stage, *option, w);
                            stage_value = Some((*stage, *option, value));
                            value
                        }
                    };
                    net_of_payment(value, payment, w) + wonder_bonus(state, player, payment, w)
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
        self.name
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
            let v = leader_action_value(state, player, a) + recruit_bonus(state, a);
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
        "heuristic" => Box::new(HeuristicAgent::baseline()),
        "tuned" => Box::new(HeuristicAgent::tuned()),
        "rollout" => Box::new(RolloutAgent::new(seed, 256, Objective::Rank, "rollout")),
        "rollout-points" => Box::new(RolloutAgent::new(
            seed,
            256,
            Objective::Points,
            "rollout-points",
        )),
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

        let mut heur = HeuristicAgent::baseline();
        let choice = heur.choose(&state, 0, &legal0);
        assert!(legal0.contains(&choice));
    }
}
