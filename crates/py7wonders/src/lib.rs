//! Python bindings for the 7 Wonders engine (spec Phase 9).
//!
//! Exposes a step-by-step game environment usable from PyTorch code:
//!
//! ```python
//! env = py7wonders.SevenWondersEnv(players=7, seed=42)
//! env.reset()
//! actions = env.legal_actions(player=0)
//! env.step(actions)
//! obs = env.observation(player=0)
//! result = env.result()
//! ```
//!
//! Built-in agents can auto-play seats:
//!
//! ```python
//! env = py7wonders.SevenWondersEnv(players=7, seed=42,
//!                                  agents=["random"] * 7)
//! env.play()
//! ```

use std::sync::Arc;

/// `VecEnv` steps tables on worker threads that free and grow buffers the
/// main thread allocated (`branch` clones every table). glibc serialises
/// those frees on the main arena's lock, so `step` did not scale past one
/// thread on Linux; mimalloc frees to another thread's heap without a lock.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

use content::BaseContent;
use engine::actions::{
    Action, JointAction, LeaderJointAction, LeaderPlayerAction, LeaderRecruitAction, Pick,
    PlayerAction, decisions_into, leader_legal_actions, legal_actions,
};
use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::CardRegistry;
use engine::edifice::EdificeRegistry;
use engine::leaders::LeaderRegistry;
use engine::observation::observation;
use engine::rules::{advance, advance_leader_recruitment, setup_with_leaders};
use engine::scoring::{final_ranks, final_rewards, final_score, score_breakdown};
use engine::state::{GameConfig, GamePhase, GameState, PlayerState, WonderSidePolicy};
use engine::types::{Age, CardId, ExpansionSet, LeaderId, PlayerId, Seed, WonderId};
use engine::wonders::WonderRegistry;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

mod gpu_export;
mod tracker;
mod vec_env;

/// Convert a Rust `Action` into a Python tuple.
fn action_to_py(py: Python, action: &Action) -> Py<PyAny> {
    match action {
        Action::BuildCard {
            card,
            payment,
            naval,
        } => ("build", card.0, payment_to_py(py, payment), *naval)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        Action::BuildWonder {
            card,
            stage,
            option,
            payment,
            naval,
            edifice,
        } => (
            "wonder",
            card.0,
            *stage,
            payment_to_py(py, payment),
            *naval,
            *edifice,
            *option,
        )
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        Action::Discard { card } => ("discard", card.0)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        Action::DiscardForFleet { card } => ("discard_fleet", card.0)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        Action::Choose(pick) => pick_to_py(py, pick),
        Action::Leader(play) => leader_action_to_py(py, play),
        Action::BuildBabelTile { card, tile } => ("babel", card.0, *tile)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
    }
}

/// Convert a pick into `("choose", kind, value)`. Ages are 0..=2; returned
/// tokens are a per-Age list.
fn pick_to_py(py: Python, pick: &Pick) -> Py<PyAny> {
    fn tuple<'py, T: IntoPyObject<'py>>(py: Python<'py>, kind: &str, value: T) -> Py<PyAny> {
        ("choose", kind, value)
            .into_pyobject(py)
            .unwrap_or_else(|_| panic!("a {kind} pick converts to Python"))
            .into_any()
            .unbind()
    }
    match *pick {
        Pick::Fleets(mask) => tuple(py, "fleets", mask),
        Pick::Island(island) => tuple(py, "island", island),
        Pick::Age(age) => tuple(py, "age", age.index() as u8),
        Pick::Card(card) => tuple(py, "card", card.0),
        // Wider than u8, whose vectors become bytes in Python.
        Pick::Tokens(tokens) => tuple(py, "tokens", tokens.map(u16::from).to_vec()),
    }
}

/// Parse `("choose", kind, value)`, the inverse of [`pick_to_py`].
fn py_to_pick(tuple: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<Pick> {
    let kind: String = tuple.get_item(1)?.extract()?;
    let value = tuple.get_item(2)?;
    Ok(match kind.as_str() {
        "fleets" => Pick::Fleets(value.extract()?),
        "island" => Pick::Island(value.extract()?),
        "age" => {
            let index: u8 = value.extract()?;
            if index > 2 {
                return Err(PyRuntimeError::new_err(format!("age index {index} > 2")));
            }
            Pick::Age(Age::from_index(index as usize))
        }
        "card" => Pick::Card(CardId(value.extract()?)),
        "tokens" => Pick::Tokens(value.extract()?),
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unknown pick kind {other:?}"
            )));
        }
    })
}

/// An optional trailing flag of an action tuple, `false` when absent.
fn flag(tuple: &Bound<'_, pyo3::types::PyTuple>, index: usize) -> PyResult<bool> {
    if index < tuple.len() {
        tuple.get_item(index)?.extract()
    } else {
        Ok(false)
    }
}

/// Convert a Rust `LeaderRecruitAction` into a Python tuple.
fn leader_action_to_py(py: Python, action: &LeaderRecruitAction) -> Py<PyAny> {
    match action {
        LeaderRecruitAction::Recruit { leader } => ("recruit", leader.0)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        LeaderRecruitAction::Keep { leader } => ("keep", leader.0)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        LeaderRecruitAction::Entomb { leader } => ("entomb", leader.0)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        LeaderRecruitAction::Discard { leader } => ("discard_leader", leader.0)
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
        LeaderRecruitAction::BuildWonderWithLeader {
            leader,
            stage,
            option,
            payment,
            naval,
            edifice,
        } => (
            "wonder_leader",
            leader.0,
            *stage,
            payment_to_py(py, payment),
            *naval,
            *edifice,
            *option,
        )
            .into_pyobject(py)
            .unwrap()
            .into_any()
            .unbind(),
    }
}

/// Parse the `wonder_sides` constructor option.
fn parse_wonder_sides(value: &str) -> PyResult<WonderSidePolicy> {
    match value {
        "day" => Ok(WonderSidePolicy::Day),
        "night" => Ok(WonderSidePolicy::Night),
        "random" => Ok(WonderSidePolicy::Random),
        other => Err(PyRuntimeError::new_err(format!(
            "wonder_sides must be \"day\", \"night\" or \"random\", got {other:?}"
        ))),
    }
}

/// Convert a `PaymentPlan` into a Python tuple.
fn payment_to_py(py: Python, p: &engine::payment::PaymentPlan) -> Py<PyAny> {
    let left: Vec<u8> = p.left.to_vec();
    let right: Vec<u8> = p.right.to_vec();
    let free = match p.free {
        engine::payment::FreeReason::Paid => "paid",
        engine::payment::FreeReason::Chain => "chain",
        engine::payment::FreeReason::Wonder => "wonder",
        engine::payment::FreeReason::Discard => "discard",
    };
    (
        left,
        right,
        p.coins,
        p.coins_left,
        p.coins_right,
        free,
        p.bank,
        p.far_left.to_vec(),
        p.far_right.to_vec(),
    )
        .into_pyobject(py)
        .unwrap()
        .into_any()
        .unbind()
}

/// Convert a Python object into a Rust `Action`.
fn py_to_action(obj: &Bound<'_, PyAny>) -> PyResult<Action> {
    let tuple: &Bound<'_, pyo3::types::PyTuple> = obj
        .cast()
        .map_err(|_| PyRuntimeError::new_err("action must be a tuple"))?;

    let kind: String = tuple
        .get_item(0)?
        .extract()
        .map_err(|_| PyRuntimeError::new_err("action type must be a string"))?;

    match kind.as_str() {
        "build" => {
            let card_id: u32 = tuple.get_item(1)?.extract()?;
            let payment = py_to_payment(&tuple.get_item(2)?)?;
            Ok(Action::BuildCard {
                card: CardId(card_id),
                payment,
                naval: flag(tuple, 3)?,
            })
        }
        "wonder" => {
            let card_id: u32 = tuple.get_item(1)?.extract()?;
            let stage: u8 = tuple.get_item(2)?.extract()?;
            let payment = py_to_payment(&tuple.get_item(3)?)?;
            Ok(Action::BuildWonder {
                card: CardId(card_id),
                stage,
                option: stage_option(tuple)?,
                payment,
                naval: flag(tuple, 4)?,
                edifice: flag(tuple, 5)?,
            })
        }
        "discard" => {
            let card_id: u32 = tuple.get_item(1)?.extract()?;
            Ok(Action::Discard {
                card: CardId(card_id),
            })
        }
        "discard_fleet" => {
            let card_id: u32 = tuple.get_item(1)?.extract()?;
            Ok(Action::DiscardForFleet {
                card: CardId(card_id),
            })
        }
        "choose" => Ok(Action::Choose(py_to_pick(tuple)?)),
        "babel" => {
            let card_id: u32 = tuple.get_item(1)?.extract()?;
            let tile: u8 = tuple.get_item(2)?.extract()?;
            Ok(Action::BuildBabelTile {
                card: CardId(card_id),
                tile,
            })
        }
        _ => Err(PyRuntimeError::new_err(format!(
            "unknown action type: {kind}"
        ))),
    }
}

/// The effect a stage build takes, the tuple's last item; 0 if left out.
fn stage_option(tuple: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<u8> {
    match tuple.len() {
        0..=6 => Ok(0),
        _ => tuple.get_item(6)?.extract(),
    }
}

/// Convert a Python object into a Rust `LeaderRecruitAction`.
fn py_to_leader_action(obj: &Bound<'_, PyAny>) -> PyResult<LeaderRecruitAction> {
    let tuple: &Bound<'_, pyo3::types::PyTuple> = obj
        .cast()
        .map_err(|_| PyRuntimeError::new_err("leader action must be a tuple"))?;

    let kind: String = tuple
        .get_item(0)?
        .extract()
        .map_err(|_| PyRuntimeError::new_err("action type must be a string"))?;

    match kind.as_str() {
        "recruit" => {
            let leader_id: u32 = tuple.get_item(1)?.extract()?;
            Ok(LeaderRecruitAction::Recruit {
                leader: LeaderId(leader_id),
            })
        }
        "keep" => {
            let leader_id: u32 = tuple.get_item(1)?.extract()?;
            Ok(LeaderRecruitAction::Keep {
                leader: LeaderId(leader_id),
            })
        }
        "entomb" => {
            let leader_id: u32 = tuple.get_item(1)?.extract()?;
            Ok(LeaderRecruitAction::Entomb {
                leader: LeaderId(leader_id),
            })
        }
        "discard_leader" => {
            let leader_id: u32 = tuple.get_item(1)?.extract()?;
            Ok(LeaderRecruitAction::Discard {
                leader: LeaderId(leader_id),
            })
        }
        "wonder_leader" => {
            let leader_id: u32 = tuple.get_item(1)?.extract()?;
            let stage: u8 = tuple.get_item(2)?.extract()?;
            let payment = py_to_payment(&tuple.get_item(3)?)?;
            Ok(LeaderRecruitAction::BuildWonderWithLeader {
                leader: LeaderId(leader_id),
                stage,
                option: stage_option(tuple)?,
                payment,
                naval: flag(tuple, 4)?,
                edifice: flag(tuple, 5)?,
            })
        }
        _ => Err(PyRuntimeError::new_err(format!(
            "unknown leader action type: {kind}"
        ))),
    }
}

fn py_to_payment(obj: &Bound<'_, PyAny>) -> PyResult<engine::payment::PaymentPlan> {
    let tuple: &Bound<'_, pyo3::types::PyTuple> = obj
        .cast()
        .map_err(|_| PyRuntimeError::new_err("payment must be a tuple"))?;
    let left: Vec<u8> = tuple.get_item(0)?.extract()?;
    let right: Vec<u8> = tuple.get_item(1)?.extract()?;
    let coins: u16 = tuple.get_item(2)?.extract()?;
    let len = tuple.len();
    let coins_left: u16 = if len > 4 {
        tuple.get_item(3)?.extract()?
    } else {
        0
    };
    let coins_right: u16 = if len > 5 {
        tuple.get_item(4)?.extract()?
    } else {
        0
    };
    let free_idx = if len > 4 { 5 } else { 3 };
    let free_str: String = tuple.get_item(free_idx)?.extract()?;
    let free = match free_str.as_str() {
        "paid" => engine::payment::FreeReason::Paid,
        "chain" => engine::payment::FreeReason::Chain,
        "wonder" => engine::payment::FreeReason::Wonder,
        "discard" => engine::payment::FreeReason::Discard,
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unknown free reason {other:?}"
            )));
        }
    };
    // Bank purchases (Bilkis) ride in an optional seventh slot.
    let bank: u8 = if len > 6 {
        tuple.get_item(6)?.extract()?
    } else {
        0
    };
    // Far-trade purchases (Armada Emporiums) ride in slots eight and nine.
    let far = |index: usize| -> PyResult<Vec<u8>> {
        if index < len {
            tuple.get_item(index)?.extract()
        } else {
            Ok(Vec::new())
        }
    };
    let (far_left, far_right) = (far(7)?, far(8)?);
    let counts =
        |values: &[u8]| -> [u8; 7] { std::array::from_fn(|i| values.get(i).copied().unwrap_or(0)) };
    Ok(engine::payment::PaymentPlan {
        left: counts(&left),
        right: counts(&right),
        coins,
        coins_left,
        coins_right,
        bank,
        far_left: counts(&far_left),
        far_right: counts(&far_right),
        free,
    })
}

fn age_to_string(age: Age) -> &'static str {
    match age {
        Age::I => "I",
        Age::II => "II",
        Age::III => "III",
    }
}

fn player_view_to_dict(
    py: Python,
    view: &engine::observation::PublicPlayerView,
    ps: &PlayerState,
) -> Py<PyAny> {
    let built: Vec<u32> = view.built_cards.iter().map(|c| c.0).collect();
    let recruited: Vec<u32> = ps.recruited_leaders.iter().map(|l| l.0).collect();
    let debt = -(ps.debt_tokens_1 as i16) - 5 * (ps.debt_tokens_5 as i16);
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("wonder", view.wonder.0).unwrap();
    dict.set_item("stages_built", view.wonder_stages_built)
        .unwrap();
    dict.set_item("stages_total", view.wonder_stages_total)
        .unwrap();
    dict.set_item("coins", view.coins).unwrap();
    dict.set_item("military_strength", view.military_strength)
        .unwrap();
    dict.set_item("military_tokens", view.military_tokens)
        .unwrap();
    dict.set_item("built_cards", built).unwrap();
    dict.set_item("science_counts", view.science_counts.to_vec())
        .unwrap();
    dict.set_item("science_wildcards", view.science_wildcards)
        .unwrap();
    // Expansion state (read from PlayerState).
    dict.set_item("leader_hand_size", ps.leader_hand.len())
        .unwrap();
    dict.set_item("recruited_leaders", recruited).unwrap();
    dict.set_item("debt_tokens", debt).unwrap();
    dict.set_item("diplomacy_tokens", ps.diplomacy_tokens)
        .unwrap();
    dict.set_item("fleets", view.fleets.to_vec()).unwrap();
    dict.set_item("naval_points", view.naval_points).unwrap();
    dict.set_item("islands", view.islands).unwrap();
    dict.set_item("edifice_pawns", view.edifice_pawns.to_vec())
        .unwrap();
    dict.set_item("edifice_debts", view.edifice_debts.to_vec())
        .unwrap();
    dict.set_item("babel_tiles_built", ps.babel_tiles_built)
        .unwrap();
    dict.into()
}

/// A 7 Wonders game environment.
///
/// Example::
///
///     env = py7wonders.SevenWondersEnv(players=7, seed=42)
///     env.reset()
///     actions = env.legal_actions(player=0)
///     env.step(actions)
///     result = env.result()
///
/// For auto-play with built-in agents::
///
///     env = py7wonders.SevenWondersEnv(players=7, seed=42,
///                                      agents=["random"] * 7)
///     env.play()
#[pyclass(name = "SevenWondersEnv")]
struct PyEnv {
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifice: Arc<EdificeRegistry>,
    babel: Arc<BabelTileRegistry>,
    great_projects: Arc<GreatProjectRegistry>,
    seed: u64,
    state: Option<GameState>,
    agents: Vec<String>,
    agent_seeds: Vec<u64>,
}

#[pymethods]
impl PyEnv {
    /// Create a new environment.
    ///
    /// Args:
    ///     players: Number of players (3-7).
    ///     seed: RNG seed for deterministic games.
    ///     agents: Optional list of agent names ("random", "greedy", "heuristic", "tuned")
    ///             per seat. If provided, `play()` auto-plays all seats.
    ///     leaders: Enable the Leaders expansion.
    ///     cities: Enable the Cities expansion.
    ///     armada: Enable the Armada expansion.
    ///     edifice: Enable the Edifice expansion.
    ///     babel: Enable the Babel expansion (includes Great Projects).
    ///     promos: Add the promo guilds (Architects, Mourners; with
    ///         cities, also the Shadow Guild).
    ///     wonder_sides: "day", "night" or "random" (one draw per board).
    #[new]
    #[pyo3(signature = (players=3, seed=0, agents=None, leaders=false, cities=false, armada=false, edifice=false, babel=false, promos=false, wonder_sides="day", expert_leaders=false, additional_wonders=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        players: u8,
        seed: u64,
        agents: Option<Vec<String>>,
        leaders: bool,
        cities: bool,
        armada: bool,
        edifice: bool,
        babel: bool,
        promos: bool,
        wonder_sides: &str,
        expert_leaders: bool,
        additional_wonders: bool,
    ) -> PyResult<Self> {
        let content = BaseContent::build();
        let expansions = ExpansionSet {
            leaders,
            cities,
            armada,
            edifice,
            babel,
            great_projects: babel, // great_projects comes with babel
            expert_leaders,
            promos,
            additional_wonders,
        };
        let mut config = GameConfig::standard(players);
        config.expansions = expansions;
        config.wonder_sides = parse_wonder_sides(wonder_sides)?;
        if leaders {
            config.starting_coins = 6;
        }
        let py_agents = agents.unwrap_or_default();
        if !py_agents.is_empty() && py_agents.len() != players as usize {
            return Err(PyRuntimeError::new_err(format!(
                "agents list length ({}) must equal players ({})",
                py_agents.len(),
                players
            )));
        }
        let agent_seeds: Vec<u64> = (0..players)
            .map(|i| seed.wrapping_add(i as u64 * 1000))
            .collect();
        Ok(PyEnv {
            config,
            cards: content.cards,
            wonders: content.wonders,
            leaders: content.leaders,
            edifice: content.edifice,
            babel: content.babel,
            great_projects: content.great_projects,
            seed,
            state: None,
            agents: py_agents,
            agent_seeds,
        })
    }

    /// Reset the game to the initial state. Returns the per-player observation list.
    fn reset(&mut self, py: Python) -> PyResult<Py<PyAny>> {
        let state = setup_with_leaders(
            self.config.clone(),
            self.cards.clone(),
            self.wonders.clone(),
            self.leaders.clone(),
            self.edifice.clone(),
            self.babel.clone(),
            self.great_projects.clone(),
            Seed(self.seed),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let n = state.num_players();
        self.state = Some(state);
        // Return observation for all players
        let list = pyo3::types::PyList::empty(py);
        if let Some(ref state) = self.state {
            for p in 0..n {
                let obs = observation(state, p as PlayerId);
                list.append(observation_to_py(py, state, &obs)).unwrap();
            }
        }
        Ok(list.into())
    }

    /// Get the number of players.
    #[getter]
    fn num_players(&self) -> PyResult<u8> {
        Ok(self.config.players)
    }

    /// Current age as a string ("I", "II", "III"), or None if not started.
    #[getter]
    fn age(&self) -> PyResult<Option<String>> {
        Ok(self
            .state
            .as_ref()
            .map(|s| age_to_string(s.age).to_string()))
    }

    /// Current turn number (1-6), or None if not started.
    #[getter]
    fn turn(&self) -> PyResult<Option<u8>> {
        Ok(self.state.as_ref().map(|s| s.turn))
    }

    /// Whether the game is over.
    fn is_done(&self) -> PyResult<bool> {
        Ok(match &self.state {
            Some(s) => matches!(s.phase, GamePhase::GameOver),
            None => false,
        })
    }

    /// Get legal actions for `player`.
    ///
    /// Returns a list of action tuples:
    ///     ("build", card_id, (left, right, coins, free_reason))
    ///     ("wonder", card_id, stage, (left, right, coins, free_reason), naval, edifice, option)
    ///     ("discard", card_id)
    ///     ("babel", card_id, tile)
    ///
    /// `option` is the effect taken of a stage that offers two (Carthage), else 0.
    ///
    /// During the leader phases (Leaders expansion), returns leader actions
    /// instead; a seat with none sits the step out:
    ///     ("keep", leader_id)        draft: keep one, pass the rest
    ///     ("entomb", leader_id)      Abu Simbel: entomb a recruited leader
    ///     ("recruit", leader_id)
    ///     ("discard_leader", leader_id)
    ///     ("wonder_leader", leader_id, stage, (left, right, coins, free_reason), naval, edifice, option)
    #[pyo3(signature = (player, canonical=false))]
    fn legal_actions(&self, py: Python, player: u8, canonical: bool) -> PyResult<Vec<Py<PyAny>>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        if state.phase.is_leader_phase() {
            // Listed as `VecEnv` lists them, so a network's scores match by position.
            let mut actions = Vec::new();
            decisions_into(state, player as PlayerId, &mut actions);
            if canonical {
                engine::actions::canonical_payments(state, player as PlayerId, &mut actions);
            }
            Ok(actions
                .iter()
                .map(|action| match action {
                    Action::Leader(leader) => leader_action_to_py(py, leader),
                    _ => unreachable!("a leader phase offers leader moves only"),
                })
                .collect())
        } else {
            let actions = player_actions(state, player as PlayerId, canonical);
            Ok(actions.iter().map(|a| action_to_py(py, a)).collect())
        }
    }

    /// Index into `legal_actions(player)` that built-in `agent` ("random",
    /// "greedy", "heuristic", "tuned", "rollout" or "rollout-points") would choose now. Lets Rust baselines play
    /// individual seats in mixed games; `seed` only affects "random" and the rollouts.
    #[pyo3(signature = (agent, player, seed=0))]
    fn builtin_action_index(&self, agent: &str, player: u8, seed: u64) -> PyResult<usize> {
        if !matches!(
            agent,
            "random" | "greedy" | "heuristic" | "tuned" | "rollout" | "rollout-points"
        ) {
            return Err(PyRuntimeError::new_err(format!("unknown agent {agent:?}")));
        }
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let mut a = agents::make_agent(agent, seed);
        let p = player as PlayerId;
        if state.phase.is_leader_phase() {
            let legal = leader_legal_actions(state, p);
            if legal.is_empty() {
                return Err(PyRuntimeError::new_err(format!(
                    "player {player} has no action this step"
                )));
            }
            let chosen = a.choose_leader_action(state, p, &legal);
            Ok(legal.iter().position(|x| *x == chosen).unwrap_or(0))
        } else {
            let legal = legal_actions(state, p);
            if legal.is_empty() {
                return Err(PyRuntimeError::new_err(format!(
                    "player {player} has no action this step"
                )));
            }
            let chosen = a.choose(state, p, &legal);
            Ok(legal.iter().position(|x| *x == chosen).unwrap_or(0))
        }
    }

    /// Advance the game one turn by submitting all players' actions simultaneously.
    ///
    /// Args:
    ///     actions: A list with one entry per seat, in seat order: an action
    ///              tuple, or None for a seat whose `legal_actions` is empty
    ///              (it sits this step out, e.g. during a discard build).
    ///              If `agents` were specified, pass None to let agents choose.
    #[pyo3(signature = (actions=None))]
    fn step(&mut self, py: Python, actions: Option<Vec<Option<Py<PyAny>>>>) -> PyResult<bool> {
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;

        if matches!(state.phase, GamePhase::GameOver) {
            return Err(PyRuntimeError::new_err("game is already over"));
        }

        let n = state.num_players();

        // Leader Recruitment phase (Leaders expansion): use leader actions.
        if state.phase.is_leader_phase() {
            let joint: LeaderJointAction = if let Some(acts) = actions {
                if acts.len() != n {
                    return Err(PyRuntimeError::new_err(format!(
                        "expected {n} actions, got {}",
                        acts.len()
                    )));
                }
                let mut joint = Vec::with_capacity(n);
                for (p, obj) in acts.iter().enumerate() {
                    // A None from a seat that must act fails validation.
                    let Some(obj) = obj else {
                        continue;
                    };
                    let action = py_to_leader_action(obj.bind(py))?;
                    joint.push(LeaderPlayerAction {
                        player: p as PlayerId,
                        action,
                    });
                }
                joint
            } else if !self.agents.is_empty() {
                let mut agent_objs: Vec<Box<dyn agents::Agent>> = Vec::with_capacity(n);
                for (i, name) in self.agents.iter().enumerate() {
                    agent_objs.push(agents::make_agent(name, self.agent_seeds[i]));
                }
                let mut joint = Vec::with_capacity(n);
                for (p, agent) in agent_objs.iter_mut().enumerate().take(n) {
                    let legal = leader_legal_actions(state, p as PlayerId);
                    if legal.is_empty() {
                        continue;
                    }
                    let action = agent.choose_leader_action(state, p as PlayerId, &legal);
                    joint.push(LeaderPlayerAction {
                        player: p as PlayerId,
                        action,
                    });
                }
                for seed in self.agent_seeds.iter_mut().take(n) {
                    *seed = seed.wrapping_add(1);
                }
                joint
            } else {
                return Err(PyRuntimeError::new_err(
                    "no actions provided and no agents configured",
                ));
            };

            let over = advance_leader_recruitment(state, &joint)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            return Ok(over);
        }

        let joint: JointAction = if let Some(acts) = actions {
            if acts.len() != n {
                return Err(PyRuntimeError::new_err(format!(
                    "expected {n} actions, got {}",
                    acts.len()
                )));
            }
            let mut joint = Vec::with_capacity(n);
            for (p, obj) in acts.iter().enumerate() {
                let Some(obj) = obj else { continue };
                let action = py_to_action(obj.bind(py))?;
                joint.push(PlayerAction {
                    player: p as PlayerId,
                    action,
                });
            }
            joint
        } else if !self.agents.is_empty() {
            // Use built-in agents
            let mut agent_objs: Vec<Box<dyn agents::Agent>> = Vec::with_capacity(n);
            for (i, name) in self.agents.iter().enumerate() {
                agent_objs.push(agents::make_agent(name, self.agent_seeds[i]));
            }
            let mut joint = Vec::with_capacity(n);
            for (p, agent) in agent_objs.iter_mut().enumerate().take(n) {
                let legal = legal_actions(state, p as PlayerId);
                // A seat with nothing to do this step sits it out.
                if legal.is_empty() {
                    continue;
                }
                let action = agent.choose(state, p as PlayerId, &legal);
                joint.push(PlayerAction {
                    player: p as PlayerId,
                    action,
                });
            }
            // Update agent seeds for next turn determinism
            for seed in self.agent_seeds.iter_mut().take(n) {
                *seed = seed.wrapping_add(1);
            }
            joint
        } else {
            return Err(PyRuntimeError::new_err(
                "no actions provided and no agents configured",
            ));
        };

        let over = advance(state, &joint).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        Ok(over)
    }

    /// Play the entire game to completion using built-in agents.
    ///
    /// Returns True on success.
    fn play(&mut self, py: Python) -> PyResult<bool> {
        if self.agents.is_empty() {
            return Err(PyRuntimeError::new_err(
                "no agents configured; pass agents= to the constructor",
            ));
        }
        if self.state.is_none() {
            self.reset(py)?;
        }
        loop {
            if self.is_done()? {
                return Ok(true);
            }
            self.step(py, None)?;
        }
    }

    /// Get the observation for `player`.
    ///
    /// Returns a dict with:
    ///     age, turn, num_players, viewer, hand,
    ///     self, left, right, others
    fn observation(&self, py: Python, player: u8) -> PyResult<Py<PyAny>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let obs = observation(state, player as PlayerId);
        Ok(observation_to_py(py, state, &obs))
    }

    /// Get observations for all players.
    fn observations(&self, py: Python) -> PyResult<Vec<Py<PyAny>>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let n = state.num_players();
        let mut out = Vec::with_capacity(n);
        for p in 0..n {
            let obs = observation(state, p as PlayerId);
            out.push(observation_to_py(py, state, &obs));
        }
        Ok(out)
    }

    /// Get the game result if the game is over.
    ///
    /// Returns a dict with:
    ///     scores: list of final scores per player
    ///     ranks: list of placement ranks (1 = best)
    ///     winner: seat index of the winner
    ///     rewards: list of float rewards (1.0 for win, 0.5 for tie, 0.0 for loss)
    ///     breakdown: list of per-category score dicts
    /// Returns None if the game is not over.
    fn result(&self, py: Python) -> PyResult<Option<Py<PyAny>>> {
        let state = self.state.as_ref();
        if state.is_none() {
            return Ok(None);
        }
        let state = state.unwrap();
        if !matches!(state.phase, GamePhase::GameOver) {
            return Ok(None);
        }
        let n = state.num_players();
        let scores: Vec<i16> = (0..n).map(|p| final_score(state, p as PlayerId)).collect();
        let ranks: Vec<i32> = final_ranks(state).iter().map(|&r| r as i32).collect();
        let winner = ranks
            .iter()
            .position(|&r| r == 1)
            .map(|i| i as u8)
            .unwrap_or(0);
        let rewards = final_rewards(state).unwrap_or_default();

        let breakdowns = pyo3::types::PyList::empty(py);
        for p in 0..n {
            let bd = score_breakdown(state, p as PlayerId);
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("civilian", bd.civilian).unwrap();
            dict.set_item("military", bd.military).unwrap();
            dict.set_item("treasury", bd.treasury).unwrap();
            dict.set_item("science", bd.science).unwrap();
            dict.set_item("commercial", bd.commercial).unwrap();
            dict.set_item("guild", bd.guild).unwrap();
            dict.set_item("wonder", bd.wonder).unwrap();
            dict.set_item("leader", bd.leader).unwrap();
            dict.set_item("debt", bd.debt).unwrap();
            dict.set_item("cities", bd.cities).unwrap();
            dict.set_item("naval", bd.naval).unwrap();
            dict.set_item("edifice", bd.edifice).unwrap();
            dict.set_item("babel", bd.babel).unwrap();
            dict.set_item("total", bd.total()).unwrap();
            breakdowns.append(dict).unwrap();
        }

        let result = pyo3::types::PyDict::new(py);
        result.set_item("scores", scores.clone()).unwrap();
        result.set_item("ranks", ranks).unwrap();
        result.set_item("winner", winner).unwrap();
        result.set_item("rewards", rewards).unwrap();
        result.set_item("breakdowns", breakdowns).unwrap();
        Ok(Some(result.into()))
    }

    /// Get the list of card IDs in a player's hand.
    fn hand(&self, player: u8) -> PyResult<Vec<u32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        Ok(state.hands[player as usize].iter().map(|c| c.0).collect())
    }

    /// Get the card name for a card ID.
    fn card_name(&self, card_id: u32) -> PyResult<String> {
        let def = self.cards.get(CardId(card_id));
        Ok(def.name.to_string())
    }

    /// Get the wonder name for a wonder ID.
    fn wonder_name(&self, wonder_id: u8) -> PyResult<String> {
        let def = self.wonders.get(WonderId(wonder_id));
        Ok(def.name.to_string())
    }

    /// Get all card names mapped to their IDs.
    fn card_names(&self, py: Python) -> PyResult<Py<PyAny>> {
        let dict = pyo3::types::PyDict::new(py);
        for def in self.cards.all() {
            if !def.name.is_empty() {
                dict.set_item(def.name, def.id.0).unwrap();
            }
        }
        Ok(dict.into())
    }

    /// Get every card's colour, lowercase ("brown", "blue", ...), keyed by card ID.
    fn card_colors(&self, py: Python) -> PyResult<Py<PyAny>> {
        let dict = pyo3::types::PyDict::new(py);
        for def in self.cards.all() {
            dict.set_item(def.id.0, format!("{:?}", def.color).to_lowercase())?;
        }
        Ok(dict.into())
    }

    /// Get all wonder names mapped to their IDs.
    fn wonder_names(&self, py: Python) -> PyResult<Py<PyAny>> {
        let dict = pyo3::types::PyDict::new(py);
        for i in 0..self.wonders.count() {
            let wid = WonderId(i as u8);
            let name = self.wonders.get(wid).name;
            dict.set_item(name, wid.0).unwrap();
        }
        Ok(dict.into())
    }

    /// Get the observation tensor (schema v1) for `player`.
    ///
    /// Returns a flat list of `OBSERVATION_SIZE` (369) floats.
    fn observation_tensor(&self, player: u8) -> PyResult<Vec<f32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        Ok(engine::schema::observation_tensor_v1(
            state,
            player as PlayerId,
        ))
    }

    /// Snapshot the current game state for search/MCTS.
    /// Returns an opaque object that can be passed to `restore()`.
    fn snapshot(&self, py: Python) -> PyResult<Py<PyAny>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let cloned = state.clone();
        Ok(Py::new(py, PyGameState(cloned))?.into_any())
    }

    /// Restore a previously snapshotted game state.
    fn restore(&mut self, snapshot: &Bound<'_, PyAny>) -> PyResult<()> {
        let gs: &Bound<'_, PyGameState> = snapshot
            .cast()
            .map_err(|_| PyRuntimeError::new_err("invalid snapshot; use snapshot() first"))?;
        self.state = Some(gs.borrow().0.clone());
        Ok(())
    }

    /// Get action tensors (schema v1) for all legal actions of `player`.
    ///
    /// Returns a list of flat lists, each of `ACTION_FEATURES` floats.
    fn action_tensors(&self, player: u8) -> PyResult<Vec<Vec<f32>>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let actions = legal_actions(state, player as PlayerId);
        Ok(actions
            .iter()
            .map(|a| engine::schema::action_tensor_v1(a, state))
            .collect())
    }

    /// Get the observation tensor (schema v2, expansion-aware) for `player`.
    ///
    /// Returns a flat list of `OBSERVATION_SIZE_V2` floats.
    fn observation_tensor_v2(&self, py: Python, player: u8) -> PyResult<Vec<f32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let p = player as PlayerId;
        let tensor = py.detach(move || engine::schema::observation_tensor_v2(state, p));
        Ok(tensor)
    }

    /// Get action tensors (schema v2) for all legal actions of `player`.
    ///
    /// Returns a list of flat lists, each of `ACTION_FEATURES_V2` floats.
    fn action_tensors_v2(&self, py: Python, player: u8) -> PyResult<Vec<Vec<f32>>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let p = player as PlayerId;
        let actions = legal_actions(state, p);
        let tensors: Vec<Vec<f32>> = py.detach(move || {
            actions
                .iter()
                .map(|a| engine::schema::action_tensor_v2(a, state))
                .collect()
        });
        Ok(tensors)
    }

    /// Get leader-recruitment action tensors (schema v2) for `player`.
    ///
    /// During the Leader Recruitment phase (Leaders expansion), returns one
    /// tensor per legal leader action, each of `LEADER_ACTION_FEATURES_V2`
    /// floats.
    fn leader_action_tensors_v2(&self, py: Python, player: u8) -> PyResult<Vec<Vec<f32>>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let p = player as PlayerId;
        let actions = leader_legal_actions(state, p);
        let tensors: Vec<Vec<f32>> = py.detach(move || {
            actions
                .iter()
                .map(|a| engine::schema::leader_action_tensor_v2(a, state))
                .collect()
        });
        Ok(tensors)
    }

    /// Observation tensor v3 for `player` (see `engine::schema_v3`).
    fn observation_tensor_v3(&self, py: Python, player: u8) -> PyResult<Vec<f32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        Ok(py.detach(|| engine::schema_v3::observation_tensor_v3(state, player as PlayerId)))
    }

    /// Action features v3 for `player`'s legal actions, in `legal_actions`
    /// order: `(features, card_ids)` with `features` flat, row-major
    /// `[len(legal_actions), action_size_v3()]` and ids `card id + 1`.
    /// With `pass_gain`, each row also carries `encode_pass_gain_v3`'s block
    /// after the v3 features, as `VecEnv(pass_gain=True)` encodes it.
    #[pyo3(signature = (player, canonical=false, pass_gain=false))]
    fn action_features_v3(
        &self,
        py: Python,
        player: u8,
        canonical: bool,
        pass_gain: bool,
    ) -> PyResult<(Vec<f32>, Vec<u32>)> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        Ok(py.detach(|| {
            let player = player as PlayerId;
            let actions = player_actions(state, player, canonical);
            let (base, ids) = engine::schema_v3::action_tensors_v3(state, player, &actions);
            if !pass_gain {
                return (base, ids);
            }
            let (v3, extra) = (
                engine::schema_v3::ACTION_FEATURES_V3,
                engine::schema_v3::PASS_GAIN_FEATURES_V3,
            );
            let mut features = vec![0.0; actions.len() * (v3 + extra)];
            for (i, action) in actions.iter().enumerate() {
                let row = &mut features[i * (v3 + extra)..(i + 1) * (v3 + extra)];
                row[..v3].copy_from_slice(&base[i * v3..(i + 1) * v3]);
                engine::schema_v3::encode_pass_gain_v3(state, player, action, &mut row[v3..]);
            }
            (features, ids)
        }))
    }

    #[staticmethod]
    fn observation_size_v3() -> usize {
        engine::schema_v3::OBSERVATION_SIZE_V3
    }

    #[staticmethod]
    fn action_size_v3() -> usize {
        engine::schema_v3::ACTION_FEATURES_V3
    }

    /// The other seats' hands as `player` remembers them (and, with
    /// `oracle`, as they really are), flat like one row of `VecEnv.hands`.
    #[pyo3(signature = (player, oracle=false))]
    fn hands_v3(&self, player: u8, oracle: bool) -> PyResult<Vec<i32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let block = engine::schema_v3::HAND_SEATS_V3 * engine::schema_v3::HAND_CARDS_V3;
        let mut out = vec![0; if oracle { 2 * block } else { block }];
        engine::schema_v3::encode_hands_v3(state, player as PlayerId, false, &mut out[..block]);
        if oracle {
            engine::schema_v3::encode_hands_v3(state, player as PlayerId, true, &mut out[block..]);
        }
        Ok(out)
    }

    /// Size of the card-id vocabulary emitted by `action_features_v3`.
    fn card_vocab_size_v3(&self) -> usize {
        self.cards.len() + 1
    }

    /// Get the legal-action mask (all True for legal actions).
    fn legal_mask(&self, player: u8) -> PyResult<Vec<bool>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        let actions = legal_actions(state, player as PlayerId);
        Ok(engine::schema::legal_mask_v1(&actions))
    }

    /// Get reward vector (1.0 for win, 0.0 for loss). Empty if game not over.
    fn rewards(&self) -> PyResult<Vec<f32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        Ok(engine::schema::rewards_v1(state))
    }

    /// Get score-based reward vector (raw final scores). Empty if game not over.
    fn score_rewards(&self) -> PyResult<Vec<f32>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("game not started; call reset() first"))?;
        Ok(engine::schema::score_rewards_v1(state))
    }

    /// Get the schema version strings.
    #[staticmethod]
    fn schema_version() -> (String, String, String) {
        (
            engine::schema::OBSERVATION_SCHEMA.to_string(),
            engine::schema::ACTION_SCHEMA.to_string(),
            engine::schema::REWARD_SCHEMA.to_string(),
        )
    }

    /// Get the observation tensor size.
    #[staticmethod]
    fn observation_size() -> usize {
        engine::schema::OBSERVATION_SIZE
    }

    /// Get the action tensor size.
    #[staticmethod]
    fn action_size() -> usize {
        engine::schema::ACTION_FEATURES
    }

    /// Get the schema version strings for v2 (expansion-aware).
    ///
    /// Returns (observation_schema_v2, action_schema, reward_schema).
    #[staticmethod]
    fn schema_version_v2() -> (String, String, String) {
        (
            engine::schema::OBSERVATION_SCHEMA_V2.to_string(),
            engine::schema::ACTION_SCHEMA.to_string(),
            engine::schema::REWARD_SCHEMA.to_string(),
        )
    }

    /// Get the observation tensor size for schema v2.
    #[staticmethod]
    fn observation_size_v2() -> usize {
        engine::schema::OBSERVATION_SIZE_V2
    }

    /// Get the action tensor size for schema v2.
    #[staticmethod]
    fn action_size_v2() -> usize {
        engine::schema::ACTION_FEATURES_V2
    }

    /// Get the observation tensor size for the active schema.
    ///
    /// Returns `OBSERVATION_SIZE_V2` if any expansion is enabled, otherwise
    /// the base-game `OBSERVATION_SIZE`.
    fn observation_size_current(&self) -> usize {
        let c = &self.config;
        if c.expansions.leaders
            || c.expansions.cities
            || c.expansions.armada
            || c.expansions.edifice
            || c.expansions.babel
        {
            engine::schema::OBSERVATION_SIZE_V2
        } else {
            engine::schema::OBSERVATION_SIZE
        }
    }
}

fn observation_to_py(
    py: Python,
    state: &GameState,
    obs: &engine::observation::Observation,
) -> Py<PyAny> {
    let viewer = obs.viewer;
    let left = state.left(viewer);
    let right = state.right(viewer);
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("age", age_to_string(obs.age)).unwrap();
    dict.set_item("turn", obs.turn).unwrap();
    dict.set_item("num_players", obs.num_players).unwrap();
    dict.set_item("viewer", obs.viewer).unwrap();
    dict.set_item("hand", obs.hand.iter().map(|c| c.0).collect::<Vec<u32>>())
        .unwrap();
    dict.set_item(
        "self",
        player_view_to_dict(py, &obs.self_view, state.player(viewer)),
    )
    .unwrap();
    dict.set_item(
        "left",
        player_view_to_dict(py, &obs.left_view, state.player(left)),
    )
    .unwrap();
    dict.set_item(
        "right",
        player_view_to_dict(py, &obs.right_view, state.player(right)),
    )
    .unwrap();
    let others = pyo3::types::PyList::empty(py);
    let n = state.num_players() as u8;
    let mut others_idx = 0;
    for i in 0..n {
        if i == viewer || i == left || i == right {
            continue;
        }
        others
            .append(player_view_to_dict(
                py,
                &obs.others[others_idx],
                state.player(i),
            ))
            .unwrap();
        others_idx += 1;
    }
    dict.set_item("others", others).unwrap();
    dict.into()
}

/// Batched 7 Wonders environments for high-throughput RL training.
///
/// Example::
///
///     batch = py7wonders.SevenWondersBatch(num_envs=64, players=7, seed=0)
///     batch.reset()
///     batch.play()  # auto-play all with random agents
///     results = batch.results()
#[pyclass(name = "SevenWondersBatch")]
struct PyBatch {
    envs: Vec<PyEnv>,
}

#[pymethods]
impl PyBatch {
    /// Create `num_envs` independent environments.
    #[new]
    #[pyo3(signature = (num_envs=1, players=3, seed=0, agents=None, leaders=false, cities=false, armada=false, edifice=false, babel=false, promos=false, wonder_sides="day", expert_leaders=false, additional_wonders=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        players: u8,
        seed: u64,
        agents: Option<Vec<String>>,
        leaders: bool,
        cities: bool,
        armada: bool,
        edifice: bool,
        babel: bool,
        promos: bool,
        wonder_sides: &str,
        expert_leaders: bool,
        additional_wonders: bool,
    ) -> PyResult<Self> {
        let content = BaseContent::build();
        let cards = content.cards;
        let wonders = content.wonders;
        let leaders_reg = content.leaders;
        let edifice_reg = content.edifice;
        let babel_reg = content.babel;
        let great_projects_reg = content.great_projects;
        let expansions = ExpansionSet {
            leaders,
            cities,
            armada,
            edifice,
            babel,
            great_projects: babel,
            expert_leaders,
            promos,
            additional_wonders,
        };
        let mut config = GameConfig::standard(players);
        config.expansions = expansions;
        config.wonder_sides = parse_wonder_sides(wonder_sides)?;
        if leaders {
            config.starting_coins = 6;
        }
        let mut envs = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let env_seed = seed.wrapping_add((i as u64).wrapping_mul(1_000_000));
            let agent_seeds: Vec<u64> = (0..players)
                .map(|p| env_seed.wrapping_add(p as u64 * 1000))
                .collect();
            envs.push(PyEnv {
                config: config.clone(),
                cards: cards.clone(),
                wonders: wonders.clone(),
                leaders: leaders_reg.clone(),
                edifice: edifice_reg.clone(),
                babel: babel_reg.clone(),
                great_projects: great_projects_reg.clone(),
                seed: env_seed,
                state: None,
                agents: agents.clone().unwrap_or_default(),
                agent_seeds,
            });
        }
        Ok(PyBatch { envs })
    }

    /// Reset all environments. Returns a list of per-env observation lists.
    fn reset(&mut self, py: Python) -> PyResult<Vec<Py<PyAny>>> {
        let mut out = Vec::with_capacity(self.envs.len());
        for env in &mut self.envs {
            out.push(env.reset(py)?);
        }
        Ok(out)
    }

    /// Play all environments to completion with built-in agents.
    fn play(&mut self, py: Python) -> PyResult<bool> {
        for env in &mut self.envs {
            env.play(py)?;
        }
        Ok(true)
    }

    /// Get results for all environments. Returns a list of result dicts (or None).
    fn results(&self, py: Python) -> PyResult<Vec<Py<PyAny>>> {
        let mut out = Vec::with_capacity(self.envs.len());
        for env in &self.envs {
            out.push(env.result(py)?.unwrap_or_else(|| py.None()));
        }
        Ok(out)
    }

    /// Get the number of environments.
    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }
}

/// Opaque game state snapshot for MCTS/search.
#[pyclass(name = "GameStateSnapshot")]
pub(crate) struct PyGameState(pub(crate) engine::state::GameState);

#[pymethods]
impl PyGameState {
    /// Whether the game plays the Leaders expansion.
    #[getter]
    fn leaders(&self) -> bool {
        self.0.config.expansions.leaders
    }
}

/// Python module definition.
#[pymodule]
fn py7wonders(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEnv>()?;
    m.add_class::<PyBatch>()?;
    m.add_class::<vec_env::PyVecEnv>()?;
    m.add_class::<PyGameState>()?;
    m.add_function(wrap_pyfunction!(gpu_export::base_content, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_export::leader_content, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_export::edifice_content, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::track, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::table_state, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::table_view, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::catalog, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::additional_boards, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::edifice_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::leader_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::play_options, m)?)?;
    m.add_function(wrap_pyfunction!(tracker::leader_play_options, m)?)?;
    Ok(())
}

/// `player`'s legal actions, with one payment per play when `canonical`
/// (see `engine::actions::canonical_payments`).
fn player_actions(state: &GameState, player: PlayerId, canonical: bool) -> Vec<Action> {
    let mut actions = legal_actions(state, player);
    if canonical {
        engine::actions::canonical_payments(state, player, &mut actions);
    }
    actions
}
