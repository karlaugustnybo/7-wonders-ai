//! `VecEnv`: many base-game tables stepped together for training.
//!
//! Every seat of every table decides at once. `observe()` returns each
//! (table, seat) row's legal-action count, and encodes the rows that act and
//! that the caller asked for (all by default), with their actions back to back
//! rather than padded to the widest row: one payment-split spike would otherwise
//! pad every row to hundreds of slots. Arrays cross into Python as raw
//! native-endian bytes that `numpy.frombuffer` reads without a copy:
//!
//! ```python
//! venv = py7wonders.VecEnv(num_envs=64, players=3, seed=0)
//! counts, obs, feats, ids = venv.observe()        # or observe(mask.astype(np.uint8).tobytes())
//! counts = np.frombuffer(counts, np.int32)        # [E * P], 0 = sits out
//! rows = np.nonzero(counts > 0)[0]                # encoded rows (& mask), in order
//! obs   = np.frombuffer(obs, np.float32).reshape(len(rows), venv.observation_size)
//! feats = np.frombuffer(feats, np.float32).reshape(counts[rows].sum(), venv.action_size)
//! ids   = np.frombuffer(ids, np.int32)            # card id + 1 per action
//! done, rank_score, scores = venv.step(choices.astype(np.int32).tobytes())
//! ```
//!
//! A finished table reports its result from `step` and starts the next deal at
//! once (seeds `seed, seed + 1, …` in the order tables finish after the first
//! `num_envs`), so callers never call `reset`.
//!
//! With `restart_share > 0` (Go-Exploit, Trudeau & Bowling 2023), a finished
//! table instead resumes, that share of the time, from a mid-game position
//! archived from this env's own games, so later decisions are seen more often
//! than a game's single pass gives them.
//!
//! `branch` forks determinized copies of chosen tables for search: each copy
//! sees one seat's view with the hidden cards resampled, and copies are never
//! re-dealt, so a finished copy sits out until the caller drops the branch.
//!
//! With `leaders`, tables play the Leaders expansion ("standard", "expert"
//! with the Expert leaders shuffled in, or "random", a coin flip per deal): the leader draft and
//! every recruitment are steps like any other, whose actions are leaders. The
//! arrays keep the base game's columns and append `engine::schema_leaders`'.

use std::sync::Arc;

use content::BaseContent;
use engine::actions::{
    Action, Pick, PlayerAction, canonical_payments_given, decisions_into, payment_of, same_play,
};
use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::CardRegistry;
use engine::edifice::EdificeRegistry;
use engine::leaders::LeaderRegistry;
use engine::rng::RngState;
use engine::rules::{LEADERS_STARTING_COINS, advance_decisions, setup_with_leaders};
use engine::schema_edifice::{self, EDIFICE_ACTION, EDIFICE_OBSERVATION};
use engine::schema_leaders::{self, LEADER_ACTION, LEADER_OBSERVATION};
use engine::schema_v3::{
    ACTION_FEATURES_V3, HAND_CARDS_V3, HAND_SEATS_V3, OBSERVATION_SIZE_V3, PASS_GAIN_FEATURES_V3,
    SEAT_FEATURES_V3, action_card_id_v3, card_vocab_size_v3, encode_action_v3, encode_hands_v3,
    encode_observation_from_seats_v3, encode_pass_gain_v3, encode_seats_v3,
};
use engine::scoring::{final_ranks, final_score, score_breakdown};
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{LeaderId, PlayerId, Seed};
use engine::wonders::WonderRegistry;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

/// Upper bound on tables per `VecEnv`, so buffers stay far below the 4 GB
/// budget (1024 × 7 seats × ~90 actions × 46 floats ≈ 120 MB worst case).
const NUM_ENVS_MAX: usize = 1024;
/// Categories `finished_breakdowns` reports per seat, in this order.
const BREAKDOWN_CATEGORIES: usize = 7;

/// Upper bound on copies per `branch`. Search forks many short-lived worlds
/// per decision; with canonical payments (~10 actions per seat) 8192 copies
/// stay near the training tables' worst case.
const BRANCH_TABLES_MAX: usize = 8192;

/// Upper bound on `observe` threads; callers pass their CPU budget.
const THREADS_MAX: usize = 64;

/// Positions kept for `restart_share`; the oldest is overwritten once full.
const ARCHIVE_MAX: usize = 4096;
/// Chance that one table's position after one step enters the archive.
const ARCHIVE_SHARE: f64 = 0.05;

/// `observe`'s result: counts, obs, features and card ids as raw bytes.
/// The two large arrays are writable `bytearray`s, so Python can wrap them
/// as tensors without another copy.
type Observation<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyBytes>,
);

#[pyclass(name = "VecEnv")]
pub struct PyVecEnv {
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    /// The leaders dealt; None without the expansion.
    leader_deck: Option<LeaderDeck>,
    /// The Edifices drawn from; empty without the expansion.
    edifices: Arc<EdificeRegistry>,
    envs: Vec<GameState>,
    /// Seed each table's current game was dealt from.
    seeds: Vec<u64>,
    next_seed: u64,
    /// Legal actions per (table, seat) from the last `observe`; `step`
    /// indexes into these.
    legal: Vec<Vec<Action>>,
    observed: bool,
    /// Offer one payment per play (`canonical_payments`) instead of every plan.
    canonical: bool,
    /// Deal a new game when a table finishes; false for `branch` copies.
    redeal: bool,
    /// Share of finished tables that resume from `archive` instead (Go-Exploit).
    restart_share: f64,
    /// Mid-game positions from this env's own play, a ring of `ARCHIVE_MAX`.
    archive: Vec<GameState>,
    archive_next: usize,
    /// Draws for archiving and restarts; seeded from `seed`, so runs repeat.
    archive_rng: RngState,
    /// Append `encode_pass_gain_v3` to every action's features.
    pass_gain: bool,
    /// Per table: retired by `retire` (branch copies only); it sits out.
    retired: Vec<bool>,
    /// Threads `observe` splits the tables over; `branch` copies inherit it.
    threads: usize,
    /// Per table and seat: score breakdown of the table's last finished game,
    /// `[E, P, BREAKDOWN_CATEGORIES]`. Recorded at re-deal, so branch copies
    /// (never re-dealt) leave it zero.
    finished: Vec<i16>,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, players=3, seed=0, wonder_sides="day", canonical_payments=false, restart_share=0.0, pass_gain=false, threads=1, leaders="off", additional_wonders=false, edifice=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        players: u8,
        seed: u64,
        wonder_sides: &str,
        canonical_payments: bool,
        restart_share: f64,
        pass_gain: bool,
        threads: usize,
        leaders: &str,
        additional_wonders: bool,
        edifice: bool,
    ) -> PyResult<Self> {
        if !(1..=THREADS_MAX).contains(&threads) {
            return Err(PyValueError::new_err(format!(
                "threads must be in 1..={THREADS_MAX}, got {threads}"
            )));
        }
        if !(0.0..1.0).contains(&restart_share) {
            return Err(PyValueError::new_err(format!(
                "restart_share must be in [0, 1), got {restart_share}"
            )));
        }
        if num_envs == 0 || num_envs > NUM_ENVS_MAX {
            return Err(PyValueError::new_err(format!(
                "num_envs must be in 1..={NUM_ENVS_MAX}, got {num_envs}"
            )));
        }
        if !(3..=7).contains(&players) {
            return Err(PyValueError::new_err(format!(
                "players must be in 3..=7, got {players}"
            )));
        }
        let leader_deck = match leaders {
            "off" => None,
            "standard" => Some(LeaderDeck::Standard),
            "expert" => Some(LeaderDeck::Expert),
            "random" => Some(LeaderDeck::Random),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "leaders takes \"off\", \"standard\", \"expert\" or \"random\", got {leaders:?}"
                )));
            }
        };
        if leader_deck.is_some() && pass_gain {
            return Err(PyValueError::new_err(
                "pass_gain is not defined for leader actions",
            ));
        }
        if edifice && pass_gain {
            return Err(PyValueError::new_err(
                "pass_gain is not defined for an Edifice's picks",
            ));
        }
        let content = BaseContent::build();
        let mut config = GameConfig::standard(players);
        config.wonder_sides = crate::parse_wonder_sides(wonder_sides)?;
        config.expansions.additional_wonders = additional_wonders;
        config.expansions.edifice = edifice;
        if leader_deck.is_some() {
            config.expansions.leaders = true;
            config.starting_coins = LEADERS_STARTING_COINS;
        }
        let mut venv = PyVecEnv {
            config,
            cards: content.cards,
            wonders: content.wonders,
            leaders: content.leaders,
            leader_deck,
            edifices: if edifice {
                content.edifice
            } else {
                Arc::new(EdificeRegistry::new())
            },
            envs: Vec::with_capacity(num_envs),
            seeds: Vec::with_capacity(num_envs),
            next_seed: seed,
            legal: vec![Vec::new(); num_envs * players as usize],
            observed: false,
            canonical: canonical_payments,
            redeal: true,
            restart_share,
            archive: Vec::new(),
            archive_next: 0,
            archive_rng: RngState::from_seed(seed ^ 0x9E37_79B9_7F4A_7C15),
            pass_gain,
            retired: vec![false; num_envs],
            threads,
            finished: vec![0; num_envs * players as usize * BREAKDOWN_CATEGORIES],
        };
        for _ in 0..num_envs {
            let (state, deal_seed) = venv.deal()?;
            venv.envs.push(state);
            venv.seeds.push(deal_seed);
        }
        Ok(venv)
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn players(&self) -> usize {
        self.config.players as usize
    }

    /// The embedding id of leader 0; the others follow in id order.
    #[getter]
    fn first_leader_id(&self) -> u32 {
        schema_leaders::leader_id(&self.envs[0], LeaderId(0))
    }

    /// Whether the tables play the Leaders expansion.
    #[getter]
    fn leaders(&self) -> bool {
        self.config.expansions.leaders
    }

    /// Whether BGA's additional wonders are among the boards dealt.
    #[getter]
    fn additional_wonders(&self) -> bool {
        self.config.expansions.additional_wonders
    }

    /// Whether the tables play the Edifice expansion, which deals the
    /// additional wonders too.
    #[getter]
    fn edifice(&self) -> bool {
        self.config.expansions.edifice
    }

    #[getter]
    fn observation_size(&self) -> usize {
        self.widths().observation
    }

    #[getter]
    fn action_size(&self) -> usize {
        self.widths().action
    }

    #[getter]
    fn card_vocab_size(&self) -> usize {
        if self.config.expansions.edifice {
            schema_edifice::vocab_size(&self.envs[0])
        } else if self.config.expansions.leaders {
            schema_leaders::vocab_size(&self.envs[0])
        } else {
            card_vocab_size_v3(&self.envs[0])
        }
    }

    /// Seed each table's current game was dealt from.
    fn seeds(&self) -> Vec<u64> {
        self.seeds.clone()
    }

    /// Every table's state as int32 bytes `[num_envs, state_words]` for the
    /// GPU engine (`crate::gpu_export` has the layout), which continues the
    /// games, RNG stream included, exactly as this env would.
    fn export_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let words = crate::gpu_export::state_words(self.players(), self.config.expansions);
        let mut out = vec![0i32; self.envs.len() * words];
        for ((env, &retired), chunk) in self
            .envs
            .iter()
            .zip(&self.retired)
            .zip(out.chunks_mut(words))
        {
            crate::gpu_export::encode_state(env, retired, chunk)?;
        }
        Ok(i32_bytes(py, &out))
    }

    /// Legal actions for every (table, seat), and the encoding of the rows
    /// that act and that `encode` selects. Returns `(counts, obs, features,
    /// card_ids)`; see the module docs for shapes. `encode` is one uint8 per
    /// row, nonzero to encode it; `None` encodes every row. `step` and
    /// `agent_choices` work on every row either way.
    #[pyo3(signature = (encode=None))]
    fn observe<'py>(
        &mut self,
        py: Python<'py>,
        encode: Option<&[u8]>,
    ) -> PyResult<Observation<'py>> {
        let rows = self.legal.len();
        if let Some(mask) = encode
            && mask.len() != rows
        {
            return Err(PyValueError::new_err(format!(
                "encode takes one byte per row ({rows}), got {}",
                mask.len()
            )));
        }
        let players = self.players();
        let widths = self.widths();
        let envs = &self.envs;
        let legal = &mut self.legal;
        let canonical = self.canonical;
        let retired = &self.retired;
        // Tables are independent, so both passes split them into one
        // contiguous range per thread, each writing its own output slices.
        let tables_per_thread = tables_per_thread(envs.len(), self.threads);
        // Pass 1: legal moves and the scores canonical payments read, then
        // the rows to encode and their sizes.
        let (counts, scores, selected, actions_total) = py.detach(|| {
            let mut scores = vec![0i16; envs.len() * players];
            let jobs: Vec<_> = envs
                .chunks(tables_per_thread)
                .zip(retired.chunks(tables_per_thread))
                .zip(legal.chunks_mut(tables_per_thread * players))
                .zip(scores.chunks_mut(tables_per_thread * players))
                .map(|(((envs, retired), legal), scores)| {
                    move || observe_legal(envs, retired, legal, scores, canonical)
                })
                .collect();
            run_jobs(jobs);
            let counts: Vec<i32> = legal.iter().map(|a| a.len() as i32).collect();
            let selected: Vec<usize> = (0..rows)
                .filter(|&row| !legal[row].is_empty() && encode.is_none_or(|m| m[row] != 0))
                .collect();
            let actions_total: usize = selected.iter().map(|&row| legal[row].len()).sum();
            (counts, scores, selected, actions_total)
        });
        // Python owns the outputs from the start: the encoders write every
        // float, so the buffers are neither zeroed first nor copied after.
        let obs_array =
            uninit_bytearray(py, selected.len() * widths.observation * size_of::<f32>())?;
        let features_array =
            uninit_bytearray(py, actions_total * widths.action * size_of::<f32>())?;
        // SAFETY: both arrays were just made here and no Python code can reach
        // them until they are returned, which is after the slices' last use.
        let (obs, features) =
            unsafe { (f32_slice_mut(&obs_array), f32_slice_mut(&features_array)) };
        let legal = &*legal;
        // Pass 2: encode the selected rows, one contiguous range of tables per thread.
        let ids = py.detach(move || {
            let mut ids = vec![0i32; actions_total];
            let scores = &scores;
            {
                let mut jobs = Vec::new();
                let (mut obs, mut features, mut ids) =
                    (&mut obs[..], &mut features[..], &mut ids[..]);
                let mut rest = &selected[..];
                while !rest.is_empty() {
                    // The selected rows of the next range of tables.
                    let table_end = (rest[0] / players / tables_per_thread + 1) * tables_per_thread;
                    let take = rest.partition_point(|&row| row / players < table_end);
                    let (chunk, tail) = rest.split_at(take);
                    rest = tail;
                    let chunk_actions: usize = chunk.iter().map(|&row| legal[row].len()).sum();
                    let (chunk_obs, obs_tail) = obs.split_at_mut(chunk.len() * widths.observation);
                    let (chunk_features, features_tail) =
                        features.split_at_mut(chunk_actions * widths.action);
                    let (chunk_ids, ids_tail) = ids.split_at_mut(chunk_actions);
                    (obs, features, ids) = (obs_tail, features_tail, ids_tail);
                    let encoding = RowEncoding {
                        envs,
                        legal,
                        scores,
                        players,
                        widths,
                    };
                    jobs.push(move || encoding.encode(chunk, chunk_obs, chunk_features, chunk_ids));
                }
                debug_assert!(obs.is_empty() && features.is_empty() && ids.is_empty());
                run_jobs(jobs);
            }
            ids
        });
        self.observed = true;
        Ok((
            i32_bytes(py, &counts),
            obs_array,
            features_array,
            i32_bytes(py, &ids),
        ))
    }

    /// The other seats' hands for the rows the last `observe` encoded with
    /// the same `encode`, as int32 bytes `[rows, slots, HAND_CARDS_V3]` of
    /// card id + 1 (see `engine::schema_v3::encode_hands_v3`). The first
    /// `HAND_SEATS_V3` slots hold the hands the seat remembers; with
    /// `oracle`, `HAND_SEATS_V3` more hold every hand (hidden information,
    /// for a training-only critic).
    #[pyo3(signature = (encode=None, oracle=false))]
    fn hands<'py>(
        &self,
        py: Python<'py>,
        encode: Option<&[u8]>,
        oracle: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.require_observed()?;
        let rows = self.legal.len();
        if let Some(mask) = encode
            && mask.len() != rows
        {
            return Err(PyValueError::new_err(format!(
                "encode takes one byte per row ({rows}), got {}",
                mask.len()
            )));
        }
        let players = self.players();
        let block = HAND_SEATS_V3 * HAND_CARDS_V3;
        let width = if oracle { 2 * block } else { block };
        let ids = py.detach(|| {
            let selected: Vec<usize> = (0..rows)
                .filter(|&row| !self.legal[row].is_empty() && encode.is_none_or(|m| m[row] != 0))
                .collect();
            let mut ids = vec![0i32; selected.len() * width];
            for (k, &row) in selected.iter().enumerate() {
                let state = &self.envs[row / players];
                let seat = (row % players) as PlayerId;
                let out = &mut ids[k * width..(k + 1) * width];
                encode_hands_v3(state, seat, false, &mut out[..block]);
                if oracle {
                    encode_hands_v3(state, seat, true, &mut out[block..]);
                }
            }
            ids
        });
        Ok(i32_bytes(py, &ids))
    }

    /// Every seat's points if its game ended now, as float32 bytes `[E, P]`:
    /// a running score for reward shaping.
    fn points<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let players = self.players();
        let points: Vec<f32> = py.detach(|| {
            self.envs
                .iter()
                .flat_map(|state| (0..players).map(|p| final_score(state, p as PlayerId) as f32))
                .collect()
        });
        f32_bytes(py, &points)
    }

    /// Determinized copies for search: copy `i` is table `tables[i]` as seat
    /// `seats[i]` sees it, with the other hands and later deals resampled
    /// from `world_seeds[i]` (equal seeds give equal worlds, so candidates
    /// can share them). The copies keep this env's payment rule, never
    /// re-deal, and report `done` once, on the step their game ends.
    ///
    /// `oracle` keeps every hidden hand as it really is and reseeds only
    /// the later deals: a search that sees the other hands but not the
    /// future, for measuring what hidden information is worth. `future`
    /// (with `oracle`) also keeps the later deals: the copy is the real game,
    /// for measuring what a clairvoyant search could reach.
    ///
    /// `deal` redeals every hand, the seat's own too: copies of a game no
    /// one has looked at yet, for choices made before the first hand is
    /// seen (a board's side). It takes only tables at the very start.
    #[pyo3(signature = (tables, seats, world_seeds, oracle=false, future=false, deal=false))]
    fn branch(
        &self,
        tables: Vec<usize>,
        seats: Vec<u8>,
        world_seeds: Vec<u64>,
        oracle: bool,
        future: bool,
        deal: bool,
    ) -> PyResult<PyVecEnv> {
        if deal && oracle {
            return Err(PyValueError::new_err(
                "deal redeals every hand, which oracle keeps as it is",
            ));
        }
        if future && !oracle {
            return Err(PyValueError::new_err(
                "future needs oracle: a known future with resampled hands is not a real game",
            ));
        }
        let count = tables.len();
        if count == 0 || count > BRANCH_TABLES_MAX {
            return Err(PyValueError::new_err(format!(
                "branch takes 1..={BRANCH_TABLES_MAX} copies, got {count}"
            )));
        }
        if seats.len() != count || world_seeds.len() != count {
            return Err(PyValueError::new_err(format!(
                "tables, seats and world_seeds differ in length: {count}, {}, {}",
                seats.len(),
                world_seeds.len()
            )));
        }
        let players = self.players();
        let mut envs = Vec::with_capacity(count);
        for ((&table, &seat), &world_seed) in tables.iter().zip(&seats).zip(&world_seeds) {
            if table >= self.envs.len() || seat as usize >= players {
                return Err(PyValueError::new_err(format!(
                    "no table {table} seat {seat} in {} tables of {players}",
                    self.envs.len()
                )));
            }
            let mut world = self.envs[table].clone();
            // With `future` the clone already is the real game, later deals included.
            if deal {
                if !at_start(&world) {
                    return Err(PyValueError::new_err(format!(
                        "deal takes only games at the very start; table {table} has begun"
                    )));
                }
                agents::deal_afresh(&mut world, world_seed);
            } else if !oracle {
                agents::determinize(&mut world, seat, world_seed);
            } else if !future {
                world.rng = RngState::from_seed(world_seed);
            }
            envs.push(world);
        }
        Ok(PyVecEnv {
            config: self.config.clone(),
            cards: self.cards.clone(),
            wonders: self.wonders.clone(),
            leaders: self.leaders.clone(),
            leader_deck: self.leader_deck,
            edifices: self.edifices.clone(),
            seeds: tables.iter().map(|&t| self.seeds[t]).collect(),
            next_seed: 0,
            legal: vec![Vec::new(); count * players],
            observed: false,
            canonical: self.canonical,
            redeal: false,
            restart_share: 0.0,
            archive: Vec::new(),
            archive_next: 0,
            archive_rng: RngState::from_seed(0),
            pass_gain: self.pass_gain,
            retired: vec![false; count],
            threads: self.threads,
            finished: vec![0; count * players * BREAKDOWN_CATEGORIES],
            envs,
        })
    }

    /// Re-deal every table whose game has started, so all tables stand at
    /// their first turn and next finish together; returns how many were
    /// re-dealt. Self-play calls it at the start of each batch of games, so
    /// every move of a game lands in the batch that trains on it instead of
    /// tables drifting apart and splitting games between batches.
    fn redeal_started(&mut self) -> PyResult<usize> {
        if !self.redeal {
            return Err(PyValueError::new_err("branch copies are never re-dealt"));
        }
        if self.restart_share > 0.0 {
            return Err(PyValueError::new_err(
                "redeal_started would discard restarts from the archive",
            ));
        }
        let mut count = 0;
        for e in 0..self.envs.len() {
            if at_start(&self.envs[e]) {
                continue;
            }
            let (state, deal_seed) = self.deal()?;
            self.envs[e] = state;
            self.seeds[e] = deal_seed;
            count += 1;
        }
        self.observed = false;
        Ok(count)
    }

    /// Stop branch copies `tables` for good, as if their games had ended:
    /// from the next `observe` on they have no legal actions, sit out every
    /// `step` and never report `done`. A search calls it once a copy has
    /// told it what it needs, so the copy costs nothing more.
    fn retire(&mut self, tables: Vec<usize>) -> PyResult<()> {
        if self.redeal {
            return Err(PyValueError::new_err("retire takes branch copies only"));
        }
        for &table in &tables {
            if table >= self.envs.len() {
                return Err(PyValueError::new_err(format!(
                    "no table {table} in {} tables",
                    self.envs.len()
                )));
            }
        }
        for table in tables {
            self.retired[table] = true;
        }
        self.observed = false;
        Ok(())
    }

    /// Replace table `table`'s game with `state` (a snapshot, e.g. from
    /// `py7wonders.track`), to act in it or search from it. The game must
    /// seat this env's player count.
    fn load(&mut self, table: usize, state: &crate::PyGameState) -> PyResult<()> {
        if table >= self.envs.len() {
            return Err(PyValueError::new_err(format!(
                "no table {table} in {} tables",
                self.envs.len()
            )));
        }
        let players = state.0.num_players();
        if players != self.config.players as usize {
            return Err(PyValueError::new_err(format!(
                "the game seats {players}, this env {}",
                self.config.players
            )));
        }
        // The Expert leaders and the additional wonders change what is
        // dealt, not the rules: a game dealt either way fits.
        let mut expansions = state.0.config.expansions;
        expansions.expert_leaders = false;
        expansions.additional_wonders = self.config.expansions.additional_wonders;
        if expansions != self.config.expansions {
            return Err(PyValueError::new_err(
                "the game and this env play different expansions",
            ));
        }
        self.envs[table] = state.0.clone();
        self.retired[table] = false;
        self.observed = false;
        Ok(())
    }

    /// Built-in `agent`'s choice per (table, seat) for the last `observe`, as
    /// int32 bytes; -1 for a seat that sits out. Only the deterministic
    /// agents ("greedy", "heuristic", "tuned") are accepted. `seats`, one
    /// byte per row like `observe`'s mask, limits the work to the rows that
    /// play the agent; the others get -1 too.
    #[pyo3(signature = (agent, seats=None))]
    fn agent_choices<'py>(
        &self,
        py: Python<'py>,
        agent: &str,
        seats: Option<&[u8]>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if !matches!(agent, "greedy" | "heuristic" | "tuned") {
            return Err(PyValueError::new_err(format!(
                "agent_choices takes \"greedy\", \"heuristic\" or \"tuned\", got {agent:?}"
            )));
        }
        self.require_observed()?;
        if let Some(mask) = seats
            && mask.len() != self.legal.len()
        {
            return Err(PyValueError::new_err(format!(
                "seats takes one byte per row ({}), got {}",
                self.legal.len(),
                mask.len()
            )));
        }
        let players = self.players();
        // These agents are deterministic, so each thread can hold
        // its own and the choices match a serial pass.
        let mut choices = vec![-1i32; self.legal.len()];
        let rows_per_thread = tables_per_thread(self.envs.len(), self.threads) * players;
        let (envs, legal) = (&self.envs, &self.legal);
        py.detach(|| {
            let chunks = legal
                .chunks(rows_per_thread)
                .zip(choices.chunks_mut(rows_per_thread));
            let jobs: Vec<_> = chunks
                .enumerate()
                .map(|(chunk, (legal, choices))| {
                    let first = chunk * rows_per_thread;
                    move || {
                        let mut agent = agents::make_agent(agent, 0);
                        for (offset, (actions, choice)) in legal.iter().zip(choices).enumerate() {
                            let row = first + offset;
                            if actions.is_empty() || seats.is_some_and(|m| m[row] == 0) {
                                continue;
                            }
                            let state = &envs[row / players];
                            let chosen = agent.choose(state, (row % players) as PlayerId, actions);
                            let index = actions.iter().position(|a| *a == chosen);
                            *choice = index.expect("agent chose a legal action") as i32;
                        }
                    }
                })
                .collect();
            run_jobs(jobs);
        });
        Ok(i32_bytes(py, &choices))
    }

    /// Score breakdown of each table's last finished game, int16 bytes
    /// `[E, P, 7]`: civilian, military, treasury, science, commercial
    /// (guilds, leaders and Edifices included), wonder, total. Zero until a table finishes; read
    /// it after the `step` that reports `done`, before that table finishes again.
    fn finished_breakdowns<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes: Vec<u8> = self.finished.iter().flat_map(|v| v.to_ne_bytes()).collect();
        PyBytes::new(py, &bytes)
    }

    /// Apply one choice per (table, seat): int32 bytes indexing the last
    /// `observe`'s actions, -1 exactly for seats that sit out. Returns
    /// `(done, rank_score, scores)`: uint8 `[E]`, float32 `[E, P]` (share of
    /// opponents beaten, ties half) and float32 `[E, P]` final scores, both
    /// zero for tables still playing. Finished tables are re-dealt.
    ///
    /// `payments` splits a chosen move's trade otherwise, as `(row, coins to
    /// the left neighbour, coins to the right)` with row = table x P + seat.
    /// The split must be legal and cost as much as the listed one; canonical
    /// payments list only one of several equal ones.
    #[pyo3(signature = (choices, payments=None))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        choices: &[u8],
        payments: Option<Vec<(usize, u16, u16)>>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    )> {
        self.require_observed()?;
        let players = self.players();
        let rows = self.legal.len();
        if choices.len() != rows * 4 {
            return Err(PyValueError::new_err(format!(
                "expected {rows} int32 choices ({} bytes), got {} bytes",
                rows * 4,
                choices.len()
            )));
        }
        let choices: Vec<i32> = choices
            .chunks_exact(4)
            .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        validate_choices(&self.legal, &choices)?;
        for (row, left, right) in payments.unwrap_or_default() {
            self.split_payment(&choices, row, left, right)?;
        }

        let num_envs = self.envs.len();
        let mut done = vec![0u8; num_envs];
        let mut rank_score = vec![0.0f32; num_envs * players];
        let mut scores = vec![0.0f32; num_envs * players];
        let legal = &self.legal;
        let retired = &self.retired;
        let choices = &choices;
        // Tables advance independently: one contiguous range per thread.
        let tables_per_thread = tables_per_thread(num_envs, self.threads);
        let envs = &mut self.envs;
        let advanced: Result<(), String> = py.detach(|| {
            let chunks = envs
                .chunks_mut(tables_per_thread)
                .zip(done.chunks_mut(tables_per_thread))
                .zip(rank_score.chunks_mut(tables_per_thread * players))
                .zip(scores.chunks_mut(tables_per_thread * players))
                .enumerate();
            let jobs: Vec<_> = chunks
                .map(|(chunk, (((envs, done), rank_score), scores))| {
                    let first = chunk * tables_per_thread;
                    let tables = TableStep {
                        legal,
                        retired,
                        choices,
                        players,
                    };
                    move || tables.advance(first, envs, done, rank_score, scores)
                })
                .collect();
            run_jobs(jobs).into_iter().collect()
        });
        advanced.map_err(PyRuntimeError::new_err)?;
        if self.restart_share > 0.0 {
            self.archive_positions();
        }
        for e in 0..num_envs {
            if self.redeal && done[e] == 1 {
                self.record_breakdown(e);
                let (state, deal_seed) = self.restart()?;
                self.envs[e] = state;
                self.seeds[e] = deal_seed;
            }
        }
        self.observed = false;
        Ok((
            PyBytes::new(py, &done),
            f32_bytes(py, &rank_score),
            f32_bytes(py, &scores),
        ))
    }
}

impl PyVecEnv {
    /// Keep table `e`'s finished score breakdown before it is re-dealt.
    fn record_breakdown(&mut self, e: usize) {
        let players = self.players();
        let state = &self.envs[e];
        for p in 0..players {
            let b = score_breakdown(state, p as PlayerId);
            // Guild points are scored with the commercial ones; `guild` stays 0.
            // Leaders and Edifices join them, so the categories still add up
            // to the total.
            let row = [
                b.civilian,
                b.military,
                b.treasury,
                b.science,
                b.commercial + b.leader + b.edifice,
                b.wonder,
                b.total(),
            ];
            let first = (e * players + p) * BREAKDOWN_CATEGORIES;
            self.finished[first..first + BREAKDOWN_CATEGORIES].copy_from_slice(&row);
        }
    }

    /// Deal a fresh game from the next seed.
    fn deal(&mut self) -> PyResult<(GameState, u64)> {
        let seed = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        let mut config = self.config.clone();
        config.expansions.expert_leaders = match self.leader_deck {
            None | Some(LeaderDeck::Standard) => false,
            Some(LeaderDeck::Expert) => true,
            // The top bit of a multiplicative hash, so the coin is unrelated
            // to the seed bits that callers draw seats by.
            Some(LeaderDeck::Random) => seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63 == 1,
        };
        let state = setup_with_leaders(
            config,
            self.cards.clone(),
            self.wonders.clone(),
            self.leaders.clone(),
            self.edifices.clone(),
            Arc::new(BabelTileRegistry::new()),
            Arc::new(GreatProjectRegistry::new()),
            Seed(seed),
        )
        .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        Ok((state, seed))
    }

    /// The next game for a finished table: an archived position for a
    /// `restart_share` of them, else a fresh deal. A restart still takes the
    /// next seed, so seat assignment by seed varies, and its own RNG is
    /// reseeded from it, so later deals differ from the archived game's.
    fn restart(&mut self) -> PyResult<(GameState, u64)> {
        let resume = !self.archive.is_empty() && unit(&mut self.archive_rng) < self.restart_share;
        if !resume {
            return self.deal();
        }
        let seed = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        let pick = self.archive_rng.range(self.archive.len());
        let mut state = self.archive[pick].clone();
        state.rng = RngState::from_seed(seed);
        Ok((state, seed))
    }

    /// Archive a random `ARCHIVE_SHARE` of the tables still drafting.
    fn archive_positions(&mut self) {
        for e in 0..self.envs.len() {
            if !matches!(self.envs[e].phase, GamePhase::Drafting { .. }) {
                continue;
            }
            if unit(&mut self.archive_rng) >= ARCHIVE_SHARE {
                continue;
            }
            let state = self.envs[e].clone();
            if self.archive.len() < ARCHIVE_MAX {
                self.archive.push(state);
            } else {
                self.archive[self.archive_next] = state;
            }
            self.archive_next = (self.archive_next + 1) % ARCHIVE_MAX;
        }
    }

    fn widths(&self) -> Widths {
        let expansions = &self.config.expansions;
        let mut widths = Widths {
            observation: OBSERVATION_SIZE_V3,
            action: ACTION_FEATURES_V3,
            pass_gain: self.pass_gain,
            leaders: expansions.leaders,
            edifice: expansions.edifice,
        };
        if widths.pass_gain {
            widths.action += PASS_GAIN_FEATURES_V3;
        }
        if widths.leaders {
            widths.observation += LEADER_OBSERVATION;
            widths.action += LEADER_ACTION;
        }
        if widths.edifice {
            widths.observation += EDIFICE_OBSERVATION;
            widths.action += EDIFICE_ACTION;
        }
        widths
    }

    fn require_observed(&self) -> PyResult<()> {
        if self.observed {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err("call observe() before this"))
        }
    }
}

/// Which leaders a Leaders table deals from.
#[derive(Clone, Copy)]
enum LeaderDeck {
    Standard,
    /// With the Expert leaders shuffled in.
    Expert,
    /// Either of the two, by the deal's seed.
    Random,
}

/// Floats per encoded row and per action: v3's, then the blocks that follow
/// them, in this order. `pass_gain` never meets an expansion's block.
#[derive(Clone, Copy)]
struct Widths {
    observation: usize,
    action: usize,
    pass_gain: bool,
    leaders: bool,
    edifice: bool,
}

/// A uniform draw in [0, 1).
fn unit(rng: &mut RngState) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// `observe`'s first pass over a range of tables: every seat's score (the
/// payment rule and the encoding share it), then every seat's legal moves.
fn observe_legal(
    envs: &[GameState],
    retired: &[bool],
    legal: &mut [Vec<Action>],
    scores: &mut [i16],
    canonical: bool,
) {
    let players = legal.len() / envs.len();
    for (t, state) in envs.iter().enumerate() {
        if retired[t] {
            // A retired table has no moves and nothing to encode, so its
            // scores are never read.
            legal[t * players..(t + 1) * players]
                .iter_mut()
                .for_each(Vec::clear);
            continue;
        }
        let table_scores = &mut scores[t * players..(t + 1) * players];
        for (p, score) in table_scores.iter_mut().enumerate() {
            *score = final_score(state, p as PlayerId);
        }
        for seat in 0..players {
            let actions = &mut legal[t * players + seat];
            let seat = seat as PlayerId;
            decisions_into(state, seat, actions);
            if canonical {
                let left_ahead = table_scores[state.left(seat) as usize]
                    > table_scores[state.right(seat) as usize];
                canonical_payments_given(left_ahead, actions);
            }
        }
    }
}

/// Fewest tables worth a thread of their own: spawning one costs about as
/// much as observing this many tables.
const TABLES_PER_THREAD_MIN: usize = 32;

/// Tables in each thread's contiguous range, so at most `threads` ranges.
fn tables_per_thread(tables: usize, threads: usize) -> usize {
    tables.div_ceil(threads).max(TABLES_PER_THREAD_MIN)
}

/// Run each job, on scoped threads when there are several, and return their
/// results in order. A single job runs inline.
fn run_jobs<R: Send>(jobs: Vec<impl FnOnce() -> R + Send>) -> Vec<R> {
    if jobs.len() <= 1 {
        return jobs.into_iter().map(|job| job()).collect();
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs.into_iter().map(|job| scope.spawn(job)).collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a VecEnv worker thread panicked"))
            .collect()
    })
}

impl PyVecEnv {
    /// Replace `row`'s chosen action with the same play paying `left` and
    /// `right` coins to its neighbours, at the same total cost.
    fn split_payment(
        &mut self,
        choices: &[i32],
        row: usize,
        left: u16,
        right: u16,
    ) -> PyResult<()> {
        let players = self.players();
        let choice = choices
            .get(row)
            .and_then(|&choice| usize::try_from(choice).ok())
            .ok_or_else(|| PyValueError::new_err(format!("row {row} plays nothing to pay for")))?;
        let chosen = &self.legal[row][choice];
        let cost = payment_of(chosen).map(|plan| (plan.coins, plan.free));
        let mut legal = Vec::new();
        decisions_into(
            &self.envs[row / players],
            (row % players) as PlayerId,
            &mut legal,
        );
        let split = legal.into_iter().find(|action| {
            same_play(action, chosen)
                && payment_of(action).is_some_and(|plan| {
                    Some((plan.coins, plan.free)) == cost
                        && (plan.coins_left, plan.coins_right) == (left, right)
                })
        });
        self.legal[row][choice] = split.ok_or_else(|| {
            PyValueError::new_err(format!(
                "row {row}: its move cannot pay {left} left and {right} right at the same cost"
            ))
        })?;
        Ok(())
    }
}

/// What `step` reads; `advance` applies one range of tables.
#[derive(Clone, Copy)]
struct TableStep<'a> {
    legal: &'a [Vec<Action>],
    retired: &'a [bool],
    choices: &'a [i32],
    players: usize,
}

impl TableStep<'_> {
    /// Advance tables `first..first + envs.len()`, writing results for the
    /// ones that finish into the range's own output slices.
    fn advance(
        self,
        first: usize,
        envs: &mut [GameState],
        done: &mut [u8],
        rank_score: &mut [f32],
        scores: &mut [f32],
    ) -> Result<(), String> {
        let players = self.players;
        for (t, state) in envs.iter_mut().enumerate() {
            let e = first + t;
            // Only branch copies stay finished or retire; they sit out.
            if self.retired[e] || matches!(state.phase, GamePhase::GameOver) {
                continue;
            }
            let joint: Vec<PlayerAction> = (0..players)
                .filter_map(|seat| {
                    let row = e * players + seat;
                    let choice = usize::try_from(self.choices[row]).ok()?;
                    Some(PlayerAction {
                        player: seat as PlayerId,
                        action: self.legal[row][choice].clone(),
                    })
                })
                .collect();
            advance_decisions(state, &joint).map_err(|err| format!("table {e}: {err:?}"))?;
            if matches!(state.phase, GamePhase::GameOver) {
                done[t] = 1;
                write_result(
                    state,
                    &mut rank_score[t * players..(t + 1) * players],
                    &mut scores[t * players..(t + 1) * players],
                );
            }
        }
        Ok(())
    }
}

/// What `observe`'s second pass reads; `encode` fills one range of rows.
#[derive(Clone, Copy)]
struct RowEncoding<'a> {
    envs: &'a [GameState],
    legal: &'a [Vec<Action>],
    scores: &'a [i16],
    players: usize,
    widths: Widths,
}

impl RowEncoding<'_> {
    /// Encode `rows` (ascending, acting) into slices sized for exactly them.
    fn encode(self, rows: &[usize], obs: &mut [f32], features: &mut [f32], ids: &mut [i32]) {
        let players = self.players;
        let widths = self.widths;
        let (observation, width) = (widths.observation, widths.action);
        let mut seats = vec![0.0f32; players * SEAT_FEATURES_V3];
        let mut seats_table = usize::MAX;
        let mut at = 0;
        for (k, &row) in rows.iter().enumerate() {
            let table = row / players;
            let state = &self.envs[table];
            let seat = (row % players) as PlayerId;
            // Rows are in table order, so each table's blocks are made once.
            if seats_table != table {
                encode_seats_v3(
                    state,
                    &self.scores[table * players..][..players],
                    &mut seats,
                );
                seats_table = table;
            }
            let (base, mut blocks) =
                obs[k * observation..(k + 1) * observation].split_at_mut(OBSERVATION_SIZE_V3);
            encode_observation_from_seats_v3(state, seat, &seats, base);
            if widths.leaders {
                let leaders = take(&mut blocks, LEADER_OBSERVATION);
                schema_leaders::encode_observation(state, seat, leaders);
            }
            if widths.edifice {
                let edifice = take(&mut blocks, EDIFICE_OBSERVATION);
                schema_edifice::encode_observation(state, seat, edifice);
            }
            for action in &self.legal[row] {
                let row_features = &mut features[at * width..(at + 1) * width];
                let (base, mut blocks) = row_features.split_at_mut(ACTION_FEATURES_V3);
                ids[at] = action_id(state, action) as i32;
                if action.leader().is_none() {
                    encode_action_v3(state, seat, action, base);
                }
                if widths.pass_gain {
                    let gain = take(&mut blocks, PASS_GAIN_FEATURES_V3);
                    encode_pass_gain_v3(state, seat, action, gain);
                }
                if widths.leaders {
                    let leaders = take(&mut blocks, LEADER_ACTION);
                    schema_leaders::encode_action(state, seat, action, base, leaders);
                }
                if widths.edifice {
                    let edifice = take(&mut blocks, EDIFICE_ACTION);
                    schema_edifice::encode_action(state, seat, action, base, edifice);
                }
                at += 1;
            }
        }
        debug_assert_eq!(at, ids.len());
    }
}

/// The embedding id of `action`: a card's, a leader's, a returned card's, or
/// that of the other picks. Never 0, which marks padding.
fn action_id(state: &GameState, action: &Action) -> u32 {
    match action {
        Action::Leader(play) => schema_leaders::leader_id(state, play.leader()),
        Action::Choose(Pick::Card(card)) => schema_edifice::removed_id(state, *card),
        Action::Choose(Pick::Age(_) | Pick::Tokens(_)) => schema_edifice::pick_id(state),
        _ => action_card_id_v3(action),
    }
}

/// The first `len` floats of `rest`, which keeps the others.
fn take<'a>(rest: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (block, tail) = std::mem::take(rest).split_at_mut(len);
    *rest = tail;
    block
}

fn validate_choices(legal: &[Vec<Action>], choices: &[i32]) -> PyResult<()> {
    for (row, (actions, &choice)) in legal.iter().zip(choices).enumerate() {
        if actions.is_empty() {
            if choice != -1 {
                return Err(PyValueError::new_err(format!(
                    "row {row} sits out this step; its choice must be -1, got {choice}"
                )));
            }
        } else if choice < 0 || choice as usize >= actions.len() {
            return Err(PyValueError::new_err(format!(
                "row {row}: choice {choice} out of range 0..{}",
                actions.len()
            )));
        }
    }
    Ok(())
}

/// Rank score per seat: the share of opponents it finished ahead of, ties
/// counting half. Same measure as the strength arena.
fn write_result(state: &GameState, rank_score: &mut [f32], scores: &mut [f32]) {
    let ranks = final_ranks(state);
    let n = ranks.len();
    assert_eq!(n, rank_score.len());
    for p in 0..n {
        let mut beaten = 0.0f32;
        for q in 0..n {
            if q == p {
                continue;
            }
            if ranks[p] < ranks[q] {
                beaten += 1.0;
            } else if ranks[p] == ranks[q] {
                beaten += 0.5;
            }
        }
        rank_score[p] = beaten / (n - 1) as f32;
        scores[p] = final_score(state, p as PlayerId) as f32;
    }
}

fn f32_bytes<'py>(py: Python<'py>, values: &[f32]) -> Bound<'py, PyBytes> {
    // SAFETY: f32 has no padding or invalid bit patterns, u8 needs no alignment,
    // and the byte slice covers exactly the f32 slice's memory.
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) };
    PyBytes::new(py, bytes)
}

/// A bytearray of `len` bytes whose contents are not initialised: the
/// caller must write every byte before Python can read it.
fn uninit_bytearray(py: Python<'_>, len: usize) -> PyResult<Bound<'_, PyByteArray>> {
    let size = pyo3::ffi::Py_ssize_t::try_from(len).map_err(|_| {
        PyValueError::new_err(format!("observe output of {len} bytes is too large"))
    })?;
    // SAFETY: a NULL source asks CPython for an uninitialised buffer of
    // `size` bytes; the result is a new reference, or NULL with an exception.
    unsafe {
        let pointer = pyo3::ffi::PyByteArray_FromStringAndSize(std::ptr::null(), size);
        Ok(Bound::from_owned_ptr_or_err(py, pointer)?.cast_into_unchecked())
    }
}

/// The bytearray's buffer as floats.
///
/// # Safety
/// No other reference to the buffer may exist while the slice lives, and the
/// array must not be resized or freed before the slice's last use.
unsafe fn f32_slice_mut<'a>(array: &Bound<'_, PyByteArray>) -> &'a mut [f32] {
    let len = array.len();
    assert_eq!(
        len % size_of::<f32>(),
        0,
        "a float buffer holds whole floats"
    );
    if len == 0 {
        return &mut [];
    }
    let pointer = array.data().cast::<f32>();
    assert!(pointer.is_aligned(), "CPython buffers are 16-byte aligned");
    // SAFETY: the buffer holds `len` bytes, is aligned for f32, and the
    // caller guarantees exclusive access.
    unsafe { std::slice::from_raw_parts_mut(pointer, len / size_of::<f32>()) }
}

fn i32_bytes<'py>(py: Python<'py>, values: &[i32]) -> Bound<'py, PyBytes> {
    // SAFETY: as in `f32_bytes`.
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) };
    PyBytes::new(py, bytes)
}

/// Before anyone has played a card: Age I's first turn, nothing built,
/// staged or discarded; with Leaders, before anyone has kept a leader.
fn at_start(world: &GameState) -> bool {
    if world.config.expansions.leaders {
        return world.phase == GamePhase::LeaderDraft { round: 0 };
    }
    world.age == engine::types::Age::I
        && world.turn == 1
        && world.discarded.is_empty()
        && world
            .players
            .iter()
            .all(|player| player.built_names.is_empty())
}
