//! 7 Wonders AI — rules engine.
//!
//! The engine owns game semantics only (spec section 11): state, legal
//! actions, simultaneous resolution, observations, scoring. It knows nothing
//! about ML frameworks or UI.
//!
//! See `TECHNICAL_SPECIFICATION.md` for the full design.

#![allow(clippy::needless_range_loop)]

pub mod actions;
pub mod apply;
pub mod armada;
pub mod babel;
pub mod cards;
pub mod edifice;
pub mod effects;
pub mod error;
pub mod leaders;
pub mod military;
pub mod observation;
pub mod payment;
pub mod resources;
pub mod rng;
pub mod rules;
pub mod schema;
pub mod schema_edifice;
pub mod schema_leaders;
pub mod schema_v3;
pub mod science;
pub mod scoring;
pub mod state;
pub mod types;
pub mod wonders;

pub use actions::{
    Action, ActionMask, JointAction, PlayerAction, action_mask, legal_actions, legal_actions_into,
    resolve_actions,
};
pub use apply::{count_category, points_per_value};
pub use babel::{
    BabelTile, BabelTileEffect, BabelTileRegistry, GreatProjectDefinition, GreatProjectRegistry,
};
pub use cards::{CardDefinition, CardRegistry, CardSet};
pub use edifice::{EdificeDefinition, EdificeRegistry};
pub use effects::Effect;
pub use error::GameError;
pub use leaders::{LeaderDefinition, LeaderEffect, LeaderRegistry};
pub use military::resolve_conflict;
pub use observation::{Observation, PublicPlayerView, observation};
pub use payment::{
    FreeReason, PaymentPlan, ResourceCounts, can_pay, cheapest_payment, payment_options,
};
pub use resources::{Choice, Cost, Discount, Production, ResourceSet};
pub use rng::RngState;
pub use rules::{TURNS_PER_AGE, advance, setup};
pub use science::science_score;
pub use scoring::{ScoreBreakdown, final_ranks, final_rewards, final_score, score_breakdown};
pub use state::{GameConfig, GamePhase, GameState, PlayerState, ScienceState};
pub use types::{
    Age, CardCategory, CardColor, CardId, Direction, Edition, ExpansionSet, GameId, LeaderId,
    PlayerId, Resource, ResourceCategory, ScienceSymbol, Seed, StageIndex, Target, Turn, WonderId,
};
pub use wonders::{StageState, WonderDefinition, WonderRegistry, WonderStage};
