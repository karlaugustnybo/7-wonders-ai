//! Engine error type.

use crate::types::{CardId, LeaderId, PlayerId};

/// A reason an action could not be resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameError {
    /// The referenced card is not in the player's hand.
    CardNotInHand { player: PlayerId, card: CardId },
    /// The player has already built a structure with this card's name.
    AlreadyBuilt { player: PlayerId, card: CardId },
    /// The wonder is already complete.
    WonderComplete { player: PlayerId },
    /// The action is not legal in the current phase.
    WrongPhase,
    /// The payment plan is not affordable or not feasible.
    PaymentInfeasible { player: PlayerId, card: CardId },
    /// A free build was claimed without a valid chain or Wonder power.
    InvalidFreeBuild { player: PlayerId, card: CardId },
    /// The provided action is not among the legal actions, or the player
    /// has nothing to do in this step.
    IllegalAction { player: PlayerId },
    /// A player who must act this step submitted no action.
    MissingAction { player: PlayerId },
    /// A player submitted more than one action for one step.
    DuplicateAction { player: PlayerId },
    /// The game has already ended.
    GameOver,
    /// Setup was invalid (bad config, missing content, etc.).
    Setup(String),
    /// The referenced leader is not in the player's hand.
    LeaderNotInHand { player: PlayerId, leader: LeaderId },
    /// The player cannot afford the leader's recruitment cost.
    LeaderCostInfeasible { player: PlayerId, leader: LeaderId },
}

impl std::fmt::Display for GameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl std::error::Error for GameError {}
