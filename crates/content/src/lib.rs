//! Declarative 7 Wonders base-game content (Second Edition reconstruction).
//!
//! The `content` crate knows about specific cards and wonders; the `engine`
//! crate does not. See `base` for the card/wonder tables and `deck` for the
//! registries and deck construction.

pub mod armada;
pub mod babel;
pub mod base;
pub mod cities;
pub mod deck;
pub mod edifice;
pub mod leaders;

pub use armada::{armada_cards, armada_wonders};
pub use babel::{build_babel_tile_registry, build_great_project_registry};
pub use base::{RawCard, RawWonder, base_cards, base_wonders};
pub use cities::{cities_cards, cities_wonders};
pub use deck::BaseContent;
pub use edifice::{build_edifice_registry, edifice_wonders};
