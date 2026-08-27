//! Wonder definitions.
//!
//! Each base wonder has up to three stages. Each stage has a build cost and a
//! set of effects granted when built. A wonder is built by burying the
//! current drafted card under the wonder stage (the card's own effect is not
//! applied; only the stage's effects are).

use crate::effects::Effect;
use crate::resources::Cost;
use crate::types::{CardColor, WonderId};

/// One stage of a wonder.
#[derive(Clone, Debug)]
pub struct WonderStage {
    pub cost: Cost,
    pub effects: Vec<Effect>,
}

/// A full wonder definition.
#[derive(Clone, Debug)]
pub struct WonderDefinition {
    pub id: WonderId,
    pub name: &'static str,
    /// Side A of the wonder board (base game). Side B is an alternative layout
    /// with different stage costs/effects; for v0.1 we always use side A.
    pub stages: Vec<WonderStage>,
    /// Free-build chains from this wonder (reserved; base wonders don't chain).
    pub chains_to: &'static [&'static str],
    /// Optional starting resources granted at game setup (none for base A side
    /// beyond stage effects; this is reserved for wonders whose first stage is
    /// free and grants a resource).
    pub base_resource: Option<crate::types::Resource>,
}

impl WonderDefinition {
    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    pub fn stage(&self, index: usize) -> Option<&WonderStage> {
        self.stages.get(index)
    }
}

/// Registry of wonder definitions.
#[derive(Clone, Debug, Default)]
pub struct WonderRegistry {
    defs: Vec<WonderDefinition>,
}

impl WonderRegistry {
    pub fn new() -> WonderRegistry {
        WonderRegistry::default()
    }

    pub fn register(&mut self, def: WonderDefinition) {
        let id = def.id.0 as usize;
        if id >= self.defs.len() {
            self.defs.resize(
                id + 1,
                WonderDefinition {
                    id: WonderId(0),
                    name: "",
                    stages: Vec::new(),
                    chains_to: &[],
                    base_resource: None,
                },
            );
        }
        self.defs[id] = def;
    }

    pub fn get(&self, id: WonderId) -> &WonderDefinition {
        &self.defs[id.0 as usize]
    }

    pub fn try_get(&self, id: WonderId) -> Option<&WonderDefinition> {
        self.defs.get(id.0 as usize)
    }

    pub fn all(&self) -> &[WonderDefinition] {
        &self.defs
    }

    pub fn count(&self) -> usize {
        self.defs.len()
    }
}

/// Per-stage build state for a player's wonder.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct StageState {
    /// Number of stages built so far.
    pub built: u8,
    /// Whether the wonder's maximum stage count has been reached.
    pub max: u8,
}

impl StageState {
    pub fn new(max: u8) -> StageState {
        StageState { built: 0, max }
    }
    pub fn build_next(&mut self) -> bool {
        if self.built < self.max {
            self.built += 1;
            true
        } else {
            false
        }
    }
    pub fn is_complete(&self) -> bool {
        self.built >= self.max
    }
    pub fn next_stage_index(&self) -> u8 {
        self.built
    }
    pub fn built(&self) -> u8 {
        self.built
    }
}

/// Sentinel card colour used for built wonder stages in category matching.
pub fn wonder_category_color() -> CardColor {
    CardColor::Brown
}
