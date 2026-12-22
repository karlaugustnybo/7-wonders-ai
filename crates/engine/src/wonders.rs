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

/// Which face of a Wonder board is in play. Second Edition calls the faces
/// Day (the old side A) and Night (side B).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WonderSide {
    Day,
    Night,
}

/// One side of one Wonder board. Each side is registered as its own
/// definition, so a board with both sides has two ids sharing a `name`.
#[derive(Clone, Debug)]
pub struct WonderDefinition {
    pub id: WonderId,
    pub name: &'static str,
    pub side: WonderSide,
    /// Content module the board ships in: `""` for the base game, otherwise
    /// the expansion name (`"leaders"`, `"cities"`, ...).
    pub expansion: &'static str,
    pub stages: Vec<WonderStage>,
    /// Free-build chains from this wonder (reserved; base wonders don't chain).
    pub chains_to: &'static [&'static str],
    /// Resource printed on the board, produced from the start of the game.
    pub base_resource: Option<crate::types::Resource>,
    /// Powers printed on the board, applied at setup (Roma's leader costs).
    pub power: Vec<crate::effects::Effect>,
}

impl WonderDefinition {
    pub fn num_stages(&self) -> usize {
        self.stages.len()
    }

    pub fn stage(&self, index: usize) -> Option<&WonderStage> {
        self.stages.get(index)
    }

    /// How many ways stage `index` can be built: 2 where its builder picks
    /// one of two effects (Carthage), otherwise 1.
    pub fn stage_options(&self, index: usize) -> u8 {
        match self.stages[index].effects.as_slice() {
            [Effect::OneOf(options)] => options.len() as u8,
            _ => 1,
        }
    }

    /// What building stage `index` gives with its `option`-th choice; an
    /// ordinary stage has only option 0.
    pub fn stage_effects(&self, index: usize, option: u8) -> &[Effect] {
        match self.stages[index].effects.as_slice() {
            [Effect::OneOf(options)] => options[option as usize],
            effects => {
                assert_eq!(option, 0, "an ordinary stage offers no choice");
                effects
            }
        }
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
                    side: WonderSide::Day,
                    expansion: "",
                    stages: Vec::new(),
                    chains_to: &[],
                    base_resource: None,
                    power: Vec::new(),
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

    /// The id of `side` of the board named `name`, if registered.
    pub fn find(&self, name: &str, side: WonderSide) -> Option<WonderId> {
        self.defs
            .iter()
            .find(|d| d.name == name && d.side == side)
            .map(|d| d.id)
    }
}

/// Which stages of a player's wonder are built.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct StageState {
    /// Built stages, one bit per stage index.
    pub built_mask: u8,
    /// Built stages whose builder took the second of two effects
    /// ([`WonderDefinition::stage_options`]), one bit per stage index.
    pub second_mask: u8,
    /// Stages on the board.
    pub max: u8,
    /// Stages may be built in any order (Siracusa); otherwise left to right.
    pub any_order: bool,
}

impl StageState {
    pub fn new(max: u8) -> StageState {
        assert!(max <= 8, "a board has at most 8 stages");
        StageState {
            built_mask: 0,
            second_mask: 0,
            max,
            any_order: false,
        }
    }

    pub fn build(&mut self, stage: u8, option: u8) {
        assert!(self.can_build(stage), "stage {stage} is not buildable");
        assert!(option < 2, "a stage offers at most two effects");
        self.built_mask |= 1 << stage;
        self.second_mask |= option << stage;
    }

    /// The effect taken when `stage` was built.
    pub fn option(&self, stage: u8) -> u8 {
        self.second_mask >> stage & 1
    }

    pub fn is_built(&self, stage: u8) -> bool {
        self.built_mask & (1 << stage) != 0
    }

    pub fn is_complete(&self) -> bool {
        self.built() >= self.max
    }

    /// Number of stages built.
    pub fn built(&self) -> u8 {
        self.built_mask.count_ones() as u8
    }

    /// Indices of the built stages, in board order.
    pub fn built_stages(&self) -> impl Iterator<Item = u8> + '_ {
        (0..self.max).filter(|&stage| self.is_built(stage))
    }

    /// Indices of the stages that can be built next.
    pub fn buildable(&self) -> impl Iterator<Item = u8> + '_ {
        (0..self.max).filter(|&stage| self.can_build(stage))
    }

    pub fn can_build(&self, stage: u8) -> bool {
        if stage >= self.max || self.is_built(stage) {
            return false;
        }
        self.any_order || stage == self.built()
    }
}

/// Sentinel card colour used for built wonder stages in category matching.
pub fn wonder_category_color() -> CardColor {
    CardColor::Brown
}
