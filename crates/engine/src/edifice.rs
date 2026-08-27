//! Edifice expansion card definitions (Phase 20).
//!
//! Edifice cards represent communal buildings that players can participate in
//! constructing. Each edifice has a participation cost (paid alongside a wonder
//! stage cost) and a reward granted to participants upon construction.
//!
//! Reference: `docs/rules/fandom-edifice.md`.

use crate::effects::Effect;
use crate::resources::Cost;
use crate::types::Age;

/// An edifice card definition.
#[derive(Clone, Debug)]
pub struct EdificeDefinition {
    pub id: u8,
    pub name: &'static str,
    pub age: Age,
    /// Resources/coins required to participate (paid in addition to the wonder
    /// stage cost when the player opts in).
    pub participation_cost: Cost,
    /// Reward granted to each participant when the edifice is constructed
    /// (all participation pawns taken).
    pub reward: Vec<Effect>,
}

/// Registry mapping edifice card IDs to definitions.
#[derive(Clone, Debug, Default)]
pub struct EdificeRegistry {
    defs: Vec<EdificeDefinition>,
}

impl EdificeRegistry {
    pub fn new() -> EdificeRegistry {
        EdificeRegistry::default()
    }

    pub fn register(&mut self, def: EdificeDefinition) {
        let id = def.id as usize;
        if id >= self.defs.len() {
            self.defs.resize(
                id + 1,
                EdificeDefinition {
                    id: 0,
                    name: "",
                    age: Age::I,
                    participation_cost: Cost::free(),
                    reward: Vec::new(),
                },
            );
        }
        self.defs[id] = def;
    }

    pub fn get(&self, id: u8) -> &EdificeDefinition {
        &self.defs[id as usize]
    }

    /// All edifice card IDs belonging to `age`, in registration order.
    pub fn for_age(&self, age: Age) -> Vec<u8> {
        self.defs
            .iter()
            .filter(|d| d.age == age && !d.name.is_empty())
            .map(|d| d.id)
            .collect()
    }

    pub fn count(&self) -> usize {
        self.defs.len()
    }
}
