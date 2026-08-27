//! Card definitions and per-game card sets.
//!
//! Cards are data (spec section 14). A `CardDefinition` describes one unique
//! card type; the `content` crate instantiates concrete card pools. The engine
//! operates on opaque `CardId`s whose definitions are looked up through a
//! [`CardRegistry`] stored in `GameState`.

use crate::effects::Effect;
use crate::resources::Cost;
use crate::types::{Age, CardColor, CardId};

/// A unique card definition.
#[derive(Clone, Debug)]
pub struct CardDefinition {
    pub id: CardId,
    /// Human-readable name; also used as the canonical lookup key for
    /// chain resolution.
    pub name: &'static str,
    pub age: Age,
    pub color: CardColor,
    /// Build cost.
    pub cost: Cost,
    /// Effects applied when the card is built.
    pub effects: Vec<Effect>,
    /// Cards that can be built for free via this card (chaining "build for
    /// free" links). Stored by name to keep the engine free of content
    /// knowledge; resolved against the registry at lookup time.
    pub chains_to: &'static [&'static str],
    /// Names of cards that allow this card to be built for free.
    pub chains_from: &'static [&'static str],
    /// Minimum player count at which one copy of this card is included in the
    /// deck. Multiple entries mean multiple copies (one per threshold).
    pub copies: &'static [u8],
    /// Expansion set this card belongs to (empty = base game).
    pub expansion: &'static str,
}

impl CardDefinition {
    /// A card with no cost, no effects, no chains — useful for tests.
    pub fn placeholder(
        id: CardId,
        name: &'static str,
        age: Age,
        color: CardColor,
    ) -> CardDefinition {
        CardDefinition {
            id,
            name,
            age,
            color,
            cost: Cost::free(),
            effects: Vec::new(),
            chains_to: &[],
            chains_from: &[],
            copies: &[],
            expansion: "",
        }
    }

    pub fn has_effect(&self, e: &Effect) -> bool {
        self.effects.iter().any(|x| x == e)
    }
}

/// A bitset over a fixed maximum number of cards, used to track which cards a
/// player has built. We use a 256-bit set (4×u64), enough for the base game
/// plus expansions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CardSet {
    bits: [u64; 4],
}

impl CardSet {
    const CAP: usize = 256;

    pub fn new() -> CardSet {
        CardSet { bits: [0; 4] }
    }

    fn slot(id: CardId) -> (usize, u64) {
        let i = id.0 as usize;
        // wrap-around safety: keep within 256 bits
        let i = i % CardSet::CAP;
        (i / 64, 1u64 << (i % 64))
    }

    pub fn insert(&mut self, id: CardId) {
        let (w, b) = CardSet::slot(id);
        self.bits[w] |= b;
    }

    pub fn remove(&mut self, id: CardId) {
        let (w, b) = CardSet::slot(id);
        self.bits[w] &= !b;
    }

    pub fn contains(&self, id: CardId) -> bool {
        let (w, b) = CardSet::slot(id);
        self.bits[w] & b != 0
    }

    pub fn len(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| *w == 0)
    }

    pub fn iter(&self) -> impl Iterator<Item = CardId> + '_ {
        (0..CardSet::CAP).filter_map(move |i| {
            let (w, b) = (i / 64, 1u64 << (i % 64));
            if self.bits[w] & b != 0 {
                Some(CardId(i as u32))
            } else {
                None
            }
        })
    }

    pub fn union(&self, other: &CardSet) -> CardSet {
        let mut out = *self;
        for i in 0..4 {
            out.bits[i] |= other.bits[i];
        }
        out
    }
}

/// Registry mapping card ids to definitions. Stored by reference inside
/// `GameState` so all engine lookups share one source of truth.
#[derive(Clone, Debug, Default)]
pub struct CardRegistry {
    defs: Vec<CardDefinition>,
    by_name: std::collections::HashMap<&'static str, CardId>,
}

impl CardRegistry {
    pub fn new() -> CardRegistry {
        CardRegistry::default()
    }

    pub fn len(&self) -> usize {
        self.defs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    /// Register a definition. The id in the definition is authoritative; the
    /// registry grows to accommodate it.
    pub fn register(&mut self, def: CardDefinition) {
        let id = def.id.0 as usize;
        if id >= self.defs.len() {
            self.defs.resize(
                id + 1,
                CardDefinition::placeholder(CardId(0), "", Age::I, CardColor::Brown),
            );
        }
        self.by_name.insert(def.name, def.id);
        self.defs[id] = def;
    }

    pub fn get(&self, id: CardId) -> &CardDefinition {
        &self.defs[id.0 as usize]
    }

    pub fn try_get(&self, id: CardId) -> Option<&CardDefinition> {
        self.defs.get(id.0 as usize)
    }

    pub fn id_by_name(&self, name: &str) -> Option<CardId> {
        self.by_name.get(name).copied()
    }

    pub fn all(&self) -> &[CardDefinition] {
        &self.defs
    }

    /// Iterate over definitions whose `copies` field is non-empty.
    pub fn playable_cards(&self) -> impl Iterator<Item = &CardDefinition> {
        self.defs.iter().filter(|d| !d.copies.is_empty())
    }

    /// Build the card pool for `age` at `players` players: one `CardId` per
    /// copy whose minimum-player marker is `<= players`. Pure engine logic;
    /// the `content` crate only fills `copies`.
    pub fn age_deck(&self, age: crate::types::Age, players: u8) -> Vec<CardId> {
        let mut deck = Vec::new();
        for def in &self.defs {
            if def.name.is_empty() || def.age != age {
                continue;
            }
            for &marker in def.copies {
                if marker <= players {
                    deck.push(def.id);
                }
            }
        }
        deck
    }
}
