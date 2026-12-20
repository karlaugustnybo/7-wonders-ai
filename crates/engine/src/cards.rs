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

    /// Members in ascending id order.
    pub fn iter(&self) -> impl Iterator<Item = CardId> + '_ {
        self.bits.iter().enumerate().flat_map(|(w, &word)| {
            let mut bits = word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let i = bits.trailing_zeros();
                bits &= bits - 1;
                Some(CardId(w as u32 * 64 + i))
            })
        })
    }

    pub fn intersects(&self, other: &CardSet) -> bool {
        (0..4).any(|i| self.bits[i] & other.bits[i] != 0)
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
    /// Per card id: the built cards that make it free via chaining. Derived
    /// from names on first use and reset by `register`.
    chain_sources: std::sync::OnceLock<Vec<CardSet>>,
    /// Per card id: every card with the same name, itself included. Derived
    /// on first use and reset by `register`, like `chain_sources`.
    same_name: std::sync::OnceLock<Vec<CardSet>>,
    /// Armada Island cards, indexed by id.
    pub islands: Vec<crate::armada::IslandDefinition>,
    /// Armada shipyard board, shared by every seat (see [`crate::armada`]).
    pub shipyard: Option<crate::armada::ShipyardBoard>,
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
        assert!(id < CardSet::CAP, "card id {id} exceeds CardSet capacity");
        self.by_name.insert(def.name, def.id);
        self.defs[id] = def;
        self.chain_sources = std::sync::OnceLock::new();
        self.same_name = std::sync::OnceLock::new();
    }

    /// Cards whose presence among a player's built cards lets them build `id`
    /// for free: either `id` lists the card's name in `chains_from`, or the
    /// card lists `id`'s name in `chains_to`.
    pub fn chain_sources(&self, id: CardId) -> &CardSet {
        &self.chain_sources.get_or_init(|| {
            self.defs
                .iter()
                .map(|def| {
                    let mut set = CardSet::new();
                    for src in &self.defs {
                        if src.name.is_empty() {
                            continue;
                        }
                        if def.chains_from.contains(&src.name) || src.chains_to.contains(&def.name)
                        {
                            set.insert(src.id);
                        }
                    }
                    set
                })
                .collect()
        })[id.0 as usize]
    }

    /// Every card named like `id`, `id` included. A player may not build a
    /// card when their built cards intersect this set (the Age I and Age II
    /// grey cards share names), and a bitset test is far cheaper in the
    /// legal-move loop than comparing names.
    pub fn same_name(&self, id: CardId) -> &CardSet {
        &self.same_name.get_or_init(|| {
            let mut by_name: std::collections::HashMap<&str, CardSet> =
                std::collections::HashMap::new();
            // Placeholders (empty names) fill gaps in the ids; no hand holds one.
            for def in self.defs.iter().filter(|def| !def.name.is_empty()) {
                by_name.entry(def.name).or_default().insert(def.id);
            }
            let named = |def: &CardDefinition| by_name.get(def.name).copied().unwrap_or_default();
            self.defs.iter().map(named).collect()
        })[id.0 as usize]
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
