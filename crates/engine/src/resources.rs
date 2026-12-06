//! Resource sets, costs, and production state.
//!
//! Resources are the economic backbone of 7 Wonders. A player's ability to
//! pay for a card depends on:
//!
//! - own fixed production (brown/grey cards),
//! - choice production ("or" resources, Caravansery/Forum, etc.),
//! - neighbour production available for purchase,
//! - per-direction/per-category discounts (trading posts, marketplace),
//! - coins.
//!
//! This module provides the data structures. Enumeration of legal payment
//! plans lives in [`payment`].

use crate::types::{Resource, ResourceCategory};

/// A bitmask over the seven resources, used to represent "one of these".
/// Bit `i` corresponds to [`Resource::ALL`][i].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ResourceSet(pub u8);

impl ResourceSet {
    pub const EMPTY: ResourceSet = ResourceSet(0);

    /// Set of all four raw materials (Wood, Stone, Clay, Ore).
    pub const RAW: ResourceSet = ResourceSet(0b0000_1111);
    /// Set of all three manufactured goods (Glass, Papyrus, Loom).
    pub const MANUFACTURED: ResourceSet = ResourceSet(0b0111_0000);
    /// All seven resources.
    pub const ALL: ResourceSet = ResourceSet(0b0111_1111);

    pub fn single(r: Resource) -> ResourceSet {
        ResourceSet(1 << r.index())
    }

    pub fn from_category(cat: ResourceCategory) -> ResourceSet {
        match cat {
            ResourceCategory::Raw => ResourceSet::RAW,
            ResourceCategory::Manufactured => ResourceSet::MANUFACTURED,
            ResourceCategory::Any => ResourceSet::ALL,
        }
    }

    pub fn insert(&mut self, r: Resource) {
        self.0 |= 1 << r.index();
    }
    pub fn remove(&mut self, r: Resource) {
        self.0 &= !(1 << r.index());
    }
    pub fn contains(self, r: Resource) -> bool {
        self.0 & (1 << r.index()) != 0
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub fn count(self) -> u32 {
        self.0.count_ones()
    }
    pub fn union(self, other: ResourceSet) -> ResourceSet {
        ResourceSet(self.0 | other.0)
    }
    pub fn iter(self) -> impl Iterator<Item = Resource> {
        (0..7).filter_map(move |i| {
            if self.0 & (1 << i) != 0 {
                Some(Resource::from_index(i))
            } else {
                None
            }
        })
    }
}

/// A requirement that must be satisfied to build a card or a wonder stage.
/// It is a coin amount plus a multiset of resources.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Cost {
    pub coins: u16,
    /// Count required per resource.
    pub resources: [u8; 7],
}

impl Cost {
    pub fn free() -> Cost {
        Cost::default()
    }

    pub fn coins(coins: u16) -> Cost {
        Cost {
            coins,
            resources: [0; 7],
        }
    }

    pub fn one(r: Resource) -> Cost {
        let mut c = Cost::default();
        c.resources[r.index()] = 1;
        c
    }

    pub fn from_counts(coins: u16, resources: [u8; 7]) -> Cost {
        Cost { coins, resources }
    }

    pub fn add(&mut self, r: Resource, n: u8) {
        self.resources[r.index()] += n;
    }

    pub fn add_resource(&mut self, r: Resource) {
        self.add(r, 1);
    }

    pub fn add_coins(&mut self, n: u16) {
        self.coins += n;
    }

    pub fn resource_count(&self) -> u32 {
        self.resources.iter().map(|&c| c as u32).sum()
    }

    pub fn is_free(&self) -> bool {
        self.coins == 0 && self.resource_count() == 0
    }

    /// Iterate over (resource, required count) for resources with count > 0.
    pub fn required_iter(&self) -> impl Iterator<Item = (Resource, u8)> + '_ {
        self.resources
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, c)| *c > 0)
            .map(|(i, c)| (Resource::from_index(i), c))
    }
}

/// A single "choice" production slot: `amount` resources, each independently
/// selectable from `allowed`. For a plain "1 of two resources" brown card,
/// `amount = 1`. For Caravansery/Forum, `amount = 2`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Choice {
    pub amount: u8,
    pub allowed: ResourceSet,
}

impl Choice {
    pub fn one(allowed: ResourceSet) -> Choice {
        Choice { amount: 1, allowed }
    }
    pub fn new(amount: u8, allowed: ResourceSet) -> Choice {
        Choice { amount, allowed }
    }
}

/// Aggregate production of a player: fixed per-resource counts plus a list of
/// independent choice slots.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Production {
    pub fixed: [u8; 7],
    choices: Vec<Choice>,
    /// `supply[mask]`: total amount of the choice slots that can produce at
    /// least one resource in `mask` (a [`ResourceSet`] bitmask). Kept in sync
    /// by [`Production::add_choice`]; the payment solver reads it.
    supply: [u8; 128],
}

impl Default for Production {
    fn default() -> Production {
        Production {
            fixed: [0; 7],
            choices: Vec::new(),
            supply: [0; 128],
        }
    }
}

impl Production {
    pub fn empty() -> Production {
        Production::default()
    }

    pub fn fixed_one(r: Resource) -> Production {
        let mut p = Production::empty();
        p.fixed[r.index()] += 1;
        p
    }

    pub fn add_fixed(&mut self, r: Resource, n: u8) {
        self.fixed[r.index()] += n;
    }

    pub fn add_choice(&mut self, choice: Choice) {
        for (mask, supply) in self.supply.iter_mut().enumerate() {
            if mask as u8 & choice.allowed.0 != 0 {
                *supply = supply.saturating_add(choice.amount);
            }
        }
        self.choices.push(choice);
    }

    /// Undo [`Production::add_fixed`] (a card removed by an Edifice penalty).
    pub fn remove_fixed(&mut self, r: Resource, n: u8) {
        assert!(self.fixed[r.index()] >= n, "removing unproduced {r:?}");
        self.fixed[r.index()] -= n;
    }

    /// Undo [`Production::add_choice`] for one slot equal to `choice`.
    pub fn remove_choice(&mut self, choice: &Choice) {
        let pos = self.choices.iter().position(|c| c == choice);
        self.choices
            .remove(pos.expect("removing an unproduced choice"));
        for (mask, supply) in self.supply.iter_mut().enumerate() {
            if mask as u8 & choice.allowed.0 != 0 {
                *supply -= choice.amount;
            }
        }
    }

    pub fn choices(&self) -> &[Choice] {
        &self.choices
    }

    /// Total amount of choice slots able to produce some resource in `mask`.
    pub fn choice_supply(&self, mask: u8) -> u8 {
        self.supply[mask as usize & 0x7f]
    }

    /// Every resource this production can make at least one of.
    pub fn producible(&self) -> ResourceSet {
        let fixed = (0..7)
            .filter(|&r| self.fixed[r] > 0)
            .fold(0u8, |set, r| set | 1 << r);
        let chosen = self.choices.iter().fold(0u8, |set, c| set | c.allowed.0);
        ResourceSet(fixed | chosen)
    }

    pub fn fixed_count(&self, r: Resource) -> u8 {
        self.fixed[r.index()]
    }

    /// Total number of independent choice slots.
    pub fn choice_slots(&self) -> usize {
        self.choices.iter().map(|c| c.amount as usize).sum()
    }

    /// Does this production trivially cover a single-resource requirement?
    /// (Fixed only — choices need the payment solver.)
    pub fn fixed_covers(&self, r: Resource, n: u8) -> bool {
        self.fixed[r.index()] >= n
    }

    /// Deep clone convenience (already Clone).
    pub fn duplicate(&self) -> Production {
        self.clone()
    }
}

/// A per-direction, per-category trading discount. A resource purchased from
/// `direction` in `category` costs 1 coin instead of 2.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Discount {
    pub direction: crate::types::Direction,
    pub category: ResourceCategory,
}

/// The default coin price per resource bought from a neighbour without a
/// discount.
pub const NEIGHBOR_RESOURCE_PRICE: u16 = 2;
/// The discounted coin price per resource.
pub const DISCOUNTED_RESOURCE_PRICE: u16 = 1;
