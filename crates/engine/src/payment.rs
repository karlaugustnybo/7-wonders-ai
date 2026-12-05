//! Payment engine (spec section 18).
//!
//! Resources in 7 Wonders are a *capability*, not a consumable: paying for a
//! card does not deplete a player's production. Only coins are spent. The
//! coin requirement of the cost goes to the bank; coins paid for resources
//! bought from neighbours go to those neighbours.
//!
//! A [`PaymentPlan`] captures one strategically distinct way to satisfy a
//! [`Cost`]: how many of each resource are bought from the left neighbour, how
//! many from the right neighbour, and the total coins spent. Own production
//! covers the remainder. Distinct (left, right) distributions are distinct
//! actions, matching the spec's intent that "buy east" and "buy west" be
//! distinguishable.

use crate::resources::{
    Cost, DISCOUNTED_RESOURCE_PRICE, Discount, NEIGHBOR_RESOURCE_PRICE, Production,
};
use crate::state::GameState;
use crate::types::{Direction, PlayerId, Resource, ResourceCategory};

/// A multiset over the seven resources, indexed by [`Resource::index`].
pub type ResourceCounts = [u8; 7];

/// Why a build costs nothing (or not).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FreeReason {
    /// Paid in coins and/or neighbour purchases.
    Paid,
    /// Free via card chaining (a built card links to this one).
    Chain,
    /// Free via an Olympia Wonder power (first of a colour, first or last of
    /// an Age).
    Wonder,
    /// Built for free from the discard pile (Halikarnassos).
    Discard,
}

/// One feasible way to pay a [`Cost`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PaymentPlan {
    /// Resources bought from the left neighbour, per resource.
    pub left: ResourceCounts,
    /// Resources bought from the right neighbour, per resource.
    pub right: ResourceCounts,
    /// Total coins spent = `cost.coins` + `coins_left` + `coins_right`.
    pub coins: u16,
    /// Coins paid to the left neighbour for purchased resources.
    pub coins_left: u16,
    /// Coins paid to the right neighbour for purchased resources.
    pub coins_right: u16,
    /// Whether and why this plan is free.
    pub free: FreeReason,
}

impl PaymentPlan {
    /// Free build (chaining) — no coins, no purchases.
    pub fn free() -> PaymentPlan {
        PaymentPlan {
            left: [0; 7],
            right: [0; 7],
            coins: 0,
            coins_left: 0,
            coins_right: 0,
            free: FreeReason::Chain,
        }
    }

    /// Free build via an Olympia Wonder power.
    pub fn wonder() -> PaymentPlan {
        PaymentPlan {
            free: FreeReason::Wonder,
            ..PaymentPlan::free()
        }
    }

    /// Free build from the discard pile (Halikarnassos).
    pub fn discard() -> PaymentPlan {
        PaymentPlan {
            free: FreeReason::Discard,
            ..PaymentPlan::free()
        }
    }

    /// Pure own-production / coin payment, no neighbour purchases.
    pub fn own_only(coins: u16) -> PaymentPlan {
        PaymentPlan {
            left: [0; 7],
            right: [0; 7],
            coins,
            coins_left: 0,
            coins_right: 0,
            free: FreeReason::Paid,
        }
    }

    pub fn total_purchased(&self) -> u32 {
        self.left
            .iter()
            .chain(self.right.iter())
            .map(|c| *c as u32)
            .sum()
    }

    pub fn purchased_left(&self) -> u32 {
        self.left.iter().map(|c| *c as u32).sum()
    }
    pub fn purchased_right(&self) -> u32 {
        self.right.iter().map(|c| *c as u32).sum()
    }
    pub fn is_free(&self) -> bool {
        self.free != FreeReason::Paid
    }
}

/// Price per unit of each resource bought from `direction`, given the
/// player's discounts. Raw and manufactured goods are discounted independently.
fn unit_prices(discounts: &[Discount], direction: Direction) -> [u16; 7] {
    let (mut raw, mut manufactured) = (NEIGHBOR_RESOURCE_PRICE, NEIGHBOR_RESOURCE_PRICE);
    for d in discounts.iter().filter(|d| d.direction == direction) {
        match d.category {
            ResourceCategory::Raw => raw = DISCOUNTED_RESOURCE_PRICE,
            ResourceCategory::Manufactured => manufactured = DISCOUNTED_RESOURCE_PRICE,
            ResourceCategory::Any => {
                (raw, manufactured) = (DISCOUNTED_RESOURCE_PRICE, DISCOUNTED_RESOURCE_PRICE)
            }
        }
    }
    std::array::from_fn(|i| {
        if Resource::from_index(i).is_raw() {
            raw
        } else {
            manufactured
        }
    })
}

/// Can `production` produce the multiset `required`?
///
/// Each choice slot can split its `amount` across its allowed resources, so
/// this is a bipartite transportation problem. By max-flow/min-cut (Hall's
/// condition) it is feasible iff every subset `T` of the resources short after
/// fixed production is owed no more than the slots touching `T` supply. There
/// are at most 2^7 subsets and `Production` caches the supply per subset.
pub fn can_produce(production: &Production, required: &ResourceCounts) -> bool {
    let mut deficit = [0u16; 7];
    let mut mask = 0u8;
    for i in 0..7 {
        if required[i] > production.fixed[i] {
            deficit[i] = (required[i] - production.fixed[i]) as u16;
            mask |= 1 << i;
        }
    }
    let mut t = mask;
    while t != 0 {
        let mut need = 0u16;
        let mut bits = t;
        while bits != 0 {
            need += deficit[bits.trailing_zeros() as usize];
            bits &= bits - 1;
        }
        if need > production.choice_supply(t) as u16 {
            return false;
        }
        t = (t - 1) & mask;
    }
    true
}

/// Enumerate every strategically distinct [`PaymentPlan`] for `player` to pay
/// `cost`, given the current table state. Returns an empty vector if the cost
/// cannot be paid.
///
/// The enumeration covers all feasible (left, right) purchase distributions.
/// Own production covers the remainder. When own production alone fully covers
/// the resource requirement, only the no-purchase plan is emitted (purchase
/// plans that waste coins are suppressed as dominated). Plans are ordered by
/// (coins, left, right).
pub fn payment_options(state: &GameState, player: PlayerId, cost: &Cost) -> Vec<PaymentPlan> {
    let mut out = Vec::new();
    PaymentContext::new(state, player).options_into(cost, &mut out);
    out
}

/// What [`payment_options`] needs to know about one player's seat: their
/// production, coins and discounts and their neighbours' production. Build it
/// once to price many costs in the same state.
pub struct PaymentContext<'a> {
    own: &'a Production,
    left: &'a Production,
    right: &'a Production,
    /// Per-resource upper bounds: fixed plus every slot allowing it.
    own_cap: [u8; 7],
    left_cap: [u8; 7],
    right_cap: [u8; 7],
    total_cap: [u8; 7],
    left_prices: [u16; 7],
    right_prices: [u16; 7],
    available_coins: u16,
}

impl<'a> PaymentContext<'a> {
    pub fn new(state: &'a GameState, player: PlayerId) -> PaymentContext<'a> {
        let p = state.player(player);
        let own = &p.production;
        let left = &state.player(state.left(player)).production;
        let right = &state.player(state.right(player)).production;
        let (own_cap, left_cap, right_cap) = (capacity(own), capacity(left), capacity(right));
        PaymentContext {
            own,
            left,
            right,
            own_cap,
            left_cap,
            right_cap,
            total_cap: std::array::from_fn(|r| {
                own_cap[r]
                    .saturating_add(left_cap[r])
                    .saturating_add(right_cap[r])
            }),
            left_prices: unit_prices(&p.discounts, Direction::Left),
            right_prices: unit_prices(&p.discounts, Direction::Right),
            available_coins: p.coins,
        }
    }

    /// [`payment_options`] for `cost`, appended to `out`.
    pub fn options_into(&self, cost: &Cost, out: &mut Vec<PaymentPlan>) {
        let required: ResourceCounts = cost.resources;
        // Cheapest reject (most calls end here): some resource exceeds what
        // all three seats together can make. Branch-free so it vectorizes.
        let over = required
            .iter()
            .zip(&self.total_cap)
            .fold(false, |over, (&c, &cap)| over | (c > cap));
        if over {
            return;
        }

        // Cheap reject (most calls end here): what own production
        // cannot cover must be bought within the neighbours' capacity, at no
        // less than the lower of the two prices.
        let mut indices = [0usize; 7];
        let mut n = 0;
        let mut min_coins = cost.coins;
        let mut own_short = false;
        for (r, &c) in required.iter().enumerate() {
            if c == 0 {
                continue;
            }
            indices[n] = r;
            n += 1;
            let must_buy = c.saturating_sub(self.own_cap[r]);
            if must_buy > self.left_cap[r].saturating_add(self.right_cap[r]) {
                return;
            }
            own_short |= must_buy > 0;
            let price = self.left_prices[r].min(self.right_prices[r]);
            min_coins = min_coins.saturating_add(price * must_buy as u16);
        }
        // No resources, or own production covers them: the only
        // non-dominated plan is the coin payment. Chaining is handled by the
        // caller via PaymentPlan::free().
        if !own_short && (n == 0 || can_produce(self.own, &required)) {
            if cost.coins <= self.available_coins {
                out.push(PaymentPlan::own_only(cost.coins));
            }
            return;
        }
        if min_coins > self.available_coins {
            return;
        }
        let start = out.len();
        let partitions = Partitions {
            ctx: self,
            required,
            base_coins: cost.coins,
        };
        partitions.enumerate(&indices[..n], Split::default(), out);
        // Each (left, right) split is visited once, so the key is unique.
        out[start..].sort_unstable_by(|a, b| {
            a.coins
                .cmp(&b.coins)
                .then(a.left.cmp(&b.left))
                .then(a.right.cmp(&b.right))
        });
    }
}

fn capacity(prod: &Production) -> [u8; 7] {
    std::array::from_fn(|r| prod.fixed[r].saturating_add(prod.choice_supply(1 << r)))
}

struct Partitions<'c, 'a> {
    ctx: &'c PaymentContext<'a>,
    required: ResourceCounts,
    base_coins: u16,
}

/// A running split: what each side has been asked for so far.
#[derive(Clone, Copy, Default)]
struct Split {
    left: ResourceCounts,
    right: ResourceCounts,
    own_demand: Demand,
    left_demand: Demand,
    right_demand: Demand,
    coins_left: u16,
    coins_right: u16,
}

impl Partitions<'_, '_> {
    /// Split each required resource in `indices` between left, right and own
    /// production, pushing every affordable, producible split. Producibility
    /// and price only get worse as a side is asked for more, so the loops
    /// stop at the first failure.
    fn enumerate(&self, indices: &[usize], split: Split, out: &mut Vec<PaymentPlan>) {
        let ctx = self.ctx;
        let Some((&r, rest)) = indices.split_first() else {
            out.push(PaymentPlan {
                left: split.left,
                right: split.right,
                coins: self.coins(split.coins_left, split.coins_right),
                coins_left: split.coins_left,
                coins_right: split.coins_right,
                free: FreeReason::Paid,
            });
            return;
        };
        let total = self.required[r];
        for a in 0..=total {
            let Some(left_demand) = split.left_demand.with(ctx.left, r, a) else {
                break;
            };
            let coins_left = split
                .coins_left
                .saturating_add(ctx.left_prices[r] * a as u16);
            if self.coins(coins_left, split.coins_right) > ctx.available_coins {
                break;
            }
            for b in 0..=(total - a) {
                let Some(right_demand) = split.right_demand.with(ctx.right, r, b) else {
                    break;
                };
                let coins_right = split
                    .coins_right
                    .saturating_add(ctx.right_prices[r] * b as u16);
                if self.coins(coins_left, coins_right) > ctx.available_coins {
                    break;
                }
                let Some(own_demand) = split.own_demand.with(ctx.own, r, total - a - b) else {
                    continue;
                };
                let mut next = Split {
                    own_demand,
                    left_demand,
                    right_demand,
                    coins_left,
                    coins_right,
                    ..split
                };
                next.left[r] = a;
                next.right[r] = b;
                self.enumerate(rest, next, out);
            }
        }
    }

    fn coins(&self, coins_left: u16, coins_right: u16) -> u16 {
        self.base_coins
            .saturating_add(coins_left)
            .saturating_add(coins_right)
    }
}

/// Resources one production source has been asked for, as the deficit left
/// after its fixed production.
#[derive(Clone, Copy, Default)]
struct Demand {
    deficit: [u16; 7],
    mask: u8,
}

impl Demand {
    /// This demand plus `n` units of resource `r` (not yet demanded), if
    /// `prod` can still produce all of it. Subsets of resources without `r`
    /// were checked when their resources were added, so only the subsets
    /// containing `r` need Hall's condition (see [`can_produce`]).
    fn with(self, prod: &Production, r: usize, n: u8) -> Option<Demand> {
        if n <= prod.fixed[r] {
            return Some(self);
        }
        let d = (n - prod.fixed[r]) as u16;
        let bit = 1u8 << r;
        let mut t = self.mask;
        loop {
            let mut need = d;
            let mut bits = t;
            while bits != 0 {
                need += self.deficit[bits.trailing_zeros() as usize];
                bits &= bits - 1;
            }
            if need > prod.choice_supply(t | bit) as u16 {
                return None;
            }
            if t == 0 {
                break;
            }
            t = (t - 1) & self.mask;
        }
        let mut next = self;
        next.deficit[r] = d;
        next.mask |= bit;
        Some(next)
    }
}

/// Cheapest feasible plan, or `None` if the cost cannot be paid at all.
pub fn cheapest_payment(state: &GameState, player: PlayerId, cost: &Cost) -> Option<PaymentPlan> {
    payment_options(state, player, cost)
        .into_iter()
        .min_by_key(|p| p.coins)
}

/// Whether `player` can pay `cost` by any means (including chaining, which the
/// caller should check separately).
pub fn can_pay(state: &GameState, player: PlayerId, cost: &Cost) -> bool {
    !payment_options(state, player, cost).is_empty()
}

/// Total coins a plan spends (alias kept for readability).
pub fn plan_coins(plan: &PaymentPlan) -> u16 {
    plan.coins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{Choice, ResourceSet};

    fn prod_fixed(counts: &[u8]) -> Production {
        let mut p = Production::empty();
        for (i, &c) in counts.iter().enumerate() {
            p.fixed[i] = c;
        }
        p
    }

    #[test]
    fn fixed_covers() {
        let p = prod_fixed(&[2, 0, 0, 0, 0, 0, 0]); // 2 wood
        assert!(can_produce(&p, &[2, 0, 0, 0, 0, 0, 0]));
        assert!(!can_produce(&p, &[3, 0, 0, 0, 0, 0, 0]));
        assert!(!can_produce(&p, &[1, 1, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn choice_covers() {
        let mut p = Production::empty();
        p.add_choice(Choice::one(ResourceSet(0b0000_0011))); // wood or stone
        // need 1 wood
        assert!(can_produce(&p, &[1, 0, 0, 0, 0, 0, 0]));
        // need 1 wood AND 1 stone -> only one choice slot of amount 1
        assert!(!can_produce(&p, &[1, 1, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn caravansery_covers_two_raw() {
        let mut p = Production::empty();
        p.add_choice(Choice::new(2, ResourceSet::RAW));
        // 2 wood
        assert!(can_produce(&p, &[2, 0, 0, 0, 0, 0, 0]));
        // 1 wood + 1 stone
        assert!(can_produce(&p, &[1, 1, 0, 0, 0, 0, 0]));
        // 1 wood + 1 glass (glass not allowed)
        assert!(!can_produce(&p, &[1, 0, 0, 0, 1, 0, 0]));
        // 3 raw (exceeds capacity)
        assert!(!can_produce(&p, &[3, 0, 0, 0, 0, 0, 0]));
    }
}
