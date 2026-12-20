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
//!
//! Neighbours sell only what their starting resource and Brown and Grey cards
//! produce (`PlayerState::trade_production`). Plans record the coins paid to
//! each neighbour after the Cities rebates. A [`Purchase`] sums everything
//! one action pays for (a card plus a naval construction, a stage plus an
//! Edifice participation), since production serves the whole turn once.

use std::borrow::Cow;

use crate::resources::{
    Choice, Cost, DISCOUNTED_RESOURCE_PRICE, Discount, NEIGHBOR_RESOURCE_PRICE, Production,
    ResourceSet,
};
use crate::state::GameState;
use crate::types::{Direction, ExtendedDirection, PlayerId, Resource, ResourceCategory};

/// A multiset over the seven resources, indexed by [`Resource::index`].
pub type ResourceCounts = [u8; 7];

/// Why a build costs nothing (or not).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FreeReason {
    /// Paid in coins and/or neighbour purchases.
    Paid,
    /// Free via card chaining (a built card links to this one).
    Chain,
    /// Free via a Wonder or Leader power: Olympia (first of a colour, first
    /// or last of an Age) or Ramses (Purple cards).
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
    /// Resources bought from the bank at 1 coin each (Bilkis: at most 1).
    /// Included in `coins`.
    pub bank: u8,
    /// Resources bought for 1 coin each from the seat two to the left
    /// (Armada Emporiums). Included in `coins`.
    pub far_left: ResourceCounts,
    /// The same from the seat two to the right.
    pub far_right: ResourceCounts,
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
            bank: 0,
            far_left: [0; 7],
            far_right: [0; 7],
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
            bank: 0,
            far_left: [0; 7],
            far_right: [0; 7],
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
    /// Borrowed unless a Secret Warehouse or Black Market adds a slot.
    own: Cow<'a, Production>,
    left: &'a Production,
    right: &'a Production,
    /// Per-resource upper bounds: fixed plus every slot allowing it.
    own_cap: [u8; 7],
    left_cap: [u8; 7],
    right_cap: [u8; 7],
    /// `left_cap + right_cap`: the most either neighbour may be asked for.
    trade_cap: [u8; 7],
    left_prices: [u16; 7],
    right_prices: [u16; 7],
    /// The lower of the two prices, a bound on what a purchase costs.
    min_prices: [u16; 7],
    left_rebate: Rebate,
    right_rebate: Rebate,
    available_coins: u16,
    /// Armada Emporiums: what the seats two away sell, and how many
    /// resources a turn may come from each.
    far_left: &'a Production,
    far_right: &'a Production,
    far_left_max: u8,
    far_right_max: u8,
}

/// Coins taken off one purchase from one neighbour.
#[derive(Clone, Copy, Default)]
struct Rebate {
    /// Clandestine Wharf: 1 coin off one resource, once per turn.
    wharf: bool,
    /// Smuggler's Cache: 1 coin off the neighbour's starting resource, which
    /// the board produces once.
    start: Option<usize>,
}

impl Rebate {
    /// Coins paid for `bought`, which costs `raw` before the rebate. Never
    /// decreases as more is bought, so the enumeration may prune on it.
    fn net(self, raw: u16, bought: &ResourceCounts) -> u16 {
        let start = self.start.is_some_and(|r| bought[r] > 0);
        let off = u16::from(self.wharf) + u16::from(start);
        raw - off.min(raw)
    }

    fn max(self) -> u16 {
        u16::from(self.wharf) + u16::from(self.start.is_some())
    }
}

impl<'a> PaymentContext<'a> {
    pub fn new(state: &'a GameState, player: PlayerId) -> PaymentContext<'a> {
        let p = state.player(player);
        let own = own_production(p);
        let left_seat = state.player(state.left(player));
        let right_seat = state.player(state.right(player));
        let left = &left_seat.trade_production;
        let right = &right_seat.trade_production;
        let (own_cap, left_cap, right_cap) = (capacity(&own), capacity(left), capacity(right));
        let far = |direction| {
            let seat = crate::armada::far_seat(state, player, direction);
            &state.player(seat).trade_production
        };
        let start = |seat: &crate::state::PlayerState| {
            if !p.starting_resource_rebate {
                return None;
            }
            let resource = state.wonder_def(seat.wonder).base_resource;
            resource.map(|r| r.index())
        };
        let left_prices = unit_prices(&p.discounts, Direction::Left);
        let right_prices = unit_prices(&p.discounts, Direction::Right);
        PaymentContext {
            left_rebate: Rebate {
                wharf: p.rebate_left,
                start: start(left_seat),
            },
            right_rebate: Rebate {
                wharf: p.rebate_right,
                start: start(right_seat),
            },
            own,
            left,
            right,
            own_cap,
            left_cap,
            right_cap,
            trade_cap: std::array::from_fn(|r| left_cap[r].saturating_add(right_cap[r])),
            min_prices: std::array::from_fn(|r| left_prices[r].min(right_prices[r])),
            left_prices,
            right_prices,
            available_coins: p.coins,
            far_left: far(ExtendedDirection::LeftLeft),
            far_right: far(ExtendedDirection::RightRight),
            far_left_max: p.armada.far_trade[1],
            far_right_max: p.armada.far_trade[0],
        }
    }

    /// [`payment_options`] for `cost`, appended to `out`. Inlined into its
    /// callers, since most calls end in the cheap checks and a call's
    /// register saves would cost more than they do.
    #[inline]
    pub fn options_into(&self, cost: &Cost, out: &mut Vec<PaymentPlan>) {
        let required: ResourceCounts = cost.resources;
        // Cheap reject (most calls end here): what own production cannot
        // cover must be bought within the neighbours' capacity, at no less
        // than the lower of the two prices. Branch-free so it vectorizes.
        let mut over = false;
        let mut own_short = false;
        let mut bought_min_coins = 0u16;
        for r in 0..7 {
            let must_buy = required[r].saturating_sub(self.own_cap[r]);
            over |= must_buy > self.trade_cap[r];
            own_short |= must_buy > 0;
            // At most 7 x 255 x 2, so this cannot overflow.
            bought_min_coins += self.min_prices[r] * u16::from(must_buy);
        }
        if over {
            return;
        }
        // No resources, or own production covers them: the only
        // non-dominated plan is the coin payment. Chaining is handled by the
        // caller via PaymentPlan::free().
        if !own_short && can_produce(&self.own, &required) {
            if cost.coins <= self.available_coins {
                out.push(PaymentPlan::own_only(cost.coins));
            }
            return;
        }
        let min_coins = cost.coins.saturating_add(bought_min_coins);
        let rebate_max = self.left_rebate.max() + self.right_rebate.max();
        if min_coins.saturating_sub(rebate_max) > self.available_coins {
            return;
        }
        self.purchases_into(cost, out);
    }

    /// Every affordable split of `cost` between the neighbours and own
    /// production, appended to `out` in (coins, left, right) order. Kept out
    /// of line: most calls to `options_into` end before it, and its large
    /// stack frame would otherwise cost every one of them.
    #[inline(never)]
    fn purchases_into(&self, cost: &Cost, out: &mut Vec<PaymentPlan>) {
        let required = cost.resources;
        let mut indices = [0usize; 7];
        let mut n = 0;
        for (r, &c) in required.iter().enumerate() {
            if c > 0 {
                indices[n] = r;
                n += 1;
            }
        }
        let start = out.len();
        let partitions = Partitions {
            ctx: self,
            required,
            base_coins: cost.coins,
        };
        partitions.enumerate(&indices[..n], Split::default(), out);
        // Each (left, right) split is visited once, so the key is unique and
        // the order does not depend on how the enumeration visits them.
        let plans = &mut out[start..];
        if plans.len() > 1 {
            plans.sort_unstable_by_key(plan_order);
        }
    }
}

/// [`PaymentContext::options_into`]'s order, (coins, left, right), packed
/// into one integer: one integer compare is much cheaper than comparing
/// three fields, two of them arrays.
fn plan_order(plan: &PaymentPlan) -> u128 {
    let coins = u128::from(plan.coins);
    (coins << 112) | (u128::from(packed(&plan.left)) << 56) | u128::from(packed(&plan.right))
}

/// [`PaymentContext::plans_into`]'s order, (coins, bank, left, right,
/// far_left, far_right), packed like [`plan_order`].
fn plan_order_with_purchases(plan: &PaymentPlan) -> (u128, u128, u64) {
    let coins = (u128::from(plan.coins) << 64) | (u128::from(plan.bank) << 56);
    let near = (u128::from(packed(&plan.right)) << 56) | u128::from(packed(&plan.far_left));
    (
        coins | u128::from(packed(&plan.left)),
        near,
        packed(&plan.far_right),
    )
}

/// Seven counts as a 56-bit integer, the first most significant, so it
/// compares like the array.
fn packed(counts: &ResourceCounts) -> u64 {
    let mut bytes = [0u8; 8];
    bytes[1..].copy_from_slice(counts);
    u64::from_be_bytes(bytes)
}

/// Everything one action pays for, with the powers that change it.
#[derive(Clone, Copy, Debug)]
pub struct Purchase<'c> {
    /// The card or Wonder stage.
    pub item: &'c Cost,
    /// Pay 1 fewer resource of the item (Archimedes, Leonidas, Hammurabi,
    /// Imhotep).
    pub item_fewer: bool,
    /// An Armada naval construction made with it.
    pub naval: Option<&'c Cost>,
    /// Pay 1 fewer resource of the naval construction (Ancient Oasis).
    pub naval_fewer: bool,
    /// Extra coins to the bank (an Edifice participation).
    pub coins: u16,
    /// Buy 1 resource from the bank for 1 coin (Bilkis).
    pub bank: bool,
}

impl<'c> Purchase<'c> {
    /// Just `item`, with no powers.
    pub fn of(item: &'c Cost) -> Purchase<'c> {
        Purchase {
            item,
            item_fewer: false,
            naval: None,
            naval_fewer: false,
            coins: 0,
            bank: false,
        }
    }
}

impl PaymentContext<'_> {
    /// Every distinct plan for `purchase`, appended to `out`. A plain item
    /// is exactly [`PaymentContext::options_into`], so base games pay
    /// nothing extra.
    ///
    /// A free resource is always taken first: it never costs more than the
    /// bank one. Bank and far purchases are offered only when own
    /// production cannot cover the rest, since otherwise they waste coins.
    #[inline]
    pub fn plans_into(&self, purchase: &Purchase, out: &mut Vec<PaymentPlan>) {
        if self.is_plain(purchase) {
            self.options_into(purchase.item, out);
        } else {
            self.plans_with_powers_into(purchase, out);
        }
    }

    /// [`PaymentContext::plans_into`] for a purchase that is more than its
    /// item. Out of line, so the plain path stays small where it is inlined.
    #[inline(never)]
    fn plans_with_powers_into(&self, purchase: &Purchase, out: &mut Vec<PaymentPlan>) {
        let start = out.len();
        let naval = purchase.naval.unwrap_or(&FREE);
        for_each_variant(purchase.item, purchase.item_fewer, |item| {
            for_each_variant(naval, purchase.naval_fewer, |naval| {
                self.base_plans_into(purchase, &combine(item, naval, purchase.coins), out);
            });
        });
        // Different removed resources often give the same plan.
        out[start..].sort_unstable_by_key(plan_order_with_purchases);
        let mut end = start;
        for index in start..out.len() {
            if end == start || out[index] != out[end - 1] {
                out[end] = out[index];
                end += 1;
            }
        }
        out.truncate(end);
    }

    /// [`PaymentContext::plans_into`] for one item and naval variant
    /// `base`: far purchases, and with Bilkis one resource from the bank.
    fn base_plans_into(&self, purchase: &Purchase, base: &Cost, out: &mut Vec<PaymentPlan>) {
        self.far_options_into(base, out);
        if !purchase.bank || can_produce(&self.own, &base.resources) {
            return;
        }
        let bank_start = out.len();
        for mut reduced in cost_minus_one(base) {
            reduced.coins += 1;
            self.far_options_into(&reduced, out);
        }
        for plan in &mut out[bank_start..] {
            plan.bank = 1;
        }
    }

    /// Whether `plan` is one of [`PaymentContext::plans_into`] for
    /// `purchase`. A plain purchase is checked directly; the rest are rare
    /// enough to enumerate.
    pub fn admits(&self, purchase: &Purchase, plan: &PaymentPlan) -> bool {
        if self.is_plain(purchase) {
            return self.admits_plain(purchase.item, plan);
        }
        let mut plans = Vec::new();
        self.plans_into(purchase, &mut plans);
        plans.contains(plan)
    }

    /// Whether `purchase` is just its item, priced by
    /// [`PaymentContext::options_into`] alone.
    fn is_plain(&self, purchase: &Purchase) -> bool {
        let far = self.far_left_max > 0 || self.far_right_max > 0;
        !purchase.item_fewer
            && purchase.naval.is_none()
            && purchase.coins == 0
            && !purchase.bank
            && !far
    }

    /// Whether [`PaymentContext::options_into`] lists `plan` for `cost`:
    /// the one coin payment when own production covers the cost, else any
    /// producible, affordable split priced as the enumeration prices it.
    fn admits_plain(&self, cost: &Cost, plan: &PaymentPlan) -> bool {
        let required = cost.resources;
        let expected = if can_produce(&self.own, &required) {
            PaymentPlan::own_only(cost.coins)
        } else {
            let mut own = [0u8; 7];
            for r in 0..7 {
                let bought = u16::from(plan.left[r]) + u16::from(plan.right[r]);
                if bought > u16::from(required[r]) {
                    return false;
                }
                own[r] = required[r] - plan.left[r] - plan.right[r];
            }
            let producible = can_produce(self.left, &plan.left)
                && can_produce(self.right, &plan.right)
                && can_produce(&self.own, &own);
            if !producible {
                return false;
            }
            let raw = |prices: &[u16; 7], bought: &ResourceCounts| {
                (0..7).fold(0u16, |sum, r| {
                    sum.saturating_add(prices[r] * u16::from(bought[r]))
                })
            };
            let coins_left = self
                .left_rebate
                .net(raw(&self.left_prices, &plan.left), &plan.left);
            let coins_right = self
                .right_rebate
                .net(raw(&self.right_prices, &plan.right), &plan.right);
            PaymentPlan {
                left: plan.left,
                right: plan.right,
                coins: cost
                    .coins
                    .saturating_add(coins_left)
                    .saturating_add(coins_right),
                coins_left,
                coins_right,
                ..PaymentPlan::own_only(0)
            }
        };
        expected.coins <= self.available_coins && *plan == expected
    }

    /// [`PaymentContext::options_into`] for `base`, and for `base` less
    /// every set of resources the seats two away may sell (1 coin each).
    fn far_options_into(&self, base: &Cost, out: &mut Vec<PaymentPlan>) {
        self.options_into(base, out);
        if self.far_left_max == 0 && self.far_right_max == 0 {
            return;
        }
        if can_produce(&self.own, &base.resources) {
            return;
        }
        let (mut rights, mut lefts) = (Vec::new(), Vec::new());
        far_sets(base, self.far_right, self.far_right_max, &mut rights);
        for &far_right in &rights {
            let mut rest = base.clone();
            for r in 0..7 {
                rest.resources[r] -= far_right[r];
            }
            far_sets(&rest, self.far_left, self.far_left_max, &mut lefts);
            for &far_left in &lefts {
                let bought: u8 = far_right.iter().chain(&far_left).sum();
                if bought == 0 {
                    continue;
                }
                let mut reduced = rest.clone();
                for r in 0..7 {
                    reduced.resources[r] -= far_left[r];
                }
                reduced.coins += u16::from(bought);
                let plans_start = out.len();
                self.options_into(&reduced, out);
                for plan in &mut out[plans_start..] {
                    plan.far_left = far_left;
                    plan.far_right = far_right;
                }
            }
        }
    }
}

/// Every resource multiset of at most `max` units that `cost` needs and
/// `seller` can make, the empty one included, written to `sets`.
fn far_sets(cost: &Cost, seller: &Production, max: u8, sets: &mut Vec<ResourceCounts>) {
    sets.clear();
    sets.push([0u8; 7]);
    // Grow the previous level's sets one unit at a time, never adding a
    // resource below the highest one a set holds, so each multiset appears
    // once. `max` is a card count, at most a few.
    let mut level = 0..1;
    for _ in 0..max {
        let level_end = sets.len();
        for index in level {
            let set = sets[index];
            let first = (0..7).rev().find(|&r| set[r] > 0).unwrap_or(0);
            for r in first..7 {
                if set[r] >= cost.resources[r] {
                    continue;
                }
                let mut grown = set;
                grown[r] += 1;
                if can_produce(seller, &grown) {
                    sets.push(grown);
                }
            }
        }
        level = level_end..sets.len();
    }
}

const FREE: Cost = Cost {
    coins: 0,
    resources: [0; 7],
};

/// Call `visit` with `cost`, or when a power lets the player pay 1 fewer
/// resource, with `cost` less each resource it needs in turn.
fn for_each_variant(cost: &Cost, fewer: bool, mut visit: impl FnMut(&Cost)) {
    let reduce = fewer && cost.resources.iter().any(|&n| n > 0);
    if !reduce {
        visit(cost);
        return;
    }
    for reduced in cost_minus_one(cost) {
        visit(&reduced);
    }
}

/// An item and naval variant paid together, plus extra coins.
fn combine(item: &Cost, naval: &Cost, coins: u16) -> Cost {
    Cost {
        coins: item.coins + naval.coins + coins,
        resources: std::array::from_fn(|r| item.resources[r] + naval.resources[r]),
    }
}

/// `cost` with one unit of each required resource removed in turn: one cost
/// per distinct resource. Empty if `cost` needs no resources.
fn cost_minus_one(cost: &Cost) -> impl Iterator<Item = Cost> + '_ {
    (0..7).filter(|&r| cost.resources[r] > 0).map(move |r| {
        let mut reduced = cost.clone();
        reduced.resources[r] -= 1;
        reduced
    })
}

/// The production `p` pays with: their own, plus the once-per-turn slot of a
/// Secret Warehouse (a resource their Brown and Grey cards or starting
/// resource make) or Black Market (one they do not make).
fn own_production(p: &crate::state::PlayerState) -> Cow<'_, Production> {
    if !p.produce_extra_owned && !p.produce_missing {
        return Cow::Borrowed(&p.production);
    }
    let owned = p.trade_production.producible();
    let missing = ResourceSet(ResourceSet::ALL.0 & !owned.0);
    let mut own = p.production.clone();
    if p.produce_extra_owned && !owned.is_empty() {
        own.add_choice(Choice::one(owned));
    }
    if p.produce_missing && !missing.is_empty() {
        own.add_choice(Choice::one(missing));
    }
    Cow::Owned(own)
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
    /// Coins owed to each side before rebates.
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
            let coins_left = ctx.left_rebate.net(split.coins_left, &split.left);
            let coins_right = ctx.right_rebate.net(split.coins_right, &split.right);
            out.push(PaymentPlan {
                left: split.left,
                right: split.right,
                coins: self.coins(coins_left, coins_right),
                coins_left,
                coins_right,
                bank: 0,
                far_left: [0; 7],
                far_right: [0; 7],
                free: FreeReason::Paid,
            });
            return;
        };
        let total = self.required[r];
        // Own production makes at most `own_cap` of `r` and a neighbour at
        // most its cap, so smaller purchases leave own production short.
        // Starting there skips only splits that would fail.
        let own_cap = ctx.own_cap[r];
        let a_min = total.saturating_sub(own_cap.saturating_add(ctx.right_cap[r]));
        let a_max = total.min(ctx.left_cap[r]);
        for a in a_min..=a_max {
            let Some(left_demand) = split.left_demand.with(ctx.left, r, a) else {
                break;
            };
            let coins_left = split
                .coins_left
                .saturating_add(ctx.left_prices[r] * a as u16);
            let mut left = split.left;
            left[r] = a;
            let net_left = ctx.left_rebate.net(coins_left, &left);
            let net_right = ctx.right_rebate.net(split.coins_right, &split.right);
            if self.coins(net_left, net_right) > ctx.available_coins {
                break;
            }
            let b_min = (total - a).saturating_sub(own_cap);
            let b_max = (total - a).min(ctx.right_cap[r]);
            for b in b_min..=b_max {
                let Some(right_demand) = split.right_demand.with(ctx.right, r, b) else {
                    break;
                };
                let coins_right = split
                    .coins_right
                    .saturating_add(ctx.right_prices[r] * b as u16);
                let mut right = split.right;
                right[r] = b;
                let net_right = ctx.right_rebate.net(coins_right, &right);
                if self.coins(net_left, net_right) > ctx.available_coins {
                    break;
                }
                let Some(own_demand) = split.own_demand.with(&ctx.own, r, total - a - b) else {
                    continue;
                };
                let next = Split {
                    left,
                    right,
                    own_demand,
                    left_demand,
                    right_demand,
                    coins_left,
                    coins_right,
                };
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
