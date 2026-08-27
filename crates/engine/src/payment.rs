//! Payment engine (spec section 18).
//!
//! Resources in 7 Wonders are a *capability*, not a consumable: paying for a
//! card does not deplete a player's production. Only coins are spent (the
//! coin requirement of the cost plus coins paid to the bank for resources
//! bought from neighbours). Neighbours do not receive those coins.
//!
//! A [`PaymentPlan`] captures one strategically distinct way to satisfy a
//! [`Cost`]: how many of each resource are bought from the left neighbour, how
//! many from the right neighbour, and the total coins spent. Own production
//! covers the remainder. Distinct (left, right) distributions are distinct
//! actions, matching the spec's intent that "buy east" and "buy west" be
//! distinguishable.

use crate::resources::{
    Cost, Discount, Production, DISCOUNTED_RESOURCE_PRICE, NEIGHBOR_RESOURCE_PRICE,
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
    /// Free via a wonder-granted free-build credit (Olympia / Halicarnassus).
    Credit,
}

/// One feasible way to pay a [`Cost`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PaymentPlan {
    /// Resources bought from the left neighbour, per resource.
    pub left: ResourceCounts,
    /// Resources bought from the right neighbour, per resource.
    pub right: ResourceCounts,
    /// Total coins spent = `cost.coins` + purchase coins.
    pub coins: u16,
    /// Whether this plan is free via chaining or a wonder credit.
    pub free: FreeReason,
}

impl PaymentPlan {
    /// Free build (chaining) — no coins, no purchases.
    pub fn free() -> PaymentPlan {
        PaymentPlan {
            left: [0; 7],
            right: [0; 7],
            coins: 0,
            free: FreeReason::Chain,
        }
    }

    /// Free build via a wonder credit.
    pub fn credit() -> PaymentPlan {
        PaymentPlan {
            left: [0; 7],
            right: [0; 7],
            coins: 0,
            free: FreeReason::Credit,
        }
    }

    /// Pure own-production / coin payment, no neighbour purchases.
    pub fn own_only(coins: u16) -> PaymentPlan {
        PaymentPlan {
            left: [0; 7],
            right: [0; 7],
            coins,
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

/// Price to buy one unit of `resource` from `direction`, given the player's
/// discounts. Raw and manufactured resources may be discounted independently.
fn unit_price(discounts: &[Discount], direction: Direction, resource: Resource) -> u16 {
    let cat = if resource.is_raw() {
        ResourceCategory::Raw
    } else {
        ResourceCategory::Manufactured
    };
    for d in discounts {
        if d.direction == direction && (d.category == cat || d.category == ResourceCategory::Any) {
            return DISCOUNTED_RESOURCE_PRICE;
        }
    }
    NEIGHBOR_RESOURCE_PRICE
}

fn purchase_coins(counts: &ResourceCounts, discounts: &[Discount], direction: Direction) -> u16 {
    let mut total: u16 = 0;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let r = Resource::from_index(i);
        let price = unit_price(discounts, direction, r);
        total = total.saturating_add(price * c as u16);
    }
    total
}

/// Per-resource maximum production capacity (fixed + all choice slots that
/// could produce `r`), used for cheap partition pruning. This is an
/// *over*-estimate (it ignores slot sharing across resources), so it only
/// prunes obviously-infeasible branches; the exact [`can_produce`] check still
/// runs at partition leaves.
fn resource_capacity(prod: &Production, r: Resource) -> u8 {
    let mut cap = prod.fixed[r.index()];
    for slot in &prod.choices {
        if slot.allowed.contains(r) {
            cap = cap.saturating_add(slot.amount);
        }
    }
    cap
}

/// Can `production` produce the multiset `required`? Uses a tiny max-flow
/// over the choice slots (allocation-free, on the stack) to decide whether the
/// deficit after fixed production is satisfiable. Correct for arbitrary choice
/// structures.
pub fn can_produce(production: &Production, required: &ResourceCounts) -> bool {
    let mut deficit = [0u8; 7];
    let mut total_deficit: u32 = 0;
    for i in 0..7 {
        if required[i] > production.fixed[i] {
            deficit[i] = required[i] - production.fixed[i];
            total_deficit += deficit[i] as u32;
        }
    }
    if total_deficit == 0 {
        return true;
    }
    let slots = &production.choices;
    let total_slot_capacity: u32 = slots.iter().map(|s| s.amount as u32).sum();
    if total_slot_capacity < total_deficit {
        return false;
    }
    // Fast per-resource pruning: each deficit resource must be coverable by
    // slots that allow it.
    let mut per_ok = true;
    for r in 0..7 {
        if deficit[r] > 0 {
            let mut cap = 0u32;
            for slot in slots {
                if slot.allowed.0 & (1 << r) != 0 {
                    cap += slot.amount as u32;
                }
            }
            if cap < deficit[r] as u32 {
                per_ok = false;
                break;
            }
        }
    }
    if !per_ok {
        return false;
    }

    // Stack-allocated flow network: source, slot nodes, resource nodes, sink.
    const MAXN: usize = 24;
    let s = slots.len();
    if 1 + s + 7 + 1 > MAXN {
        return can_produce_fallback(production, required, total_deficit);
    }
    let res_base = 1 + s;
    let sink = res_base + 7;
    let n = sink + 1;
    let mut cap = [[0u32; MAXN]; MAXN];
    for (i, slot) in slots.iter().enumerate() {
        let slot_node = 1 + i;
        cap[0][slot_node] = slot.amount as u32;
        for r in slot.allowed.iter() {
            cap[slot_node][res_base + r.index()] = slot.amount as u32;
        }
    }
    for r in 0..7 {
        if deficit[r] > 0 {
            cap[res_base + r][sink] = deficit[r] as u32;
        }
    }

    let mut flow: u32 = 0;
    let mut visited = [false; MAXN];
    while flow < total_deficit {
        for v in &mut visited[..n] {
            *v = false;
        }
        let pushed = dfs_augment(&mut cap, 0, sink, n, u32::MAX, &mut visited);
        if pushed == 0 {
            break;
        }
        flow += pushed;
    }
    flow >= total_deficit
}

fn dfs_augment(
    cap: &mut [[u32; 24]; 24],
    u: usize,
    sink: usize,
    n: usize,
    flow: u32,
    visited: &mut [bool; 24],
) -> u32 {
    if u == sink {
        return flow;
    }
    visited[u] = true;
    for v in 0..n {
        if !visited[v] && cap[u][v] > 0 {
            let f = if flow < cap[u][v] { flow } else { cap[u][v] };
            let pushed = dfs_augment(cap, v, sink, n, f, visited);
            if pushed > 0 {
                cap[u][v] -= pushed;
                cap[v][u] += pushed;
                return pushed;
            }
        }
    }
    0
}

/// Heap fallback for pathologically large choice sets (not expected in the
/// base game; kept for safety).
fn can_produce_fallback(
    production: &Production,
    required: &ResourceCounts,
    total_deficit: u32,
) -> bool {
    let mut deficit = [0u8; 7];
    for i in 0..7 {
        if required[i] > production.fixed[i] {
            deficit[i] = required[i] - production.fixed[i];
        }
    }
    let slots = &production.choices;
    let s = slots.len();
    let res_base = 1 + s;
    let sink = res_base + 7;
    let n = sink + 1;
    let mut cap = vec![vec![0u32; n]; n];
    for (i, slot) in slots.iter().enumerate() {
        cap[0][1 + i] = slot.amount as u32;
        for r in slot.allowed.iter() {
            cap[1 + i][res_base + r.index()] = slot.amount as u32;
        }
    }
    for r in 0..7 {
        if deficit[r] > 0 {
            cap[res_base + r][sink] = deficit[r] as u32;
        }
    }
    let mut flow: u32 = 0;
    let mut prev = vec![n; n];
    loop {
        prev.fill(n);
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(0usize);
        prev[0] = usize::MAX;
        let mut found = false;
        while let Some(u) = queue.pop_front() {
            if u == sink {
                found = true;
                break;
            }
            for v in 0..n {
                if prev[v] == n && cap[u][v] > 0 {
                    prev[v] = u;
                    queue.push_back(v);
                }
            }
        }
        if !found {
            break;
        }
        let mut bottleneck = u32::MAX;
        let mut v = sink;
        while v != 0 {
            let u = prev[v];
            if u == usize::MAX {
                break;
            }
            if cap[u][v] < bottleneck {
                bottleneck = cap[u][v];
            }
            v = u;
        }
        if bottleneck == u32::MAX || bottleneck == 0 {
            break;
        }
        let mut v = sink;
        while v != 0 {
            let u = prev[v];
            if u == usize::MAX {
                break;
            }
            cap[u][v] -= bottleneck;
            cap[v][u] += bottleneck;
            v = u;
        }
        flow += bottleneck;
        if flow >= total_deficit {
            return true;
        }
    }
    flow >= total_deficit
}

/// Enumerate every strategically distinct [`PaymentPlan`] for `player` to pay
/// `cost`, given the current table state. Returns an empty vector if the cost
/// cannot be paid.
///
/// The enumeration covers all feasible (left, right) purchase distributions.
/// Own production covers the remainder. When own production alone fully covers
/// the resource requirement, only the no-purchase plan is emitted (purchase
/// plans that waste coins are suppressed as dominated).
pub fn payment_options(state: &GameState, player: PlayerId, cost: &Cost) -> Vec<PaymentPlan> {
    let p = state.player(player);
    let required: ResourceCounts = cost.resources;
    let total_required: u32 = required.iter().map(|c| *c as u32).sum();

    // If the cost has no resources, the only plan is the coin payment (or
    // free). Chaining is handled by the caller via PaymentPlan::free().
    if total_required == 0 {
        if cost.coins > p.coins {
            return Vec::new();
        }
        return vec![PaymentPlan::own_only(cost.coins)];
    }

    let own_prod = &p.production;
    let left_id = state.left(player);
    let right_id = state.right(player);
    let left_prod = &state.player(left_id).production;
    let right_prod = &state.player(right_id).production;
    let discounts = &p.discounts;

    // If own production fully covers, the only non-dominated plan is the
    // no-purchase plan. Skip the partition enumeration entirely.
    if can_produce(own_prod, &required) {
        if cost.coins <= p.coins {
            return vec![PaymentPlan::own_only(cost.coins)];
        }
        return Vec::new();
    }

    // Per-resource capacity caps for pruning infeasible partitions cheaply.
    let own_cap = capacity_array(own_prod);
    let left_cap = capacity_array(left_prod);
    let right_cap = capacity_array(right_prod);

    let mut plans: Vec<PaymentPlan> = Vec::new();
    let resource_indices: Vec<usize> = (0..7).filter(|&i| required[i] > 0).collect();

    let mut left_part = [0u8; 7];
    let mut right_part = [0u8; 7];

    enumerate_partitions(
        &resource_indices,
        0,
        &required,
        &mut left_part,
        &mut right_part,
        own_prod,
        left_prod,
        right_prod,
        &own_cap,
        &left_cap,
        &right_cap,
        discounts,
        cost.coins,
        p.coins,
        &mut plans,
    );

    plans.sort_by(|a, b| {
        a.coins
            .cmp(&b.coins)
            .then(a.left.cmp(&b.left))
            .then(a.right.cmp(&b.right))
    });
    plans.dedup_by(|a, b| {
        a.coins == b.coins && a.left == b.left && a.right == b.right && a.free == b.free
    });
    plans
}

fn capacity_array(prod: &Production) -> [u8; 7] {
    let mut caps = [0u8; 7];
    for r in Resource::ALL {
        caps[r.index()] = resource_capacity(prod, r);
    }
    caps
}

#[allow(clippy::too_many_arguments)]
fn enumerate_partitions(
    indices: &[usize],
    depth: usize,
    required: &ResourceCounts,
    left_part: &mut ResourceCounts,
    right_part: &mut ResourceCounts,
    own_prod: &Production,
    left_prod: &Production,
    right_prod: &Production,
    own_cap: &[u8; 7],
    left_cap: &[u8; 7],
    right_cap: &[u8; 7],
    discounts: &[Discount],
    base_coins: u16,
    available_coins: u16,
    out: &mut Vec<PaymentPlan>,
) {
    if depth == indices.len() {
        // Compute own part.
        let mut own_part = [0u8; 7];
        for i in 0..7 {
            own_part[i] = required[i]
                .saturating_sub(left_part[i])
                .saturating_sub(right_part[i]);
        }
        if !can_produce(own_prod, &own_part) {
            return;
        }
        if !can_produce(left_prod, left_part) {
            return;
        }
        if !can_produce(right_prod, right_part) {
            return;
        }
        let left_coins = purchase_coins(left_part, discounts, Direction::Left);
        let right_coins = purchase_coins(right_part, discounts, Direction::Right);
        let coins = base_coins
            .saturating_add(left_coins)
            .saturating_add(right_coins);
        if coins > available_coins {
            return;
        }
        out.push(PaymentPlan {
            left: *left_part,
            right: *right_part,
            coins,
            free: FreeReason::Paid,
        });
        return;
    }
    let r = indices[depth];
    let total = required[r];
    for a in 0..=total {
        if a > left_cap[r] {
            break; // a only grows; no further a can satisfy the cap
        }
        for b in 0..=(total - a) {
            if b > right_cap[r] {
                break;
            }
            let own = total - a - b;
            if own > own_cap[r] {
                continue;
            }
            left_part[r] = a;
            right_part[r] = b;
            enumerate_partitions(
                indices,
                depth + 1,
                required,
                left_part,
                right_part,
                own_prod,
                left_prod,
                right_prod,
                own_cap,
                left_cap,
                right_cap,
                discounts,
                base_coins,
                available_coins,
                out,
            );
        }
    }
    left_part[r] = 0;
    right_part[r] = 0;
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
