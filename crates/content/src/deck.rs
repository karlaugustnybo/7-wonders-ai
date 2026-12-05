//! Builds the base-game card and wonder registries and constructs age decks.
//!
//! Deck construction rule (spec Phase 2): each age deck has exactly `7N` cards
//! for `N` players. Each unique card carries `copies`, a list of minimum
//! player-count markers (one per physical copy); a copy enters the deck when
//! `players >= marker`. The marker multisets are tuned so that, for every
//! `N` in `3..=7`, the per-age deck has exactly `7N` cards (see
//! [`deck_sizes_are_correct`]).

use std::sync::Arc;

use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::{CardDefinition, CardRegistry};
use engine::edifice::EdificeRegistry;
use engine::leaders::LeaderRegistry;
use engine::types::{Age, CardId, WonderId};
use engine::wonders::{WonderDefinition, WonderRegistry, WonderStage};

use crate::armada::{armada_cards, armada_wonders};
use crate::babel::{build_babel_tile_registry, build_great_project_registry};
use crate::base::{base_cards, base_wonders, leaders_wonders};
use crate::cities::{cities_cards, cities_wonders};
use crate::edifice::{build_edifice_registry, edifice_wonders};
use crate::leaders::build_leader_registry;

/// The assembled base-game content: shared immutable registries.
#[derive(Clone, Debug)]
pub struct BaseContent {
    pub cards: Arc<CardRegistry>,
    pub wonders: Arc<WonderRegistry>,
    pub leaders: Arc<LeaderRegistry>,
    pub edifice: Arc<EdificeRegistry>,
    pub babel: Arc<BabelTileRegistry>,
    pub great_projects: Arc<GreatProjectRegistry>,
}

impl BaseContent {
    /// Register all base + expansion cards, wonders, and leaders, assigning stable ids.
    pub fn build() -> BaseContent {
        let mut card_reg = CardRegistry::new();

        // Base + Leaders-expansion cards.
        let raw_cards = base_cards();
        for (idx, raw) in raw_cards.iter().enumerate() {
            let id = CardId(idx as u32);
            let def = CardDefinition {
                id,
                name: raw.name,
                age: raw.age,
                color: raw.color,
                cost: raw.cost.clone(),
                effects: raw.effects.clone(),
                chains_to: raw.chains_to,
                chains_from: raw.chains_from,
                copies: raw.copies,
                expansion: raw.expansion,
            };
            card_reg.register(def);
        }

        // Cities-expansion cards (black + cities guilds).
        let city_cards = cities_cards();
        let base_len = raw_cards.len();
        for (idx, raw) in city_cards.iter().enumerate() {
            let id = CardId((base_len + idx) as u32);
            let def = CardDefinition {
                id,
                name: raw.name,
                age: raw.age,
                color: raw.color,
                cost: raw.cost.clone(),
                effects: raw.effects.clone(),
                chains_to: raw.chains_to,
                chains_from: raw.chains_from,
                copies: raw.copies,
                expansion: raw.expansion,
            };
            card_reg.register(def);
        }

        // Armada-expansion cards.
        let armada_card_defs = armada_cards();
        let city_len = city_cards.len();
        for (idx, raw) in armada_card_defs.iter().enumerate() {
            let id = CardId((base_len + city_len + idx) as u32);
            let def = CardDefinition {
                id,
                name: raw.name,
                age: raw.age,
                color: raw.color,
                cost: raw.cost.clone(),
                effects: raw.effects.clone(),
                chains_to: raw.chains_to,
                chains_from: raw.chains_from,
                copies: raw.copies,
                expansion: raw.expansion,
            };
            card_reg.register(def);
        }

        let mut wonder_reg = WonderRegistry::new();
        let mut raw_wonders = base_wonders();
        raw_wonders.extend(leaders_wonders());
        raw_wonders.extend(cities_wonders());
        raw_wonders.extend(armada_wonders());
        raw_wonders.extend(edifice_wonders());
        for (idx, raw) in raw_wonders.iter().enumerate() {
            let id = WonderId(idx as u8);
            let stages: Vec<WonderStage> = raw
                .stages
                .iter()
                .map(|(cost, effects)| WonderStage {
                    cost: cost.clone(),
                    effects: effects.to_vec(),
                })
                .collect();
            let def = WonderDefinition {
                id,
                name: raw.name,
                side: raw.side,
                expansion: raw.expansion,
                stages,
                chains_to: &[],
                base_resource: raw.base_resource,
            };
            wonder_reg.register(def);
        }

        let leaders = Arc::new(build_leader_registry());

        let edifice = Arc::new(build_edifice_registry());

        let babel = Arc::new(build_babel_tile_registry());

        let great_projects = Arc::new(build_great_project_registry());

        BaseContent {
            cards: Arc::new(card_reg),
            wonders: Arc::new(wonder_reg),
            leaders,
            edifice,
            babel,
            great_projects,
        }
    }

    /// The card pool for `age` at `players` players: one `CardId` per copy
    /// whose marker is `<= players`. Length must be `7 * players`.
    pub fn age_deck(&self, age: Age, players: u8) -> Vec<CardId> {
        let mut deck = Vec::new();
        for def in self.cards.all() {
            if def.age != age || def.name.is_empty() {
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

    pub fn num_wonders(&self) -> usize {
        self.wonders.count()
    }

    pub fn wonder_ids(&self) -> Vec<WonderId> {
        (0..self.wonders.count() as u8).map(WonderId).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::types::{Age, CardColor};

    /// Filter the age deck to only include cards from the given expansion set.
    fn base_deck(content: &BaseContent, age: Age, players: u8) -> Vec<CardId> {
        content
            .age_deck(age, players)
            .into_iter()
            .filter(|&id| {
                let exp = content.cards.get(id).expansion;
                match exp {
                    "" => true,
                    "leaders" => false,
                    "cities" => false,
                    "armada" => false,
                    _ => true,
                }
            })
            .collect()
    }

    #[test]
    fn deck_sizes_are_correct() {
        // Base game: 7N cards per age for N players.
        let content = BaseContent::build();
        for players in 3u8..=7 {
            for age in [Age::I, Age::II] {
                let deck = base_deck(&content, age, players);
                let expected = 7 * players as usize;
                assert_eq!(
                    deck.len(),
                    expected,
                    "age {:?} players {} deck size {} != {}",
                    age,
                    players,
                    deck.len(),
                    expected
                );
            }
            // Age III base: 6N - 2 non-guild cards plus all 10 guilds, from
            // which setup keeps N + 2 so the dealt deck is 7N.
            let deck = base_deck(&content, Age::III, players);
            let guilds = deck
                .iter()
                .filter(|&&id| content.cards.get(id).color == CardColor::Purple)
                .count();
            assert_eq!(guilds, 10, "players {players}");
            assert_eq!(
                deck.len() - guilds,
                6 * players as usize - 2,
                "players {players}"
            );
        }
    }

    #[test]
    fn wonder_boards_have_both_sides() {
        // 7 base boards x Day/Night, plus Leaders 2, Cities 2, Armada 1, Edifice 2.
        let content = BaseContent::build();
        assert_eq!(content.num_wonders(), 21);
    }

    #[test]
    fn marker_multiset_per_age() {
        // Base game only: Age I/II have 21 copies marked 3, 7 each marked 4/5/6/7.
        // Age III non-guild cards have 16 copies marked 3 and 6 each marked
        // 4/5/6/7; guilds are drawn separately.
        let content = BaseContent::build();
        for age in [Age::I, Age::II] {
            let mut counts = [0u32; 8];
            for def in content.cards.all() {
                if def.age != age || def.name.is_empty() || !def.expansion.is_empty() {
                    continue;
                }
                for &m in def.copies {
                    counts[m as usize] += 1;
                }
            }
            assert_eq!(
                counts[3], 21,
                "age {:?}: marker-3 copies = {} (expected 21)",
                age, counts[3]
            );
            for (i, &c) in counts[4..=7].iter().enumerate() {
                let m = 4 + i;
                assert_eq!(
                    c, 7,
                    "age {:?}: marker-{} copies = {} (expected 7)",
                    age, m, c
                );
            }
        }
        // Age III: base only.
        let mut counts = [0u32; 8];
        for def in content.cards.all() {
            if def.age != Age::III
                || def.name.is_empty()
                || !def.expansion.is_empty()
                || def.color == CardColor::Purple
            {
                continue;
            }
            for &m in def.copies {
                counts[m as usize] += 1;
            }
        }
        assert_eq!(counts[3], 16, "age III: marker-3 copies");
        assert_eq!(counts[4], 6, "age III: marker-4 copies");
        assert_eq!(counts[5], 6, "age III: marker-5 copies");
        assert_eq!(counts[6], 6, "age III: marker-6 copies");
        assert_eq!(counts[7], 6, "age III: marker-7 copies");
    }
}
