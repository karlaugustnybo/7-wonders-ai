//! Leaders expansion card definitions (36 leaders, Second Edition).
//!
//! Reference: `docs/rules/fandom-leaders.md` (Leader Cards page) and
//! `docs/rules/ubg-leaders.md`.  Costs and effects are from the Second Edition.

use engine::leaders::{LeaderDefinition, LeaderEffect, LeaderRegistry};
use engine::types::{CardCategory, LeaderId, ScienceSymbol};

pub fn build_leader_registry() -> LeaderRegistry {
    let mut r = LeaderRegistry::new();

    // ── Military ──────────────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(0),
        name: "Caesar",
        cost: 5,
        effect: LeaderEffect::Standard(vec![engine::effects::Effect::Military(2)]),
    });
    r.register(LeaderDefinition {
        id: LeaderId(1),
        name: "Hannibal",
        cost: 2,
        effect: LeaderEffect::Standard(vec![engine::effects::Effect::Military(1)]),
    });

    // ── Science ───────────────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(2),
        name: "Euclid",
        cost: 5,
        effect: LeaderEffect::Science(ScienceSymbol::Compass),
    });
    r.register(LeaderDefinition {
        id: LeaderId(3),
        name: "Ptolemy",
        cost: 5,
        effect: LeaderEffect::Science(ScienceSymbol::Tablet),
    });
    r.register(LeaderDefinition {
        id: LeaderId(4),
        name: "Pythagoras",
        cost: 5,
        effect: LeaderEffect::Science(ScienceSymbol::Gear),
    });

    // ── Coins / Economy ───────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(5),
        name: "Croesus",
        cost: 1,
        effect: LeaderEffect::Standard(vec![engine::effects::Effect::Coins(6)]),
    });
    r.register(LeaderDefinition {
        id: LeaderId(6),
        name: "Xenophon",
        cost: 2,
        effect: LeaderEffect::CoinsPerYellowBuilt(2),
    });
    r.register(LeaderDefinition {
        id: LeaderId(7),
        name: "Nero",
        cost: 1,
        effect: LeaderEffect::CoinsPerVictoryToken(2),
    });
    r.register(LeaderDefinition {
        id: LeaderId(8),
        name: "Hatshepsut",
        cost: 2,
        effect: LeaderEffect::CoinPerPurchase,
    });

    // ── Discounts / Free builds ───────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(9),
        name: "Bilkis",
        cost: 4,
        effect: LeaderEffect::CheapPurchaseOncePerTurn,
    });
    r.register(LeaderDefinition {
        id: LeaderId(10),
        name: "Archimedes",
        cost: 4,
        effect: LeaderEffect::DiscountResource {
            category: CardCategory::Green,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(11),
        name: "Leonidas",
        cost: 2,
        effect: LeaderEffect::DiscountResource {
            category: CardCategory::Red,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(12),
        name: "Hammurabi",
        cost: 2,
        effect: LeaderEffect::DiscountResource {
            category: CardCategory::Blue,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(13),
        name: "Imhotep",
        cost: 3,
        effect: LeaderEffect::DiscountWonderResource,
    });
    r.register(LeaderDefinition {
        id: LeaderId(14),
        name: "Maecenas",
        cost: 1,
        effect: LeaderEffect::FreeLeaderRecruitment,
    });
    r.register(LeaderDefinition {
        id: LeaderId(15),
        name: "Ramses",
        cost: 5,
        effect: LeaderEffect::FreeGuilds,
    });
    r.register(LeaderDefinition {
        id: LeaderId(16),
        name: "Solomon",
        cost: 3,
        effect: LeaderEffect::FreeBuildFromDiscard,
    });

    // ── End-game VP (flat) ────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(17),
        name: "Sappho",
        cost: 1,
        effect: LeaderEffect::FlatVp(2),
    });
    r.register(LeaderDefinition {
        id: LeaderId(18),
        name: "Zenobia",
        cost: 2,
        effect: LeaderEffect::FlatVp(3),
    });
    r.register(LeaderDefinition {
        id: LeaderId(19),
        name: "Nefertiti",
        cost: 3,
        effect: LeaderEffect::FlatVp(4),
    });
    r.register(LeaderDefinition {
        id: LeaderId(20),
        name: "Cleopatra",
        cost: 4,
        effect: LeaderEffect::FlatVp(5),
    });

    // ── Per-colour / per-card VP ──────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(21),
        name: "Hypatia",
        cost: 4,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Green,
            multiplier: 1,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(22),
        name: "Nebuchadnezzar",
        cost: 4,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Blue,
            multiplier: 1,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(23),
        name: "Phidias",
        cost: 3,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Brown,
            multiplier: 1,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(24),
        name: "Varro",
        cost: 3,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Yellow,
            multiplier: 1,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(25),
        name: "Pericles",
        cost: 6,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Red,
            multiplier: 2,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(26),
        name: "Praxiteles",
        cost: 3,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Grey,
            multiplier: 2,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(27),
        name: "Hiram",
        cost: 3,
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Purple,
            multiplier: 2,
        },
    });

    // ── End-game complex VP ───────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(28),
        name: "Amytis",
        cost: 4,
        effect: LeaderEffect::VpPerWonderStage(2),
    });
    r.register(LeaderDefinition {
        id: LeaderId(29),
        name: "Alexander",
        cost: 3,
        effect: LeaderEffect::VpBonusPerVictoryToken(1),
    });
    r.register(LeaderDefinition {
        id: LeaderId(30),
        name: "Aristotle",
        cost: 3,
        effect: LeaderEffect::VpBonusPerScienceSet(3),
    });
    r.register(LeaderDefinition {
        id: LeaderId(31),
        name: "Justinian",
        cost: 3,
        effect: LeaderEffect::VpPerCardSet {
            categories: vec![CardCategory::Blue, CardCategory::Green, CardCategory::Red],
            multiplier: 3,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(32),
        name: "Plato",
        cost: 3,
        effect: LeaderEffect::VpPerCardSet {
            categories: vec![
                CardCategory::Brown,
                CardCategory::Grey,
                CardCategory::Blue,
                CardCategory::Yellow,
                CardCategory::Red,
                CardCategory::Green,
                CardCategory::Purple,
            ],
            multiplier: 7,
        },
    });
    r.register(LeaderDefinition {
        id: LeaderId(33),
        name: "Midas",
        cost: 3,
        effect: LeaderEffect::VpPerThreeCoins(1),
    });

    // ── Special / chain / defeat tokens ───────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(34),
        name: "Vitruvius",
        cost: 1,
        effect: LeaderEffect::CoinsPerChainBuild(2),
    });
    r.register(LeaderDefinition {
        id: LeaderId(35),
        name: "Tomyris",
        cost: 4,
        effect: LeaderEffect::DefeatTokensToNeighbor,
    });

    r
}
