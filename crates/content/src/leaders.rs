//! Leaders expansion card definitions: the 34 Standard leaders of the
//! Second Edition, then the 6 Cities bonus leaders and the 15 Expert leaders
//! (dealt with `ExpansionSet::expert_leaders`).
//!
//! The official sheet describes the Expert effects by icon; which leader has
//! which, and the costs, are from the play.7wonders-online card database, and
//! the scores BGA gives them at real tables agree
//! (`python/tests/test_bga_leaders.py`).
//!
//! Reference: `docs/rules/fandom-leaders.md` (Leader Cards page) and
//! `docs/rules/ubg-leaders.md`.  Costs and effects are from the Second Edition.

use engine::effects::Effect;
use engine::leaders::{LeaderCost, LeaderDefinition, LeaderEffect, LeaderRegistry};
use engine::types::{CardCategory, LeaderId, ScienceSymbol};

pub fn build_leader_registry() -> LeaderRegistry {
    let mut r = LeaderRegistry::new();

    // ── Military ──────────────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(0),
        name: "Caesar",
        cost: LeaderCost::Coins(5),
        effect: LeaderEffect::Standard(vec![Effect::Military(2)]),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(1),
        name: "Hannibal",
        cost: LeaderCost::Coins(2),
        effect: LeaderEffect::Standard(vec![Effect::Military(1)]),
        expansion: "",
    });

    // ── Science ───────────────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(2),
        name: "Euclid",
        cost: LeaderCost::Coins(5),
        effect: LeaderEffect::Science(ScienceSymbol::Compass),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(3),
        name: "Ptolemy",
        cost: LeaderCost::Coins(5),
        effect: LeaderEffect::Science(ScienceSymbol::Tablet),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(4),
        name: "Pythagoras",
        cost: LeaderCost::Coins(5),
        effect: LeaderEffect::Science(ScienceSymbol::Gear),
        expansion: "",
    });

    // ── Coins / Economy ───────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(5),
        name: "Croesus",
        cost: LeaderCost::Coins(1),
        effect: LeaderEffect::Standard(vec![Effect::Coins(6)]),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(6),
        name: "Xenophon",
        cost: LeaderCost::Coins(2),
        effect: LeaderEffect::CoinsPerYellowBuilt(2),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(7),
        name: "Nero",
        cost: LeaderCost::Coins(1),
        effect: LeaderEffect::CoinsPerVictoryToken(2),
        expansion: "",
    });

    // ── Discounts / Free builds ───────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(8),
        name: "Bilkis",
        cost: LeaderCost::Coins(4),
        effect: LeaderEffect::BankPurchase,
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(9),
        name: "Archimedes",
        cost: LeaderCost::Coins(4),
        effect: LeaderEffect::FewerResources(CardCategory::Green),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(10),
        name: "Leonidas",
        cost: LeaderCost::Coins(2),
        effect: LeaderEffect::FewerResources(CardCategory::Red),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(11),
        name: "Hammurabi",
        cost: LeaderCost::Coins(2),
        effect: LeaderEffect::FewerResources(CardCategory::Blue),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(12),
        name: "Imhotep",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::FewerResources(CardCategory::Wonder),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(13),
        name: "Maecenas",
        cost: LeaderCost::Coins(1),
        effect: LeaderEffect::FreeLeaderRecruitment,
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(14),
        name: "Ramses",
        cost: LeaderCost::Coins(5),
        effect: LeaderEffect::FreePurpleCards,
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(15),
        name: "Solomon",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::FreeBuildFromDiscard,
        expansion: "",
    });

    // ── End-game VP (flat) ────────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(16),
        name: "Sappho",
        cost: LeaderCost::Coins(1),
        effect: LeaderEffect::FlatVp(2),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(17),
        name: "Zenobia",
        cost: LeaderCost::Coins(2),
        effect: LeaderEffect::FlatVp(3),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(18),
        name: "Nefertiti",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::FlatVp(4),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(19),
        name: "Cleopatra",
        cost: LeaderCost::Coins(4),
        effect: LeaderEffect::FlatVp(5),
        expansion: "",
    });

    // ── Per-colour / per-card VP ──────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(20),
        name: "Hypatia",
        cost: LeaderCost::Coins(4),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Green,
            multiplier: 1,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(21),
        name: "Nebuchadnezzar",
        cost: LeaderCost::Coins(4),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Blue,
            multiplier: 1,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(22),
        name: "Phidias",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Brown,
            multiplier: 1,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(23),
        name: "Varro",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Yellow,
            multiplier: 1,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(24),
        name: "Pericles",
        cost: LeaderCost::Coins(6),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Red,
            multiplier: 2,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(25),
        name: "Praxiteles",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Grey,
            multiplier: 2,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(26),
        name: "Hiram",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpPerCard {
            category: CardCategory::Purple,
            multiplier: 2,
        },
        expansion: "",
    });

    // ── End-game complex VP ───────────────────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(27),
        name: "Amytis",
        cost: LeaderCost::Coins(4),
        effect: LeaderEffect::VpPerWonderStage(2),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(28),
        name: "Alexander",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpBonusPerVictoryToken(1),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(29),
        name: "Aristotle",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpBonusPerScienceSet(3),
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(30),
        name: "Justinian",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpPerCardSet {
            categories: vec![CardCategory::Blue, CardCategory::Green, CardCategory::Red],
            multiplier: 3,
        },
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(31),
        name: "Plato",
        cost: LeaderCost::Coins(4),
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
        expansion: "",
    });
    r.register(LeaderDefinition {
        id: LeaderId(32),
        name: "Midas",
        cost: LeaderCost::Coins(3),
        effect: LeaderEffect::VpPerThreeCoins(1),
        expansion: "",
    });

    // ── Special / chain ───────────────────────────────────
    r.register(LeaderDefinition {
        id: LeaderId(33),
        name: "Vitruvius",
        cost: LeaderCost::Coins(1),
        effect: LeaderEffect::CoinsPerChainBuild(2),
        expansion: "",
    });

    // ── Cities bonus leaders (dealt only with Cities) ─────────────────────
    let cities = [
        (
            "Arsinoe",
            LeaderCost::Age,
            LeaderEffect::CoinsAndLossPerAge(4),
        ),
        (
            "Aspasia",
            LeaderCost::Coins(3),
            LeaderEffect::Standard(vec![Effect::Diplomacy, Effect::VictoryPoints(2)]),
        ),
        (
            "Caligula",
            LeaderCost::Coins(3),
            LeaderEffect::FreeBlackCardPerAge,
        ),
        (
            "Darius",
            LeaderCost::Coins(4),
            LeaderEffect::VpPerCard {
                category: CardCategory::Black,
                multiplier: 1,
            },
        ),
        (
            "Diocletian",
            LeaderCost::Coins(2),
            LeaderEffect::CoinsPerBlackBuilt(2),
        ),
        (
            "Octavia",
            LeaderCost::Coins(1),
            LeaderEffect::WonderStageCoins,
        ),
    ];
    let first = r.count() as u32;
    for (i, (name, cost, effect)) in cities.into_iter().enumerate() {
        r.register(LeaderDefinition {
            id: LeaderId(first + i as u32),
            name,
            cost,
            effect,
            expansion: "cities",
        });
    }

    // ── Expert deck ───────────────────────────────────────────────────────
    let most = |category| LeaderEffect::VpIfMostCards {
        category,
        points: 5,
    };
    let expert = [
        ("Aganice", LeaderCost::Age, LeaderEffect::ScienceSwap),
        (
            "Agrippina",
            LeaderCost::Coins(1),
            LeaderEffect::VpIfOnlyLeader(7),
        ),
        ("Berenice", LeaderCost::Coins(2), LeaderEffect::BankBonus(1)),
        ("Cornelia", LeaderCost::Age, most(CardCategory::Yellow)),
        (
            "Cynisca",
            LeaderCost::Age,
            LeaderEffect::VpWithoutDefeats(6),
        ),
        (
            "Enheduanna",
            LeaderCost::Coins(4),
            LeaderEffect::ScienceMostOwned,
        ),
        ("Eurypyle", LeaderCost::Age, most(CardCategory::Red)),
        ("Gorgo", LeaderCost::Coins(5), LeaderEffect::VpPerTokenPair),
        (
            "Hatshepsut",
            LeaderCost::Coins(2),
            LeaderEffect::TradeRefund,
        ),
        ("Makeda", LeaderCost::Age, LeaderEffect::VpIfRichest(5)),
        ("Nitocris", LeaderCost::Age, LeaderEffect::VictoryTokenNow),
        ("Phryne", LeaderCost::Age, most(CardCategory::Blue)),
        (
            "Telesilla",
            LeaderCost::Coins(3),
            LeaderEffect::ClearDefeats,
        ),
        ("Theano", LeaderCost::Age, most(CardCategory::Green)),
        (
            "Tomyris",
            LeaderCost::Coins(4),
            LeaderEffect::DeflectDefeats,
        ),
    ];
    let first = r.count() as u32;
    for (i, (name, cost, effect)) in expert.into_iter().enumerate() {
        r.register(LeaderDefinition {
            id: LeaderId(first + i as u32),
            name,
            cost,
            effect,
            expansion: "leaders-expert",
        });
    }
    r
}
