//! 7 Wonders engine benchmark (spec sections 56, 79).
//!
//! Usage:
//!     benchmark --games 100000 --players 7
//!     benchmark --games 1000 --players 7 --leaders --cities
//!     benchmark --games 1000 --players 7 --tournament-games 200
//!
//! Reports games/sec, decisions/sec, and (optionally) plays a small
//! tournament of heuristic vs greedy vs random to sanity-check relative
//! strength.

use std::sync::Arc;

use clap::Parser;
use content::BaseContent;
use engine::cards::CardRegistry;
use engine::state::GameConfig;
use engine::types::ExpansionSet;
use engine::wonders::WonderRegistry;
use simulator::{benchmark_random_with_config, run_tournament_with_leaders};

#[derive(Parser, Debug)]
#[command(name = "benchmark", about = "7 Wonders engine benchmark")]
struct Args {
    /// Number of random games to simulate.
    #[arg(long, default_value_t = 100_000)]
    games: u64,

    /// Number of players per game.
    #[arg(long, default_value_t = 7)]
    players: u8,

    /// Base RNG seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Tournament size (games); 0 disables the tournament.
    #[arg(long, default_value_t = 200)]
    tournament_games: u64,

    /// Enable the Leaders expansion.
    #[arg(long, default_value_t = false)]
    leaders: bool,

    /// Enable the Cities expansion.
    #[arg(long, default_value_t = false)]
    cities: bool,

    /// Enable the Armada expansion.
    #[arg(long, default_value_t = false)]
    armada: bool,

    /// Enable the Edifice expansion.
    #[arg(long, default_value_t = false)]
    edifice: bool,

    /// Enable the Babel expansion.
    #[arg(long, default_value_t = false)]
    babel: bool,
}

fn main() {
    let args = Args::parse();
    let content = BaseContent::build();
    let cards: Arc<CardRegistry> = content.cards.clone();
    let wonders: Arc<WonderRegistry> = content.wonders.clone();
    let leaders = content.leaders.clone();
    let edifice = content.edifice.clone();
    let babel = content.babel.clone();
    let great_projects = content.great_projects.clone();

    let expansions = ExpansionSet {
        leaders: args.leaders,
        cities: args.cities,
        armada: args.armada,
        edifice: args.edifice,
        babel: args.babel,
        ..ExpansionSet::BASE
    };

    let mut config = GameConfig::standard(args.players);
    config.expansions = expansions;
    if expansions.leaders {
        config.starting_coins = 6;
    }

    let expansion_label = if expansions.is_base_only() {
        "base".to_string()
    } else {
        let mut parts = Vec::new();
        if expansions.leaders {
            parts.push("leaders");
        }
        if expansions.cities {
            parts.push("cities");
        }
        if expansions.armada {
            parts.push("armada");
        }
        if expansions.edifice {
            parts.push("edifice");
        }
        if expansions.babel {
            parts.push("babel");
        }
        parts.join("+")
    };

    println!(
        "7 Wonders engine benchmark — {} games, {} players, seed {}, [{}]",
        args.games, args.players, args.seed, expansion_label
    );
    println!("------------------------------------------------------------");

    let stats = benchmark_random_with_config(
        config,
        cards.clone(),
        wonders.clone(),
        leaders.clone(),
        edifice.clone(),
        babel.clone(),
        great_projects.clone(),
        args.games,
        args.seed,
    );
    println!("games           : {}", stats.games);
    println!("decisions       : {}", stats.decisions);
    println!("elapsed         : {:.3} s", stats.elapsed_secs);
    println!("games / sec     : {:.1}", stats.games_per_sec());
    println!("decisions / sec : {:.0}", stats.decisions_per_sec());

    if args.tournament_games > 0 {
        println!();
        println!(
            "Quick tournament (heuristic vs greedy vs random), {} games:",
            args.tournament_games
        );
        let stats = run_tournament_with_leaders(
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            &["heuristic", "greedy", "random"],
            args.tournament_games,
            3,
            args.seed,
        );
        println!(
            "{:<10} {:>8} {:>10} {:>10} {:>10}",
            "agent", "games", "win_rate", "avg_rank", "avg_score"
        );
        for s in stats {
            println!(
                "{:<10} {:>8} {:>10.3} {:>10.3} {:>10.2}",
                s.name,
                s.games,
                s.win_rate(),
                s.avg_rank(),
                s.avg_score()
            );
        }
    }
}
