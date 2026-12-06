//! Tune the heuristic agent's weights, and measure any built-in agent, on
//! training deals.
//!
//! Tuning uses the cross-entropy method: each generation samples candidate
//! weight vectors around a mean, plays every candidate on the same fresh set
//! of training deals (duplicate format, as in the arena: the candidate takes
//! every seat against fixed opponents), and moves the mean to the average of
//! the best few. Fitness is the arena's strength: mean rank score x 100 over
//! 3p and 7p, so 50 is parity with the opponent. The search starts from the
//! opponent's own weights.
//!
//! Deal seeds stay below the arena's 900,000,000 so tuning never sees a
//! benchmark deal. Runs on at most 2 threads (the project budget).
//!
//! Usage:
//!     tune --opponent tuned                         # prints Rust for new weights
//!     tune --generations 40 --population 24 --deals 60
//!     tune --evaluate tuned --opponent heuristic --deals 2000   # held-out check
//!     tune --evaluate rollout --deals 100

use std::sync::Arc;
use std::time::Instant;

use agents::{Agent, HeuristicAgent, HeuristicWeights, make_agent};
use clap::Parser;
use content::BaseContent;
use engine::cards::CardRegistry;
use engine::rng::RngState;
use engine::state::GameConfig;
use engine::types::Seed;
use engine::wonders::WonderRegistry;
use simulator::play_game;

/// First deal seed the arena uses; tuning must stay below it.
const ARENA_DEAL_BASE: u64 = 900_000_000;
/// Training deals start here; generation g uses a disjoint block after it.
const TRAIN_DEAL_BASE: u64 = 100_000_000;
/// Deals per generation block, an upper bound on `--deals`.
const DEALS_PER_BLOCK: u64 = 100_000;
/// `--evaluate` uses the block after the last one tuning can reach.
const HELD_OUT_BLOCK: u64 = 1_000;
const THREADS_MAX: usize = 2;
const PLAYER_COUNTS: [u8; 2] = [3, 7];

#[derive(Parser, Debug)]
#[command(
    name = "tune",
    about = "Tune heuristic weights; measure built-in agents"
)]
struct Args {
    #[arg(long, default_value_t = 40)]
    generations: u64,
    /// Candidates per generation, including the current mean.
    #[arg(long, default_value_t = 24)]
    population: usize,
    /// Candidates averaged into the next mean.
    #[arg(long, default_value_t = 6)]
    elite: usize,
    /// Deals per player count per candidate (each deal is played once per seat).
    #[arg(long, default_value_t = 60)]
    deals: u64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, default_value_t = 2)]
    threads: usize,
    /// Opponent weights: "heuristic" (BASELINE) or "tuned" (TUNED).
    #[arg(long, default_value = "tuned")]
    opponent: String,
    /// Skip tuning; measure this built-in agent on held-out training deals.
    #[arg(long)]
    evaluate: Option<String>,
}

struct Content {
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
}

fn main() {
    let args = Args::parse();
    assert!(
        args.threads >= 1 && args.threads <= THREADS_MAX,
        "--threads must be 1..=2"
    );
    assert!(
        args.deals >= 1 && args.deals <= DEALS_PER_BLOCK,
        "--deals out of range"
    );
    assert!(
        args.elite >= 1 && args.elite < args.population,
        "need 1 <= elite < population"
    );
    let opponent = match args.opponent.as_str() {
        "heuristic" => HeuristicWeights::BASELINE,
        "tuned" => HeuristicWeights::TUNED,
        other => panic!("--opponent must be heuristic or tuned, got {other:?}"),
    };
    let base = BaseContent::build();
    let content = Content {
        cards: base.cards.clone(),
        wonders: base.wonders.clone(),
    };

    if let Some(name) = &args.evaluate {
        let started = Instant::now();
        let deal_first = TRAIN_DEAL_BASE + HELD_OUT_BLOCK * DEALS_PER_BLOCK;
        let per_count = evaluate_agent(
            &content,
            name,
            &opponent,
            deal_first,
            args.deals,
            args.threads,
        );
        let strength = 100.0 * per_count.iter().sum::<f64>() / per_count.len() as f64;
        println!(
            "{name} vs {}: strength {strength:.2} (3p {:.1}, 7p {:.1}) over {} deals per player count ({:.0}s)",
            args.opponent,
            100.0 * per_count[0],
            100.0 * per_count[1],
            args.deals,
            started.elapsed().as_secs_f32(),
        );
        return;
    }
    assert!(
        args.generations < HELD_OUT_BLOCK,
        "generation blocks would reach the held-out block"
    );
    let mean = tune(&content, &args, &opponent);
    print_rust(&mean);
}

/// Runs the cross-entropy search from `opponent`'s weights and returns the
/// final mean.
fn tune(content: &Content, args: &Args, opponent: &HeuristicWeights) -> Vec<f32> {
    let mut rng = RngState::from_seed(args.seed);
    let mut mean = opponent.to_vec();
    // Initial spread scales with each weight so a 0.1 and a 3.0 both move.
    let mut sigma: Vec<f32> = mean.iter().map(|x| 0.3 * x.abs() + 0.2).collect();
    let sigma_min: Vec<f32> = mean.iter().map(|x| 0.02 * x.abs() + 0.02).collect();

    for generation in 0..args.generations {
        let started = Instant::now();
        let mut candidates = vec![mean.clone()];
        while candidates.len() < args.population {
            candidates.push(
                mean.iter()
                    .zip(&sigma)
                    .map(|(m, s)| m + s * gaussian(&mut rng))
                    .collect(),
            );
        }
        let deal_first = TRAIN_DEAL_BASE + generation * DEALS_PER_BLOCK;
        let fitness = evaluate_weights(
            content,
            &candidates,
            opponent,
            deal_first,
            args.deals,
            args.threads,
        );

        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|a, b| fitness[*b].total_cmp(&fitness[*a]));
        let elite = &order[..args.elite];
        for i in 0..mean.len() {
            let values: Vec<f32> = elite.iter().map(|&c| candidates[c][i]).collect();
            let m = values.iter().sum::<f32>() / values.len() as f32;
            let var = values.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / values.len() as f32;
            mean[i] = m;
            // Smooth the spread so one lucky generation can't collapse it.
            sigma[i] = (0.5 * sigma[i] + 0.5 * var.sqrt()).max(sigma_min[i]);
        }
        println!(
            "gen {generation:>3}  mean {:>5.1}  best {:>5.1}  elite avg {:>5.1}  ({:.1}s)",
            fitness[0],
            fitness[order[0]],
            elite.iter().map(|&c| fitness[c]).sum::<f32>() / elite.len() as f32,
            started.elapsed().as_secs_f32(),
        );
    }
    mean
}

/// Strength of each weight vector against `opponent` on the same deals,
/// candidates split across threads.
fn evaluate_weights(
    content: &Content,
    candidates: &[Vec<f32>],
    opponent: &HeuristicWeights,
    deal_first: u64,
    deals: u64,
    threads: usize,
) -> Vec<f32> {
    let mut fitness = vec![0.0f32; candidates.len()];
    let chunk = candidates.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for (weights, out) in candidates.chunks(chunk).zip(fitness.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (w, f) in weights.iter().zip(out.iter_mut()) {
                    let weights = HeuristicWeights::from_slice(w);
                    let make = |_seed: u64| -> Box<dyn Agent> {
                        Box::new(HeuristicAgent {
                            weights: weights.clone(),
                            name: "candidate",
                        })
                    };
                    let sums = rank_score_sums(content, &make, opponent, deal_first, deals);
                    let means = per_count_means(&sums, deals);
                    *f = (100.0 * means.iter().sum::<f64>() / means.len() as f64) as f32;
                }
            });
        }
    });
    fitness
}

/// Mean rank score per player count of built-in agent `name` against
/// `opponent`, deals split across threads.
fn evaluate_agent(
    content: &Content,
    name: &str,
    opponent: &HeuristicWeights,
    deal_first: u64,
    deals: u64,
    threads: usize,
) -> [f64; PLAYER_COUNTS.len()] {
    let make = |seed: u64| make_agent(name, seed);
    let chunk = deals.div_ceil(threads as u64);
    let mut sums = [0.0f64; PLAYER_COUNTS.len()];
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads as u64)
            .map(|t| t * chunk)
            .filter(|&start| start < deals)
            .map(|start| {
                let count = chunk.min(deals - start);
                let make = &make;
                scope.spawn(move || {
                    rank_score_sums(content, make, opponent, deal_first + start, count)
                })
            })
            .collect();
        for worker in workers {
            let part = worker.join().expect("evaluation thread panicked");
            for (sum, p) in sums.iter_mut().zip(part) {
                *sum += p;
            }
        }
    });
    per_count_means(&sums, deals)
}

fn per_count_means(sums: &[f64; PLAYER_COUNTS.len()], deals: u64) -> [f64; PLAYER_COUNTS.len()] {
    let mut means = [0.0f64; PLAYER_COUNTS.len()];
    for (i, players) in PLAYER_COUNTS.iter().enumerate() {
        means[i] = sums[i] / (deals * *players as u64) as f64;
    }
    means
}

/// Sum of the candidate's rank scores per player count: every deal is played
/// once per seat, the candidate (built by `make` from a per-game seed) in
/// that seat and `opponent` weights everywhere else.
fn rank_score_sums(
    content: &Content,
    make: &(dyn Fn(u64) -> Box<dyn Agent> + Sync),
    opponent: &HeuristicWeights,
    deal_first: u64,
    deals: u64,
) -> [f64; PLAYER_COUNTS.len()] {
    assert!(
        deal_first + deals <= ARENA_DEAL_BASE,
        "tuning deals must not reach arena seeds"
    );
    let mut sums = [0.0f64; PLAYER_COUNTS.len()];
    for (i, &players) in PLAYER_COUNTS.iter().enumerate() {
        for deal in deal_first..deal_first + deals {
            for seat in 0..players as usize {
                let mut seats: Vec<Box<dyn Agent>> = (0..players as usize)
                    .map(|s| -> Box<dyn Agent> {
                        if s == seat {
                            make(deal.wrapping_mul(8) + seat as u64)
                        } else {
                            Box::new(HeuristicAgent {
                                weights: opponent.clone(),
                                name: "opponent",
                            })
                        }
                    })
                    .collect();
                let config = GameConfig::standard(players);
                let result = play_game(
                    config,
                    content.cards.clone(),
                    content.wonders.clone(),
                    Seed(deal),
                    &mut seats,
                )
                .expect("tuning game failed");
                sums[i] += rank_score(&result.ranks, seat);
            }
        }
    }
    sums
}

/// Fraction of opponents `seat` beat, ties counting half (the arena's metric).
fn rank_score(ranks: &[u8], seat: usize) -> f64 {
    let me = ranks[seat];
    let beaten: f64 = (0..ranks.len())
        .filter(|&s| s != seat)
        .map(|s| match ranks[s].cmp(&me) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Less => 0.0,
        })
        .sum();
    beaten / (ranks.len() - 1) as f64
}

/// Standard normal sample (Box-Muller).
fn gaussian(rng: &mut RngState) -> f32 {
    let unit = |rng: &mut RngState| ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let (u, v) = (unit(rng), unit(rng));
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
}

fn print_rust(weights: &[f32]) {
    println!("\n// Paste into HeuristicWeights::TUNED:");
    println!("HeuristicWeights {{");
    for (name, value) in HeuristicWeights::NAMES.iter().zip(weights) {
        println!("    {name}: {value:.3},");
    }
    println!("}}");
}
