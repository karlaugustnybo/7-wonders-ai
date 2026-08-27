//! Differential testing: validate Rust engine data vs C++ reference.
//!
//! Run: cargo run -p simulator --bin diff_test

use std::collections::HashMap;

fn main() {
    println!("=== Differential Test: Rust vs C++ Reference ===\n");
    test_cards();
    test_wonders();
}

fn parse_csv_line(line: &str) -> Vec<String> {
    // Simple CSV parser that handles quoted fields
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                fields.push(current.trim().to_string());
                current = String::new();
            }
            _ => current.push(ch),
        }
    }
    fields.push(current.trim().to_string());
    fields
}

fn test_cards() {
    let csv = std::fs::read_to_string("references/7wonders-cpp/references/cards.csv")
        .expect("cards.csv not found");

    let content = content::BaseContent::build();
    let rust_cards: HashMap<&str, &engine::cards::CardDefinition> = content
        .cards
        .all()
        .iter()
        .filter(|c| !c.name.is_empty())
        .map(|c| (c.name, c))
        .collect();

    let mut matches = 0;
    let mut mismatches = 0;
    let mut missing = 0;

    for (i, line) in csv.lines().enumerate() {
        if i == 0 {
            continue; // skip header
        }
        if line.trim().is_empty() {
            continue;
        }

        let fields = parse_csv_line(line);
        if fields.len() < 9 {
            continue;
        }

        let name = &fields[1];
        let _type = &fields[2];
        let _cost_str = &fields[3];
        let age_str = &fields[7];

        match rust_cards.get(name.as_str()) {
            Some(rust_card) => {
                // Check age
                let cpp_age: u8 = age_str.parse().unwrap_or(0);
                let rust_age = rust_card.age.index() as u8 + 1;
                if cpp_age != rust_age {
                    println!("  MISMATCH {}: age Rust={} C++={}", name, rust_age, cpp_age);
                    mismatches += 1;
                } else {
                    matches += 1;
                }
            }
            None => {
                // Some C++ card names differ (e.g. "Spy Guild" vs "Spies Guild")
                if !name.is_empty() {
                    println!("  MISSING in Rust: {}", name);
                    missing += 1;
                }
            }
        }
    }

    println!("Cards checked: {} (from CSV)", csv.lines().count() - 1);
    println!("  Matches: {}", matches);
    println!("  Mismatches: {}", mismatches);
    println!("  Missing in Rust: {}", missing);
    println!("  Rust total cards: {}\n", rust_cards.len());
}

fn test_wonders() {
    let csv = std::fs::read_to_string("references/7wonders-cpp/references/wonders.csv")
        .expect("wonders.csv not found");

    let content = content::BaseContent::build();
    let rust_wonders: HashMap<&str, &engine::wonders::WonderDefinition> = content
        .wonders
        .all()
        .iter()
        .filter(|w| !w.name.is_empty())
        .map(|w| (w.name, w))
        .collect();

    let mut matches = 0;
    let mut mismatches = 0;

    for (i, line) in csv.lines().enumerate() {
        if i == 0 {
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }

        let fields = parse_csv_line(line);
        if fields.len() < 5 {
            continue;
        }

        // CSV: id,full name,name,side,...
        let name = &fields[2];
        let side = &fields[3];

        // Only check side A (our base implementation)
        if side != "A" {
            continue;
        }

        match rust_wonders.get(name.as_str()) {
            Some(rust_wonder) => {
                let rust_stages = rust_wonder.num_stages();
                // CSV doesn't have a simple stage count field, but we can check the name matches
                println!("  Wonder {}: {} stages", name, rust_stages);
                matches += 1;
            }
            None => {
                println!("  MISSING wonder: {} (side A)", name);
                mismatches += 1;
            }
        }
    }

    println!("Wonders checked (side A):");
    println!("  Matches: {}", matches);
    println!("  Mismatches: {}", mismatches);
    println!("  Rust total wonders: {}\n", rust_wonders.len());
}
