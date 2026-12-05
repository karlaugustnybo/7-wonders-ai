# Rules & Reference Sources

This document catalogs all rules sources used for implementing 7 Wonders and its
expansions. Saved here for future iterations.

> **Canon:** the official Repos Production rulebooks in
> [`docs/rules/official/`](rules/official/README.md) take precedence: Second Edition
> for the base game and Leaders, Cities, Armada and Edifice, and First Edition
> for Babel. The third-party summaries below (`ubg-*`, `fandom-*`, `meoples-*`,
> `vpcincy-*`, `bgg-*`) mostly describe **First Edition**. Use them for
> orientation only, never for card or Wonder data.

---

## Base Game

### C++ Reference Implementation (differential testing oracle)
- **Repo**: https://github.com/dmag-ufsm/7Wonders.git
- **Cloned to**: `references/7wonders-cpp/`
- **Coverage**: Base game only (3-player focused, but supports others)
- **Data files**: `references/7wonders-cpp/references/cards.csv`, `wonders.csv`, `cards_id.json`
- **License**: MIT
- **Use**: Differential testing oracle (spec section 7-8). Run same seed through both engines,
  compare final states. Not a port — independent implementation for comparison.

### Rules Text (base game)
- **File**: `docs/rules/ubg-base-game.md`
- **Source**: https://www.ultraboardgames.com/7wonders/game-rules.php
- **Coverage**: Full base game rules: setup, 3 ages, card types, construction, commerce,
  military conflicts, scoring, 2-player rules.

### Technical Specification
- **File**: `TECHNICAL_SPECIFICATION.md` (repo root)
- **Coverage**: 3500-line spec covering all design decisions, card data reconstruction,
  engine architecture, expansion roadmap.

---

## Expansion Rules

### Leaders (2011)
- **Files**: `docs/rules/ubg-leaders.md`, `docs/rules/fandom-leaders.md`
- **Sources**:
  - https://www.ultraboardgames.com/7wonders/leaders.php
  - https://7-wonders.fandom.com/wiki/Leaders_(expansion)
- **Key mechanics**:
  - 49 Leader cards drafted at start of game (one per Age recruited)
  - Leaders phase before each Age (recruit 1 leader, pay cost)
  - Leader effects: resource production, coin bonuses, free builds, science wildcards,
    military modifiers, discount on specific card types, VP per specific card type
  - 2 new wonders: Rome (leaders cost 1 less), Abu Simbel (bury leaders for VP)
  - Compatible with Cities, Armada, Edifice, Babel

### Cities (2012)
- **File**: `docs/rules/ubg-cities.md`
- **Source**: https://www.ultraboardgames.com/7wonders/cities.php
- **Key mechanics**:
  - Black cards (new category), randomly mixed into age decks (N per age)
  - Debt tokens (-1, -5 VP): monetary loss cards force opponents to pay or take debt
  - Diplomacy tokens: skip military conflict resolution for that age
  - 8 cards per hand (extra turn per age)
  - Mask symbols: copy science symbols from neighbors
  - Mercenaries/Contingent: high-shield military cards
  - Secret Warehouse / Black Market: produce any resource you don't already produce
  - Architect Cabinet: wonder stages become free (resource cost only)
  - 2 new wonders: Petra (coin-based), Byzantium (diplomacy)
  - 3 new guilds: Counterfeiters, Shadows, Mourners
  - 6 bonus leaders (Berenice, Caligula, Diocletian, Darius, Aspasia, Semiramis)
  - Team play variant (4/6/8 players)
  - Up to 8 players

### Armada (2020, second edition)
- **Files**: `docs/rules/ubg-armada.md`, `docs/rules/fandom-armada.md`
- **Sources**:
  - https://www.ultraboardgames.com/7wonders/armada.php
  - https://7-wonders.fandom.com/wiki/Armada_(expansion)
- **Key mechanics**:
  - Shipyard boards (individual player boards with 4 fleet tracks: Red/Yellow/Blue/Green)
  - 24 Armada age cards (8 per age), randomly mixed into age decks
  - 27 Island cards (9 per age, 3 levels) — separate deck, unique backs
  - Naval construction: when building R/Y/B/G card or wonder stage, optionally upgrade fleet
  - Red fleet = naval strength; Yellow = commerce; Blue = VP; Green = island exploration
  - Naval conflicts at end of each age (after military conflicts)
  - Naval Victory tokens (+1/+3/+5/+7) and Naval Defeat tokens (-1/-2/-3)
  - Boarding: triggered by certain red cards, creates extra military conflict
  - Selling: discard for 3 coins OR advance Yellow fleet for free
  - 8 cards per hand (extra turn per age)
  - 1 new wonder: Siracusa
  - Team play variant

### Edifice (2023, second edition)
- **File**: `docs/rules/fandom-edifice.md`
- **Source**: https://7-wonders.fandom.com/wiki/Edifice_(expansion)
- **Key mechanics**:
  - 15 Edifice cards (5 per age) — communal projects
  - 1 random edifice per age placed in center (Project side up)
  - Participation pawns (2-5 per age depending on player count)
  - Once per age, when building a wonder stage, optionally participate in edifice
    (pay wonder stage cost + participation cost, take a pawn)
  - If all pawns taken: edifice constructed, participants gain reward
  - If pawns remain: edifice fails, non-participants suffer penalty
  - If can't pay penalty: take Debt token (-2/-3/-5 VP by age)
  - 2 new wonders: Ur, Carthage (alternative wonder construction)

### Babel (2014, first edition)
- **File**: `docs/rules/ubg-babel.md`
- **Source**: https://www.ultraboardgames.com/7wonders/babel.php
- **Key mechanics**:
  - Two sub-expansions: Tower of Babel + Great Projects (playable separately or together)
  - **Tower of Babel**:
    - 24 Babel tiles, drafted like leaders (3 per player, pass/draft)
    - 4th action: discard card to build a Babel tile on the Tower board
    - Tiles create global rule modifications while active (3-4 visible at once)
    - Effects: taxes, free military, chain sharing, commerce modifiers, resource
      restrictions, VP/coin bonuses, military token modifications
    - End-game scoring: 1 tile = 2 VP, 2 tiles = 5 VP, 3 tiles = 10 VP
  - **Great Projects**:
    - 15 Great Project cards (5 per age), 1 random per age in center
    - Participation tokens (N-1 per age)
    - When building a card matching the project's color, optionally participate
      (pay participation cost, take a token)
    - End of age: if all tokens taken = success (rewards), if tokens remain = failure
      (non-participants suffer penalty)
    - Rewards: coins, shields, military tokens, free build tokens, science VP, guild VP
    - Penalties: discard cards, lose coins, lose military tokens, lose wonder benefit
- Compatible with Leaders and Cities

---

## Cross-Expansion Notes

- Leaders + Cities: compatible, 6 bonus leaders ship with Cities
- Leaders + Babel: Leaders phase before Babel tile draft; can discard leader card to build tile
- Cities + Babel: can discard Cities card to build Babel tile
- Armada + Cities: both add extra turn (8 cards), effects stack (still 8 cards, not 9)
- Armada + Edifice: both can add extra turn, but only one extra (not cumulative in some rulesets)
- Diplomacy tokens (Cities) do not affect Boarding (Armada) — all boardings must be resolved
- Full game order: Leaders draft → Babel tile draft → [each age: Leader recruitment → Great Project setup → deal cards]

## Expansion Implementation Priority (per spec section 82)

1. Base game (DONE — v0.1)
2. Leaders (most common expansion, simple to add)
3. Cities (debt/diplomacy mechanics, team play)
4. Armada (naval board, most complex single expansion)
5. Edifice (communal projects, second edition)
6. Babel (two sub-expansions, global rule modifications)
