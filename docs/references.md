# Rules & Reference Sources

This document catalogs all rules sources used for implementing 7 Wonders and its
expansions. Saved here for future iterations.

> **Canon:** the official Repos Production rulebooks in
> [`docs/rules/official/`](rules/official/README.md) take precedence: Second Edition
> for the base game and Leaders, Cities, Armada and Edifice, and First Edition
> for Babel. The third-party summaries below (`ubg-*`, `fandom-*`, `meoples-*`,
> `vpcincy-*`, `bgg-*`) mostly describe **First Edition**. Use them for
> orientation only, never for card or Wonder data.

### Base card data (checked 2026-12-06)

The official card sheet (`base-chains.pdf`) shows every card's effect, player
counts and chains, but not its cost; costs are printed only on the cards. The
data in `crates/content/src/base.rs` matches the sheet exactly. Costs were
compared against two Second Edition datasets:
[theKidOfArcrania/seven_wonders_assets](https://github.com/theKidOfArcrania/seven_wonders_assets)
(`cards.yaml`, read from card photos) and
[Bjonze/seven_wonders](https://github.com/Bjonze/seven_wonders) (from the fandom
wiki). 76 of 80 agree with both. Arena, Circus and Town Hall follow the photo
reading and the First Edition, which the edition change list leaves unchanged.

A third source, the play.7wonders-online card database, agrees with all 80
base costs and with every standard and Cities Leader.

### Cities card data (checked 2026-12-06)

`crates/content/src/cities.rs` holds the 42 Second Edition Black cards, read
from card scans and matching both the play.7wonders-online database and the
fandom wiki; effects follow the official effects sheet. The Petra and
Byzantium boards (both sides) match board scans. The Mourners, Shadow and
Architects Guilds match their official promo sheets. Not modelled: the
Engineers Guild (needs Edifice pawns), the Gamers Guild and the team variant.
The 15 Expert Leaders follow the official effects sheet; it shows icons without
names, so names and costs are the database's (checked 2026-12-22).

Checked against a physical Second Edition copy: the disputed and new Age III
costs (Gardens is 2 Clay + Wood; Arena, Circus, Town Hall, Craftsmens Guild,
Ludus, Castrum, Decorators Guild), the Leaders names and costs that the
unnamed effect sheet left open, and the Roma and Abu Simbel Night sides.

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
  - Secret Warehouse (one more of a resource you make) / Black Market (one you don't)
  - Architect Firm: wonder stages cost no resources (coins still paid)
  - 2 new wonders: Petra (coin-based), Byzantium (diplomacy)
  - 6 bonus leaders (Berenice, Caligula, Diocletian, Darius, Aspasia, Semiramis)
  - Team play variant (4/6 players; not modelled)
- **The ubg summary above is First Edition.** The Second Edition has 42 Black
  cards (14 per Age) and no guilds; the Mourners and Shadow Guilds are
  separate promos (official sheets in `rules/official/`).

### Armada (2020, second edition)
- **Files**: `docs/rules/ubg-armada.md`, `docs/rules/fandom-armada.md` (orientation only)
- **Sources**:
  - https://www.ultraboardgames.com/7wonders/armada.php
  - https://7-wonders.fandom.com/wiki/Armada_(expansion)
- **Key mechanics**:
  - Shipyard boards (individual player boards with 4 fleet tracks: Red/Yellow/Blue/Green)
  - 24 Armada Age cards (2 per colour per Age); each Age deals as many as there
    are players, drawn at random; "4+" cards leave the game at 3 players
  - 27 Island cards (9 per level, 3 levels), a separate deck
  - Naval construction: when building a R/Y/B/G card or a Wonder stage, optionally
    also pay the next shipyard space to advance that fleet
  - Red fleet = naval strength; Yellow = commerce, coins and Taxes; Blue = VP;
    Green = Island exploration
  - Naval Conflicts at the end of each Age (after Military and Boarding conflicts)
  - Boarding: some Red cards add a Military Conflict with a seat two away
  - Selling: discard for 3 coins, or advance the Yellow fleet instead
  - One more card per hand (8; 9 with Cities)
  - 1 new Wonder: Siracusa
  - Team play variant (not modelled)

**Card data (checked 2026-12-06).** `crates/content/src/armada.rs` holds the 24
Age cards, 27 Islands and the shipyard costs, checked against the official
rulebook and the fandom wiki. Interpretations and gaps:

- One shipyard board is used for every seat. The rulebook says "the effects
  of spaces are identical on each Shipyard board. Only the construction costs
  and placement of the Wonder symbol are different" (7 boards). No source
  found prints the other six boards' costs (official rules in both editions,
  wiki, 7wonders-online, GitHub; the wiki's shipyard image has its costs
  blurred out).
- Dry Hold and Construction Zone (Age I Blue) print no cost and are free.
- Pier's Boarding goes two seats to the left: two wiki tables say left, its
  Military page says right, and no card image was found. The First Edition
  rulebook confirms only the Age II card (Quay, now Ballista) goes left.
  Pier is a 4+ card and at 4 players both directions reach the same seat.
- Two seats resolve at most one Military Conflict per Age, so a Boarding
  between seats that Diplomacy already made neighbours adds nothing (First
  Edition Armada FAQ; the Second Edition rulebook is silent).
- Siracusa Day and Night match photos of the printed boards. Its stages can
  be built in any order (official FAQ, rprod.com/en/7-wonders/faq).
- Wonderous Oasis gives 1 coin per fleet step after it is taken.
- Two different level 1 Islands are both printed "Topaz Island" (Blue and Yellow).
- Selling a Leader never advances the Yellow fleet; only Age cards can.
- Forgotten Oasis sits out a Naval Conflict only when its owner would be last,
  re-ranking until nobody else drops out.
- When several Taxes are raised in one turn, only the highest is collected
  (every raiser of that amount is exempt).
- Most-owned science (Emerald Archipelago and three Green cards) copies the
  symbol held most; on a tie it copies whichever tied symbol scores best.
- Production from Islands cannot be bought by neighbours, like Wonder production.

### Edifice (2023, second edition)
- **File**: `docs/rules/fandom-edifice.md` (orientation only)
- **Source**: https://7-wonders.fandom.com/wiki/Edifice_(expansion)
- **Key mechanics**:
  - 15 Edifice cards (5 per Age); one per Age at random, beside the table
  - Participation pawns per Age: 2/3/3/4/5 at 3/4/5/6/7 players
  - Once per Age, when building a Wonder stage, optionally participate
    (pay the stage plus the Edifice's coin cost, take a pawn); players who
    participate in the same turn past the last pawn take theirs from the box
  - All pawns taken: the Edifice is built and every pawn earns its reward
  - Pawns left at the Age end: each player without a pawn suffers the penalty
  - A player who cannot pay a penalty takes a Debt token (-2/-3/-5 VP by Age)
  - 2 new Wonders: Ur (pawns from its stages) and Carthage (choose an effect)

**Card data (checked 2026-12-06).** `crates/content/src/edifice.rs` holds the 15
Edifices (cost, reward, penalty) from the official rulebook, and Ur and Carthage.
Ur (Day) and Carthage (Night) match photos of the printed boards. Edifice
production, like Island production, cannot be bought by neighbours.
Checked again on 2026-12-23 against recorded BGA tables, which corrected two
cards: the Staging Camp costs 3 coins (193 of 193 joins) and an unfinished
Amphitheater takes a grey card (59 of 59). Nero is paid for the victory tokens
an Edifice gives, as on BGA. 97% of the recorded base-game tables with Edifice
replay to BGA's own final scores.
When several discard builds are owed at once they resolve one at a time:
Solomon, Halikarnassos, Carthage, then the Forging Agency (official FAQ).

**ML limitation.** Observation schemas v1–v3 predate Armada and Edifice.
`engine::schema_edifice` appends Edifice's columns to v3 (pawns, joining, and
the picks), and the GPU engine plays it (`gpu_edifice`). Fleets, Islands and
naval options are still not encoded, so Armada needs columns of its own.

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
- Armada + Cities: each adds a card per hand, 9 cards with both (both rulebooks)
- Edifice adds no cards to the hand
- Diplomacy tokens (Cities) do not affect Boarding (Armada) — all boardings must be resolved
- Full game order: Leaders draft → Babel tile draft → [each age: Leader recruitment → Great Project setup → deal cards]

## Expansion Implementation Priority (per spec section 82)

1. Base game (DONE — v0.1)
2. Leaders (most common expansion, simple to add)
3. Cities (debt/diplomacy mechanics, team play)
4. Armada (naval board, most complex single expansion)
5. Edifice (communal projects, second edition)
6. Babel (two sub-expansions, global rule modifications)
