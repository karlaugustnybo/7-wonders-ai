import type { Catalog, CatalogCard, CatalogLeader, CatalogWonder, Game, LeaderPlay, Pick as EdificePick, Play, PlayOption, StageKind, Step } from "./api";

export const TURNS_PER_AGE = 6;
const STORAGE_KEY = "seven-wonders-tracker:v1";

/** The saved game, or null when there is none or it is unreadable. */
export function loadGame(): Game | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === null) return null;
    return parseGame(JSON.parse(raw));
  } catch {
    return null;
  }
}

/** `value` as a game with no pending hand, or null when it is not one. */
export function parseGame(value: unknown): Game | null {
  return isGame(value) ? { ...value, hand: null } : null;
}

export function saveGame(game: Game | null): void {
  try {
    if (game === null) localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...game, hand: null }));
  } catch {
    // Private windows and full storage: the game lives on in memory.
  }
}

function isGame(value: unknown): value is Game {
  if (typeof value !== "object" || value === null) return false;
  const game = value as Partial<Game>;
  return (
    Array.isArray(game.players) &&
    game.players.every((p) => typeof p?.name === "string" && typeof p?.wonder === "number") &&
    typeof game.viewer === "number" &&
    Array.isArray(game.steps)
  );
}

/** Age and turn of every step. A turn with fewer plays than players right
 * after turn 6 is Babylon's extra turn 7; discard builds, leader powers and
 * Edifice choices keep the turn they follow. The draft and each recruitment come before
 * their age's turn 1, as turn 0. */
export function stepLabels(steps: Step[], players: number): { age: number; turn: number }[] {
  let age = 1;
  let turn = 0;
  return steps.map((step) => {
    if (step.type === "recruit" && turn > 0) {
      age += 1;
      turn = 0;
    } else if (step.type === "turn") {
      if (turn === TURNS_PER_AGE && step.plays.length < players) {
        turn = TURNS_PER_AGE + 1;
      } else if (turn >= TURNS_PER_AGE) {
        age += 1;
        turn = 1;
      } else {
        turn += 1;
      }
    }
    return { age, turn };
  });
}

/** Seats from `viewer` going left around the table: the order turns are entered in. */
export function seatsFrom(viewer: number, players: number): number[] {
  return Array.from({ length: players }, (_, offset) => (viewer + offset) % players);
}

export const leftOf = (seat: number, players: number) => (seat + 1) % players;
export const rightOf = (seat: number, players: number) => (seat + players - 1) % players;
export const passing = (age: number) => (age === 2 ? "right" : "left");
export const roman = (age: number) => ["", "I", "II", "III"][age] ?? String(age);

export function cardById(catalog: Catalog, id: number): CatalogCard {
  // Base card ids run 0..79 in catalog order; search only if that ever changes.
  const card = catalog.cards[id]?.id === id ? catalog.cards[id] : catalog.cards.find((c) => c.id === id);
  if (card === undefined) throw new Error(`card ${id} is not in the catalog`);
  return card;
}

/** Every board, the expansions' own ones last. */
export function allWonders(catalog: Catalog): CatalogWonder[] {
  return [...catalog.wonders, ...catalog.leaderWonders, ...catalog.edificeWonders];
}

export function wonderLabel(catalog: Catalog, id: number): string {
  const wonder = allWonders(catalog).find((w) => w.id === id);
  return wonder === undefined ? `board ${id}` : `${wonder.name} · ${wonder.side}`;
}

/** How a play was paid, in words: "2 to Clara", "free by chain", "no trade". */
export function paymentText(option: Pick<PlayOption, "kind" | "left" | "right" | "free">, seat: number, names: string[]): string {
  if (option.kind === "discard") return "discard for 3 coins";
  if (option.free === "chain") return "free by chain";
  if (option.free === "wonder") return "free with Olympia";
  const players = names.length;
  const parts: string[] = [];
  if (option.left > 0) parts.push(`${option.left} to ${names[leftOf(seat, players)]}`);
  if (option.right > 0) parts.push(`${option.right} to ${names[rightOf(seat, players)]}`);
  return parts.length === 0 ? "no trade" : parts.join(" · ");
}

/** Whether a play of this kind builds a wonder stage. */
export function buildsStage(kind: string): kind is StageKind {
  return kind === "wonder" || kind === "wonder_second" || joinsEdifice(kind);
}

/** Whether a stage play also joins the Age's Edifice. */
export function joinsEdifice(kind: string): boolean {
  return kind === "wonder_join" || kind === "wonder_second_join";
}

/** "wonder stage", with what it is built for where it offers two effects,
 * and whether it joins the Edifice. */
export function stageText(option: { kind: string; effect?: string }): string {
  const stage = option.effect === undefined ? "wonder stage" : `wonder stage for ${option.effect}`;
  return joinsEdifice(option.kind) ? `${stage}, joining the Edifice` : stage;
}

/** What a seat picked at an Edifice's choice: "pawn joins the Age II
 * Edifice, Factory", "loses Altar", "loses 1 token of Age I". */
export function pickText(catalog: Catalog, game: Game, pick: Pick<EdificePick, "kind" | "picked">): string {
  const [first] = pick.picked;
  if (first === undefined) throw new Error("an Edifice's choice picked nothing");
  if (pick.kind === "age") {
    const edifice = catalog.edifices.find((e) => e.id === game.edifices?.[first - 1]);
    return `pawn joins the Age ${roman(first)} Edifice${edifice === undefined ? "" : `, ${edifice.name}`}`;
  }
  if (pick.kind === "card") return `loses ${cardById(catalog, first).name}`;
  const tokens = pick.picked.flatMap((count, i) => (count === 0 ? [] : [`${count} token${count === 1 ? "" : "s"} of Age ${roman(i + 1)}`]));
  return `loses ${tokens.join(" and ")}`;
}

export function playOption(play: Play): PlayOption {
  return { kind: play.kind, left: play.left, right: play.right, free: play.olympia ? "wonder" : "paid" };
}

/** A short line for a logged play: "Scriptorium · 1 to Bo", "wonder stage", "discard". */
export function playText(catalog: Catalog, play: Play, names: string[]): string {
  const card = play.card === null ? null : cardById(catalog, play.card).name;
  if (play.kind === "build") {
    const paid = paymentText(playOption(play), play.seat, names);
    return paid === "no trade" ? `${card}` : `${card} · ${paid}`;
  }
  const what = buildsStage(play.kind) ? stageText({ kind: play.kind }) : "discard";
  const trade = buildsStage(play.kind) ? paymentText(playOption(play), play.seat, names) : "no trade";
  const tail = trade === "no trade" || play.kind === "discard" ? "" : ` · ${trade}`;
  return card === null ? `${what}${tail}` : `${what} with ${card}${tail}`;
}

export function leaderById(catalog: Catalog, id: number): CatalogLeader {
  const leader = catalog.leaders.find((l) => l.id === id);
  if (leader === undefined) throw new Error(`leader ${id} is not in the catalog`);
  return leader;
}

/** A leader drawn like a card, so its effects show as symbols on hover. */
export function leaderCard(leader: CatalogLeader): CatalogCard {
  return { id: leader.id, name: leader.name, age: 0, colour: "leader", effects: leader.effects };
}

export function leaderCostText(leader: CatalogLeader): string {
  return leader.cost === null ? "costs the age" : `${leader.cost} coin${leader.cost === 1 ? "" : "s"}`;
}

/** A short line for a logged leader play: "recruits Caesar", "wonder stage · 1 to Bo", "entombs Nero". */
export function leaderPlayText(catalog: Catalog, play: LeaderPlay, names: string[]): string {
  const leader = play.leader === null ? null : leaderById(catalog, play.leader).name;
  if (play.kind === "recruit") return `recruits ${leader}`;
  if (play.kind === "entomb") return `entombs ${leader}`;
  if (play.kind === "discard") return leader === null ? "sells a leader" : `sells ${leader}`;
  const trade = paymentText({ kind: "wonder", left: play.left, right: play.right, free: "paid" }, play.seat, names);
  const tail = trade === "no trade" ? "" : ` · ${trade}`;
  return leader === null ? `wonder stage${tail}` : `wonder stage with ${leader}${tail}`;
}

/** What a step is, for the history list and the status line. */
export function stepName(step: Step, turn: number): string {
  switch (step.type) {
    case "turn":
      return `turn ${turn}`;
    case "discard_build":
      return "discard build";
    case "draft":
      return "leader draft";
    case "recruit":
      return "recruit";
    case "leader_power":
      return "leader power";
    case "choose":
      return "Edifice choice";
  }
}

/** The catalog as `game`'s table uses it: BGA's names at a followed one,
 * and the Expert leaders only when they are in the deck. */
export function tableCatalog(catalog: Catalog, game: Game): Catalog {
  const named = game.bga !== undefined ? bgaCatalog(catalog) : catalog;
  return game.expertLeaders === true ? named : { ...named, leaders: named.leaders.filter((leader) => !leader.expert) };
}

const bgaCatalogs = new WeakMap<Catalog, Catalog>();

/** The catalog with the trading posts named as BGA names them. BGA's West
 * Trading Post does what the engine's East one does (and the other way round;
 * see `bga_games.BGA_CARD_TYPES`), so a followed BGA game keeps the engine's
 * card and shows BGA's name, the one on the player's screen. */
function bgaCatalog(catalog: Catalog): Catalog {
  const cached = bgaCatalogs.get(catalog);
  if (cached !== undefined) return cached;
  const swapped: Record<string, string> = { "East Trading Post": "West Trading Post", "West Trading Post": "East Trading Post" };
  const named = catalog.cards.filter((card) => card.name in swapped);
  if (named.length !== 2) throw new Error("the catalog lacks a trading post");
  const shown = { ...catalog, cards: catalog.cards.map((card) => (card.name in swapped ? { ...card, name: swapped[card.name]! } : card)) };
  bgaCatalogs.set(catalog, shown);
  return shown;
}
