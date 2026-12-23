// The local engine API (python/py7wonders_ml/tracker_api.py). Every request
// carries the whole game log; the server replays it from scratch.

/** "wonder_second" builds a stage for the second of the two effects it offers
 * (Carthage); a "_join" kind also joins the Age's Edifice. */
export type StageKind = "wonder" | "wonder_second" | "wonder_join" | "wonder_second_join";
export type Kind = "build" | StageKind | "discard";
export type Free = "paid" | "chain" | "wonder";

/** One seat's play on a turn. Others' wonder stages and discards are face down: card null. */
export interface Play {
  seat: number;
  kind: Kind;
  card: number | null;
  left: number;
  right: number;
  olympia: boolean;
}

export type LeaderKind = "recruit" | StageKind | "discard" | "entomb";

/** One seat's leader play. Others' wonder stages and sales are face down: leader null. */
export interface LeaderPlay {
  seat: number;
  kind: LeaderKind;
  leader: number | null;
  left: number;
  right: number;
}

/** What an Edifice makes a seat pick: the Age (1-3) whose Edifice Ur's pawn
 * joins, or what a penalty takes, a card or victory tokens per Age. */
export interface Pick {
  seat: number;
  kind: PickKind;
  picked: number[];
}

export type PickKind = "age" | "card" | "tokens";

/** `drawn` lists the leaders you drew from the box (Roma's wonder stage). */
export type Step =
  | { type: "turn"; hand: number[] | null; plays: Play[]; drawn?: number[] }
  | { type: "discard_build"; seat: number; card: number | null } // null: declined
  | { type: "draft"; hand: number[]; keep: number | null } // null: a followed table's log does not tell
  | { type: "recruit"; hand: number[]; plays: LeaderPlay[]; drawn?: number[] }
  | { type: "leader_power"; plays: LeaderPlay[] }
  | { type: "choose"; picks: Pick[] };

export interface Player {
  name: string;
  wonder: number;
}

/** The log the app keeps. `hand` is the viewer's hand for the turn being entered. */
export interface Game {
  players: Player[];
  viewer: number;
  steps: Step[];
  hand: number[] | null;
  /** Played with the Leaders expansion. */
  leaders?: boolean;
  /** The Expert leaders are in the deck. */
  expertLeaders?: boolean;
  /** At an Edifice table, its three Edifices in Age order. */
  edifices?: number[];
  /** The leaders the viewer picks from on the draft round being entered. */
  leaderHand?: number[] | null;
  /** The BGA table the log follows, when it came from one. */
  bga?: BgaTable;
  /** The whole discard pile while you build from it on BGA, which shows it then. */
  pile?: number[] | null;
  /** BGA's order at an age's end: Babylon's last card before a pick from the pile. */
  lastCardFirst?: boolean;
  /** The table as BGA's page shows it, when its log does not add up: the server reads this in place of the steps. */
  snapshot?: unknown;
}

export interface BgaTable {
  table: string;
  gameserver: string;
}

/** A BGA table as a log, with your hand on the turn in progress (null when none is dealt). */
export interface BgaSync {
  game: Game;
  hand: number[] | null;
  /** The leaders you pick from now, at a Leaders table. */
  leaderHand: number[] | null;
  /** The seats are still picking their boards' sides: each board counts, its side is a placeholder. */
  choosingSide: boolean;
  bga: BgaTable;
}

export interface Points {
  civilian: number;
  military: number;
  treasury: number;
  science: number;
  commercial: number;
  guild: number;
  wonder: number;
  /** From Edifices joined; 0 at other tables. */
  edifice: number;
  total: number;
}

export interface SeatView {
  wonder: number;
  stages_built: number;
  stages_total: number;
  coins: number;
  shields: number;
  military_points: number;
  cards: number[];
  hand_size: number;
  points: Points;
  leaders: number[];
  entombed: number[];
  leader_hand_size: number;
  /** Leaders the next wonder stage draws from the box. */
  next_stage_draws: number;
  /** The leader power this seat uses now, if any. */
  leader_power: "recruit" | "entomb" | null;
}

export interface View {
  next: "turn" | "discard_build" | "draft" | "recruit" | "leader_power" | "choose" | "game_over";
  age: number;
  turn: number;
  acting: number[];
  discarded: number;
  hand: number[];
  /** Your leaders; during the draft, `leader_draft` is the tracker's guess at the hand you pick from. */
  leader_hand: number[];
  leader_draft: number[];
  seats: SeatView[];
}

/** The first log step no game fits; `step` equal to the log's length means the pending hand. */
export interface TrackError {
  step: number | null;
  message: string;
}

export interface PlayOption {
  kind: Kind;
  /** What the stage is built for, where it offers two effects. */
  effect?: string;
  left: number;
  right: number;
  free: Free;
}

export interface LeaderOption {
  kind: LeaderKind;
  effect?: string;
  left: number;
  right: number;
}

/** A move plays a card or, on a leader step, a `leader`, or answers an
 * Edifice's choice with what it `picked`; its card is null in the last two. */
export type Move = CardMove | LeaderMove | PickMove;

export interface CardMove extends MoveBase {
  kind: Kind;
  card: number;
  leader?: undefined;
  picked?: undefined;
  /** The Age (1-3) whose Edifice Ur's pawn should join, on the stage that sends it. */
  pawnAge?: number;
}

export interface LeaderMove extends MoveBase {
  kind: LeaderKind | "keep";
  card: null;
  leader: number;
  picked?: undefined;
}

export interface PickMove extends MoveBase {
  kind: PickKind;
  card: null;
  leader?: undefined;
  picked: number[];
}

interface MoveBase {
  left: number;
  right: number;
  free: Free | "discard";
  stage?: number;
  /** What the stage is built for, where it offers two effects. */
  effect?: string;
  probability: number;
}

export interface Advice {
  /** The value head: the share of the table the network expects to beat. */
  value: number | null;
  actions: Move[];
}

/** One move's running search result; `spread` is the standard error of
 * `rank`, and `z` the paired z-score of its rank score against the network's
 * top move over the shared worlds (0 for the top move itself). */
export interface SearchResult {
  /** A move's win chance, mapped to what wins at real tables
   * (`WIN_CALIBRATION` in tracker_api); a side's raw share of won worlds. */
  win: number;
  points: number;
  rank: number;
  /** What the search compares moves by: the rank score plus a tiny weight per
   * point, so moves that all win every world still differ. */
  score: number;
  /** The score's standard error. */
  spread: number;
  z: number;
}

/** How the network rates one other seat's play on the log's last turn.
 * `rating` is the play's probability over the network's favourite's, so 1
 * is its own pick; `place` counts card-and-kind groups, payments merged. A
 * face-down play (card null) is rated as the best card it could have been. */
export interface PlayRating {
  seat: number;
  kind: Kind;
  card: number | null;
  probability: number;
  rating: number;
  place: number;
  count: number;
  best: { kind: Kind; card: number };
}

/** The ratings of the last logged turn, `step` its log index (null before any turn). */
export interface Review {
  step: number | null;
  seats: PlayRating[];
}

/** What the search stream says: the moves first, then results after each
 * chunk of worlds, null for a move the search skipped. */
/** Win chances over a game: first the log indices of the positions (the
 * start of each drafting turn; the length of the log for the table now),
 * then each position's chance per seat, in order. */
export type OddsEvent =
  | { type: "start"; worlds: number; positions: number[] }
  | { type: "position"; index: number; win: number[] };

/** The viewer's board's two sides compared before the first turn: their
 * wonder ids (Day, Night), then each side's running result. A side's `z` is
 * its paired z-score against Day's. */
export type SidesEvent =
  | { type: "start"; board: string; sides: [number, number]; worlds: number; rollouts: string }
  | { type: "progress"; worlds: number; results: [SearchResult, SearchResult] };

export type SearchEvent =
  | { type: "start"; value: number | null; actions: Move[]; worlds: number; moves: number; rollouts: string }
  | { type: "progress"; worlds: number; results: (SearchResult | null)[] }
  | PaymentEvent;

/** Ends a search whose picked move could pay either neighbour at the same
 * cost: the split that played out better, for the move at index `move`. */
export interface PaymentEvent {
  type: "payment";
  move: number;
  left: number;
  right: number;
}

/** The app's one choice. The server picks the network and how the search
 * runs, per player count (`SEARCH_SETTINGS` in `tracker_api.py`). */
export interface Settings {
  /** Play the advice for the viewer without asking, once it is final. */
  play: boolean;
}

/** One printed effect: an amount and the names it refers to, such as
 * `{kind: "produce", n: 1, names: ["wood"]}` or
 * `{kind: "points_per", n: 2, names: ["neighbours", "grey"]}`. */
export interface CardEffect {
  kind: "coins" | "points" | "produce" | "choice" | "shields" | "science" | "science_any" | "discount" | "points_per" | "coins_per" | "points_if_wonder" | "other";
  n: number;
  names: string[];
}

export interface CatalogCard {
  id: number;
  name: string;
  age: number;
  colour: string;
  effects: CardEffect[];
}

export interface CatalogWonder {
  id: number;
  name: string;
  side: "day" | "night";
}

export interface CatalogLeader {
  id: number;
  name: string;
  /** Coins to recruit, or null for leaders priced by the age. */
  cost: number | null;
  /** From the Expert leaders, which not every deck holds. */
  expert: boolean;
  effects: CardEffect[];
}

export interface CatalogEdifice {
  id: number;
  name: string;
  age: number;
}

export interface Catalog {
  cards: CatalogCard[];
  wonders: CatalogWonder[];
  leaders: CatalogLeader[];
  /** Boards only the Leaders expansion brings. */
  leaderWonders: CatalogWonder[];
  edifices: CatalogEdifice[];
  /** Boards only the Edifice expansion brings. */
  edificeWonders: CatalogWonder[];
}

/** One saved game, replayed by the server. `next` is null and `error` set
 * when its file does not read or its log does not replay. */
export interface SavedGame {
  id: string;
  /** The day the game was first saved, as YYYY-MM-DD. */
  date: string;
  players: string[];
  wonders: number[];
  viewer: number;
  next: View["next"] | null;
  age: number;
  turn: number;
  /** Every seat's final points, once the game is over. */
  totals: number[] | null;
  error: string | null;
}

/** The saved games, newest first; `current` is the id of the game asked about. */
export interface SavedGames {
  games: SavedGame[];
  current: string | null;
  /** More games are saved than the server lists. */
  more: boolean;
}

/** A request the server refused, with the step it points at when it has one. */
export class ApiError extends Error {
  readonly step: number | null;
  constructor(error: TrackError) {
    super(error.message);
    this.step = error.step;
  }
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError({ step: null, message: "the engine API is not running (uv run python -m py7wonders_ml.tracker_api)" });
  }
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new ApiError({ step: null, message: `the engine API answered ${response.status} without JSON` });
  }
  if (!response.ok) {
    throw new ApiError(errorOf(payload) ?? { step: null, message: `the engine API answered ${response.status}` });
  }
  return payload as T;
}

function errorOf(payload: unknown): TrackError | null {
  if (typeof payload !== "object" || payload === null || !("error" in payload)) return null;
  const error = (payload as { error: unknown }).error;
  if (typeof error !== "object" || error === null) return null;
  const { step, message } = error as { step?: unknown; message?: unknown };
  return { step: typeof step === "number" ? step : null, message: String(message) };
}

export const api = {
  catalog: () => request<Catalog>("/api/catalog"),
  /** The table after the log, or the first failing step and the table just before it. */
  state: (game: Game) => request<{ view?: View; error?: TrackError }>("/api/state", { game }),
  options: (game: Game, seat: number, card: number | null) =>
    request<{ options: PlayOption[] }>("/api/options", { game, seat, card }).then((reply) => reply.options),
  leaderOptions: (game: Game, seat: number, leader: number | null) =>
    request<{ options: LeaderOption[] }>("/api/leader_options", { game, seat, leader }).then((reply) => reply.options),
  advice: (game: Game) => request<Advice>("/api/advice", { game }),
  review: (game: Game) => request<Review>("/api/review", { game }),
  search,
  sides,
  odds,
  games: (game: Game | null) => request<SavedGames>("/api/games", { game }),
  /** A saved game's log, unchecked: the caller validates it. */
  openGame: (id: string) => request<{ game: unknown }>("/api/games/open", { id }).then((reply) => reply.game),
  deleteGame: (id: string) => request<{ deleted: string }>("/api/games/delete", { id }),
  /** Read a BGA table you play at, from its link or from where it was found before. */
  bga: (from: { link: string } | BgaTable) => request<BgaSync>("/api/bga", from),
};

/** Stream a search, calling `onEvent` per line until it ends or `signal` aborts it. */
function search(game: Game, signal: AbortSignal, onEvent: (event: SearchEvent) => void): Promise<void> {
  return stream("/api/search", { game }, signal, onEvent);
}

/** Stream the comparison of the viewer's board's Day and Night sides. */
function sides(game: Game, signal: AbortSignal, onEvent: (event: SidesEvent) => void): Promise<void> {
  return stream("/api/sides", { game }, signal, onEvent);
}

/** Stream every seat's win chances over the log, a position at a time. */
function odds(game: Game, signal: AbortSignal, onEvent: (event: OddsEvent) => void): Promise<void> {
  return stream("/api/odds", { game }, signal, onEvent);
}

/** POST `body` and call `onEvent` per JSON line of the reply until it ends
 * or `signal` aborts it; an abort ends quietly. */
async function stream<E>(path: string, body: unknown, signal: AbortSignal, onEvent: (event: E) => void): Promise<void> {
  let response: Response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (signal.aborted) return;
    throw new ApiError({ step: null, message: `the engine API is not running (${String(error)})` });
  }
  if (!response.ok || response.body === null) {
    const payload: unknown = await response.json().catch(() => null);
    throw new ApiError(errorOf(payload) ?? { step: null, message: `the engine API answered ${response.status}` });
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) if (line !== "") onEvent(JSON.parse(line) as E);
    }
  } catch (error) {
    if (signal.aborted) return;
    throw error;
  }
}
