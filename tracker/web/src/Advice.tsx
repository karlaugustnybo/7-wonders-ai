import { useEffect, useRef, useState } from "react";
import { api, ApiError, type Advice as AdviceReply, type Catalog, type CardMove, type CatalogCard, type Game, type Move, type PaymentEvent, type Play, type SearchResult } from "./api";
import { cardById, joinsEdifice, leaderById, paymentText, pickText, roman } from "./game";
import { CardSymbols } from "./Symbols";

const ROWS_SHOWN = 6;
/** The search arena's gate: the network's top move stands unless another
 * beats it by this paired z-score (best against a human-like field). */
const SEARCH_Z = 1;
/** A move is out once its interval, the estimate ± this many standard errors, tops out below the leader's. */
const SPREADS = 2;
/** The board's columns: each holds an equal share of the worlds asked for, however many that is. */
const COLUMNS = 24;
/** Rank scores mapped onto square sizes: at or below LOW a speck, at HIGH a full square. */
const RANK_LOW = 0.2;
const RANK_HIGH = 0.8;
/** Confidence squares, and where its words change. */
const CONFIDENCE_SQUARES = 10;
const LEANING = 0.65;
const SURE = 0.85;

interface Props {
  catalog: Catalog;
  /** The log with the viewer's complete hand for this step. */
  game: Game;
  /** The move to suggest: the search's leader once it ran, else the network's.
   * `final` once nothing will change it: the network has answered and the
   * search has run to the end. Null on a leader step or an Edifice's choice: only cards are played for you. */
  onSuggest: (play: Play | null, final: boolean) => void;
}

/** A search's running results, in the order the server listed the moves. */
export interface Searched {
  worlds: number;
  total: number;
  /** Per move; null for a move outside the searched top moves. */
  results: (SearchResult | null)[];
  /** Per move, the worlds count at which it fell out of the race, or null while it is in it. */
  outAt: (number | null)[];
  /** Per move and board column, the summed rank score of the worlds in that column. */
  sums: number[][];
  /** Per board column, how many worlds it holds so far. */
  filled: number[];
  seconds: number;
}

/** The network's choice, then a search that plays each move to the end in
 * shared sampled worlds, drawn as it goes: one row of squares per move, one
 * column per batch of worlds, each square as large as the move did well in
 * that batch. With a confidence meter: how sure the pick is. */
export function Advice({ catalog, game, onSuggest }: Props) {
  const key = JSON.stringify(game);
  const [advice, setAdvice] = useState<{ key: string; reply: AdviceReply } | null>(null);
  const [searched, setSearched] = useState<{ key: string; search: Searched } | null>(null);
  const [payment, setPayment] = useState<{ key: string; event: PaymentEvent } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [searching, setSearching] = useState(false);
  /** The key whose search ran to the end; a stopped or failed one leaves the choice to you. */
  const [finished, setFinished] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    let live = true;
    setError(null);
    api
      .advice(game)
      .then((reply) => live && setAdvice({ key, reply }))
      .catch((e: unknown) => live && setError(e instanceof ApiError ? e.message : String(e)));
    void search();
    return () => {
      live = false;
      abort.current?.abort();
    };
    // `key` stands for `game`: a new object with the same log asks nothing new.
  }, [key]);

  const current = advice?.key === key ? advice : null;
  const search_ = searched?.key === key ? searched.search : null;
  const paid = payment?.key === key ? payment.event : null;
  const moves = (current?.reply.actions ?? []).map((move, i) => (i === paid?.move ? { ...move, left: paid.left, right: paid.right } : move));
  // Rows stay in the network's order while the search runs, so the squares grow and the rows do not move.
  const order = moves.map((_, i) => i).sort((a, b) => moves[b]!.probability - moves[a]!.probability);
  const lead = search_ === null ? (order[0] ?? 0) : gatedLeader(search_.results, order[0] ?? 0);
  const best = moves[lead] ?? null;

  // Keyed by content: a new move object with the same play suggests nothing new.
  const suggestion = best === null || best.card === null ? "" : JSON.stringify(toPlay(best, game.viewer));
  const final = current !== null && finished === key;
  useEffect(() => {
    onSuggest(suggestion === "" ? null : (JSON.parse(suggestion) as Play), final);
  }, [suggestion, final, onSuggest]);

  async function search() {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setPayment(null);
    setSearching(true);
    setError(null);
    const started = performance.now();
    let previous: Searched | null = null;
    let total = 0;
    try {
      await api.search(game, controller.signal, (event) => {
        if (event.type === "start") {
          total = event.worlds;
          return;
        }
        if (event.type === "payment") {
          setPayment({ key, event });
          return;
        }
        const next = nextSearched(previous, event.results, event.worlds, total, (performance.now() - started) / 1000);
        previous = next;
        setSearched({ key, search: next });
      });
      if (!controller.signal.aborted) setFinished(key);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      if (abort.current === controller) {
        abort.current = null;
        setSearching(false);
      }
    }
  }

  function stop() {
    abort.current?.abort();
    abort.current = null;
    setSearching(false);
  }

  const shown = order.filter((i, place) => all || place < ROWS_SHOWN || i === lead);
  const leading = search_?.results[lead];
  const sure = current === null || best === null ? null : confidence(search_, lead, order[0] ?? 0, best.probability);

  return (
    <section className="advice" aria-live="polite">
      {error !== null && <p className="error">{error}</p>}
      {current === null && error === null && <p className="muted">Asking the network…</p>}
      {best !== null && current !== null && (
        <>
          <div className="headline">
            <div className="big">{moveText(catalog, best, game)}</div>
            {best.card !== null && best.free === "discard" && <DiscardLook card={cardById(catalog, best.card)} />}
            <div className="small">
              {leading
                ? `${percent(leading.win)} to win · ${leading.points.toFixed(1)} pts avg · beats ${percent(leading.rank)} of the table`
                : current.reply.value !== null
                  ? `expects to beat ${percent(current.reply.value)} of the table`
                  : "the network's choice"}
            </div>
          </div>
          {sure !== null && <Confidence sure={sure} source={search_ !== null && searchedCount(search_) > 1 ? "search" : "network"} />}
          {search_ !== null && <Board catalog={catalog} game={game} moves={moves} shown={shown} search={search_} lead={lead} />}
          <div className="advice-foot">
            {search_ !== null && moves.length > ROWS_SHOWN && (
              <button type="button" className="link" onClick={() => setAll(!all)}>
                {all ? "fewer moves" : `all ${moves.length} moves`}
              </button>
            )}
            <span className="hint">{footText(search_, moves.length)}</span>
            {searching ? (
              <button type="button" onClick={stop}>
                stop
              </button>
            ) : (
              <button type="button" onClick={() => void search()}>
                {search_ ? "search again" : "search"}
              </button>
            )}
          </div>
        </>
      )}
    </section>
  );
}

/** How sure the pick is, as a row of squares that fill in turn and a word. */
function Confidence({ sure, source }: { sure: number; source: "search" | "network" }) {
  const word = sure < LEANING ? "coin flip" : sure < SURE ? "leaning" : "sure";
  const title =
    source === "search"
      ? "the chance the pick really beats the runner-up, from both moves' results and spreads"
      : "the network's own probability for its pick, before any search";
  return (
    <div className="confidence" title={title}>
      <span className="small">confidence</span>
      <span className="confidence-squares" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(sure * 100)} aria-label="confidence">
        {Array.from({ length: CONFIDENCE_SQUARES }, (_, i) => (
          <i key={i} style={{ "--s": clamp(sure * CONFIDENCE_SQUARES - i, 0, 1) } as React.CSSProperties} />
        ))}
      </span>
      <span className="small n">
        {percent(sure)} {word}
      </span>
    </div>
  );
}

interface BoardProps {
  catalog: Catalog;
  game: Game;
  moves: Move[];
  /** Indexes into `moves`, in the order to show them. */
  shown: number[];
  search: Searched;
  lead: number;
}

/** A Hinton board: a row per move, a column per batch of worlds, each
 * square sized by the move's mean rank score in that batch. The leader's
 * row is ink, the rest grey, and moves out of the race fade. */
function Board({ catalog, game, moves, shown, search, lead }: BoardProps) {
  // When every searched move wins equally often (all 100%, say), points are what tell them apart.
  const wins = new Set(search.results.flatMap((result) => (result === null ? [] : [result.win])));
  const byPoints = wins.size === 1;
  return (
    <div className="board" role="table" aria-label="Each move's result per batch of worlds">
      {shown.map((i) => {
        const move = moves[i]!;
        const result = search.results[i];
        const out = search.outAt[i] ?? null;
        const sums = search.sums[i];
        return (
          <div
            key={`${move.kind}-${move.leader ?? move.card ?? move.picked?.join(",")}-${move.left}-${move.right}-${move.free}`}
            role="row"
            className={`board-row ${i === lead ? "lead" : ""} ${out !== null || result === null ? "out" : ""}`}
            title={result ? `win ${percent(result.win)} · ${result.points.toFixed(1)} pts · beats ${percent(result.rank)} ± ${percent(SPREADS * result.spread)}` : "not searched"}
          >
            <span role="cell" className={`name chip ${chipColour(catalog, move)}`}>
              <span>{moveText(catalog, move, game)}</span>
            </span>
            <span role="cell" className="cells" aria-hidden="true">
              {search.filled.map((worlds, column) => (
                <i key={column} className={worlds > 0 && sums ? "on" : ""} style={worlds > 0 && sums ? ({ "--s": squareSize(sums[column]! / worlds) } as React.CSSProperties) : undefined} />
              ))}
            </span>
            <span role="cell" className="n">
              {!result ? "–" : byPoints ? `${result.points.toFixed(1)} pts` : percent(result.win)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** The search after one more progress event: running results, which moves
 * are out, and the new batch's results added to the board's columns. A
 * batch's mean comes from the running means before and after it. */
function nextSearched(previous: Searched | null, results: (SearchResult | null)[], worlds: number, total: number, seconds: number): Searched {
  const before = previous?.worlds ?? 0;
  const batch = worlds - before;
  if (!(batch > 0)) throw new Error(`the search went from ${before} to ${worlds} worlds`);
  // A batch lands in the column where it starts, so a column never holds more than its share plus one batch.
  const column = Math.min(COLUMNS - 1, Math.floor((before / Math.max(total, 1)) * COLUMNS));
  const filled = previous?.filled.slice() ?? new Array<number>(COLUMNS).fill(0);
  filled[column] = filled[column]! + batch;
  const sums = results.map((result, i) => {
    const row = previous?.sums[i]?.slice() ?? new Array<number>(COLUMNS).fill(0);
    if (result === null) return row;
    const earlier = previous?.results[i];
    const summed = result.rank * worlds - (earlier ? earlier.rank * before : 0);
    row[column] = row[column]! + summed;
    return row;
  });
  return { worlds, total, results, outAt: nextOutAt(results, previous?.outAt ?? [], worlds), sums, filled, seconds };
}

/** The searched move with the best mean score (rank score, points breaking ties); ties go to the network's earlier move. */
function leader(results: (SearchResult | null)[]): number {
  let best = -1;
  let bestScore = -Infinity;
  results.forEach((result, i) => {
    if (result !== null && result.score > bestScore) {
      best = i;
      bestScore = result.score;
    }
  });
  if (best < 0) throw new Error("the search returned no results");
  return best;
}

/** The search's pick: the best mean if it beats the network's top move at
 * z > SEARCH_Z, else the top move. Without the gate, a move that looks best
 * by luck in a few worlds would override the network too often. */
function gatedLeader(results: (SearchResult | null)[], top: number): number {
  const best = leader(results);
  const lead = results[best]!;
  return best !== top && results[top] !== null && lead.z <= SEARCH_Z ? top : best;
}

/** Which moves are out after this chunk: those whose interval tops out
 * below the bottom of the leader's. A move that climbs back is in again. */
function nextOutAt(results: (SearchResult | null)[], previous: (number | null)[], worlds: number): (number | null)[] {
  const lead = results[leader(results)]!;
  const floor = lead.score - SPREADS * lead.spread;
  return results.map((result, i) => {
    if (result === null) return null;
    if (result.score + SPREADS * result.spread >= floor) return null;
    return previous[i] ?? worlds;
  });
}

/** How sure the pick is. With two or more moves searched and the network's
 * top move kept, the chance its best rival does not really beat it (paired
 * over the shared worlds). With another move picked, the chance its true
 * score beats the runner-up's, treating their errors as independent;
 * the worlds are shared, so the true chance is a little higher. Otherwise
 * the network's probability for its pick. */
function confidence(search: Searched | null, lead: number, top: number, networkProbability: number): number {
  if (search === null || searchedCount(search) < 2) return networkProbability;
  if (lead === top) {
    // Paired against the top move: the chance that no rival really beats it.
    const rival = Math.max(...search.results.flatMap((result, i) => (result !== null && i !== top ? [result.z] : [])));
    return normalCdf(-rival);
  }
  const first = search.results[lead]!;
  let second: SearchResult | null = null;
  search.results.forEach((result, i) => {
    if (result !== null && i !== lead && (second === null || result.score > second.score)) second = result;
  });
  const runnerUp = second as SearchResult | null;
  if (runnerUp === null) return networkProbability;
  const spread = Math.hypot(first.spread, runnerUp.spread);
  if (spread === 0) return first.score > runnerUp.score ? 1 : 0.5;
  return normalCdf((first.score - runnerUp.score) / spread);
}

const searchedCount = (search: Searched) => search.results.filter((result) => result !== null).length;

function footText(search: Searched | null, moveCount: number): string {
  if (search === null) return "The network's choice, without search.";
  const searched = searchedCount(search);
  const alive = search.outAt.filter((at, i) => at === null && search.results[i] !== null).length;
  const top = searched < moveCount ? ` (top ${searched} of ${moveCount})` : "";
  return `${search.worlds} of ${search.total} worlds · ${alive} of ${searched} moves still in it${top} · network's move stands unless z > ${SEARCH_Z} · ${search.seconds.toFixed(1)} s`;
}

/** A square's side as a share of its cell, for a mean rank score. */
const squareSize = (rank: number) => clamp((rank - RANK_LOW) / (RANK_HIGH - RANK_LOW), 0.12, 1);

/** The standard normal CDF (Abramowitz and Stegun 7.1.26, error below 1.5e-7). */
function normalCdf(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? (1 + erf) / 2 : (1 - erf) / 2;
}

function toPlay(move: CardMove, seat: number): Play {
  return { seat, kind: move.kind, card: move.card, left: move.left, right: move.right, olympia: move.free === "wonder" };
}

/** BGA's discard pile shows card art without names, so say what the card
 * looks like there: its age, colour and symbols. */
function DiscardLook({ card }: { card: CatalogCard }) {
  return (
    <div className="discard-look">
      <span className="small muted">
        In BGA's pile: the age {card.age} {card.colour} card with
      </span>
      <CardSymbols card={card} />
    </div>
  );
}

/** The chip of a move: its card's colour, or a leader's; an Edifice's
 * choice has the colour of the card it loses, if it is one. */
function chipColour(catalog: Catalog, move: Move): string {
  if (move.leader !== undefined) return "leader";
  if (move.picked === undefined) return cardById(catalog, move.card).colour;
  return move.kind === "card" ? cardById(catalog, move.picked[0]!).colour : "face";
}

export function moveText(catalog: Catalog, move: Move, game: Game): string {
  if (move.picked !== undefined) {
    const text = pickText(catalog, game, move);
    return `${text[0]!.toUpperCase()}${text.slice(1)}`;
  }
  const card = move.leader === undefined ? cardById(catalog, move.card).name : leaderById(catalog, move.leader).name;
  if (move.kind === "keep") return `Keep ${card}`;
  if (move.kind === "recruit") return `Recruit ${card}`;
  if (move.kind === "entomb") return `Entomb ${card}`;
  if (move.kind === "discard") return `Discard ${card}`;
  if (move.free === "discard") return `Build ${card} from the discard pile`;
  const paid = paymentText({ kind: move.kind, left: move.left, right: move.right, free: move.free }, game.viewer, game.players.map((p) => p.name));
  const tail = paid === "no trade" ? "" : ` · ${paid}`;
  const effect = move.effect === undefined ? "" : ` for ${move.effect}`;
  if (move.kind === "build") return `Play ${card}${tail}`;
  const joining = joinsEdifice(move.kind) ? ", joining the Edifice," : "";
  const pawn = move.leader === undefined && move.pawnAge !== undefined ? ` · pawn to Age ${roman(move.pawnAge)}` : "";
  return `Wonder stage ${(move.stage ?? 0) + 1}${effect}${joining} with ${card}${pawn}${tail}`;
}

const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x));
export const percent = (x: number) => `${Math.round(x * 100)}%`;
