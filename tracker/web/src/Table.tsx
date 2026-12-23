import type { Catalog, Game, SeatView, View } from "./api";
import { Combobox, type Item } from "./Combobox";
import { cardById, leaderById, leaderCard, leaderCostText, passing, roman, seatsFrom, wonderLabel } from "./game";
import { CardTip } from "./Symbols";

const COLOUR_ORDER = ["brown", "grey", "yellow", "blue", "red", "green", "purple"];

interface SeatProps {
  catalog: Catalog;
  game: Game;
  view: View;
  seat: number;
  /** Where the seat sits from you: "you", "left", "right" or "". */
  place: string;
  compact?: boolean;
  onRename: (seat: number, name: string) => void;
  onWonder: (seat: number, wonder: number) => void;
}

/** First-edition and English spellings, so "ephesus" finds Ephesos. */
const WONDER_ALIASES: Record<string, string> = {
  Ephesos: "Ephesus",
  Gizah: "Giza",
  Halikarnassos: "Halicarnassus",
  Rhodos: "Rhodes",
};

/** The boards to pick from; an expansion's own boards only in its game. */
export function wonderItems(catalog: Catalog, leaders: boolean, edifice: boolean): Item[] {
  const boards = [...catalog.wonders, ...(leaders ? catalog.leaderWonders : []), ...(edifice ? catalog.edificeWonders : [])];
  return boards.map((w) => {
    const alias = WONDER_ALIASES[w.name];
    return { key: String(w.id), label: `${w.name} · ${w.side}`, alias: alias === undefined ? undefined : `${alias} · ${w.side}` };
  });
}

/** One seat: its name and board (both editable), coins, shields, score, and
 * its city with one column per card colour. */
export function SeatPanel({ catalog, game, view, seat, place, compact = false, onRename, onWonder }: SeatProps) {
  const state: SeatView | undefined = view.seats[seat];
  const player = game.players[seat];
  if (state === undefined || player === undefined) return null;
  const cards = state.cards.map((id) => cardById(catalog, id));
  const acting = view.acting.includes(seat);
  return (
    <div className={`seat ${place === "you" ? "you" : ""} ${compact ? "compact" : ""}`}>
      <div className="seat-head">
        <input className="name" value={player.name} aria-label={`Name of seat ${seat + 1}`} onChange={(e) => onRename(seat, e.target.value)} />
        <span className="small muted">{place}</span>
      </div>
      <Combobox
        className="wonder small"
        label={`${player.name}'s wonder board`}
        value={wonderLabel(catalog, player.wonder)}
        items={wonderItems(catalog, game.leaders === true, game.edifices !== undefined)}
        onPick={(item) => onWonder(seat, Number(item.key))}
      />
      <div className="stats">
        <span>
          coins <b>{state.coins}</b>
        </span>
        <span>
          shields <b>{state.shields}</b>
        </span>
        <span>
          stages <b>{state.stages_built}/{state.stages_total}</b>
        </span>
        <span>
          score <b>{state.points.total}</b>
        </span>
        {acting && view.next === "turn" && <span className="muted">· {state.hand_size} in hand</span>}
      </div>
      {game.leaders === true && <LeaderStrip catalog={catalog} state={state} />}
      <div className="city">
        {COLOUR_ORDER.map((colour) => {
          const column = cards.filter((card) => card.colour === colour);
          if (column.length === 0) return null;
          return (
            <div key={colour} className={`column ${colour}`}>
              {column.map((card, i) => (
                <CardTip key={`${card.id}-${i}`} card={card} />
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** A seat's leaders: recruited ones by name, then how many it holds and has entombed. */
function LeaderStrip({ catalog, state }: { catalog: Catalog; state: SeatView }) {
  const held = state.leader_hand_size;
  return (
    <div className="leaders">
      {state.leaders.length === 0 && <span className="muted">no leaders</span>}
      {state.leaders.map((id) => {
        const leader = leaderById(catalog, id);
        return (
          <span key={id} className="chip leader">
            <CardTip card={leaderCard(leader)} note={leaderCostText(leader)} />
          </span>
        );
      })}
      {held > 0 && <span className="muted">· {held} in hand</span>}
      {state.entombed.length > 0 && <span className="muted">· {state.entombed.length} entombed</span>}
    </div>
  );
}

interface TableProps {
  catalog: Catalog;
  game: Game;
  view: View;
  onRename: (seat: number, name: string) => void;
  onWonder: (seat: number, wonder: number) => void;
}

/** The table as it sits, you at the bottom: your left neighbour on the
 * left, the seats across in order going left, your right neighbour on the right. */
export function TableView({ catalog, game, view, onRename, onWonder }: TableProps) {
  const players = game.players.length;
  const others = seatsFrom(game.viewer, players).slice(1);
  const left = others[0]!;
  const right = others[others.length - 1]!;
  const across = others.slice(1, -1);
  const middle = Math.max(across.length, 1);
  const panel = (seat: number, place: string) => (
    <SeatPanel catalog={catalog} game={game} view={view} seat={seat} place={place} onRename={onRename} onWonder={onWonder} />
  );
  return (
    <>
      <div className="round" style={{ gridTemplateColumns: `1fr repeat(${middle}, 1fr) 1fr` }}>
        {across.map((seat, i) => (
          <div key={seat} style={{ gridColumn: i + 2, gridRow: 1 }}>
            {panel(seat, "across")}
          </div>
        ))}
        <div style={{ gridColumn: 1, gridRow: 2 }}>{panel(left, "left")}</div>
        <div className="centre" style={{ gridColumn: `2 / span ${middle}`, gridRow: 2 }}>
          {view.next === "game_over" ? (
            <div className="big">Game over</div>
          ) : (
            <>
              <div className="small muted">
                {statusText(view)}
                {view.next === "turn" && ` · passing ${passing(view.age)}`}
              </div>
              <div className="small muted">{view.discarded} in the discard pile</div>
            </>
          )}
        </div>
        <div style={{ gridColumn: middle + 2, gridRow: 2 }}>{panel(right, "right")}</div>
        <div style={{ gridColumn: `2 / span ${middle}`, gridRow: 3 }}>{panel(game.viewer, "you")}</div>
      </div>
      <Scores catalog={catalog} game={game} view={view} />
    </>
  );
}

const CATEGORIES = ["military", "treasury", "wonder", "civilian", "science", "commercial", "guild"] as const;

/** Points so far by category, best total first. */
export function Scores({ game, view }: { catalog: Catalog; game: Game; view: View }) {
  const categories = game.edifices === undefined ? CATEGORIES : [...CATEGORIES, "edifice" as const];
  const order = [...view.seats.keys()].sort((a, b) => view.seats[b]!.points.total - view.seats[a]!.points.total);
  return (
    <table className="scores">
      <thead>
        <tr>
          <th>{view.next === "game_over" ? "final" : "so far"}</th>
          {categories.map((c) => (
            <th key={c} className="n">
              {c}
            </th>
          ))}
          <th className="n">total</th>
        </tr>
      </thead>
      <tbody>
        {order.map((seat) => (
          <tr key={seat} className={seat === game.viewer ? "you" : ""}>
            <td>{game.players[seat]?.name}</td>
            {categories.map((c) => (
              <td key={c} className="n">
                {view.seats[seat]!.points[c]}
              </td>
            ))}
            <td className="n">
              <b>{view.seats[seat]!.points.total}</b>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** The seats in a strip under the questions, from you going left. */
export function SeatStrip({ catalog, game, view, onRename, onWonder }: TableProps) {
  const players = game.players.length;
  return (
    <div className="strip" style={{ gridTemplateColumns: `repeat(${players}, minmax(0, 1fr))` }}>
      {seatsFrom(game.viewer, players).map((seat, i) => (
        <SeatPanel
          key={seat}
          catalog={catalog}
          game={game}
          view={view}
          seat={seat}
          place={i === 0 ? "you" : i === 1 ? "left" : i === players - 1 ? "right" : ""}
          compact
          onRename={onRename}
          onWonder={onWonder}
        />
      ))}
    </div>
  );
}

/** Where the game stands: "age I · turn 3", "leader draft · round 2", "age II · recruit leaders". */
export function statusText(view: View): string {
  switch (view.next) {
    case "draft":
      return `leader draft · round ${view.turn}`;
    case "recruit":
      return `age ${roman(view.age)} · recruit leaders`;
    case "leader_power":
      return `age ${roman(view.age)} · leader power`;
    case "discard_build":
      return `age ${roman(view.age)} · discard build`;
    case "choose":
      return `age ${roman(view.age)} · Edifice choice`;
    default:
      return `age ${roman(view.age)} · turn ${view.turn}`;
  }
}
