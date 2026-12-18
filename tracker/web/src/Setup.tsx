import { useState } from "react";
import { api, ApiError, type BgaSync, type Catalog, type Game } from "./api";
import { Combobox } from "./Combobox";
import { allWonders, wonderLabel } from "./game";
import { wonderItems } from "./Table";

const PLAYERS_MIN = 3;
const PLAYERS_MAX = 7;

interface Seat {
  name: string;
  wonder: number | null;
}

interface Props {
  catalog: Catalog;
  previous: Game | null;
  /** Starts the game; `hand` is your hand on the turn in progress, when a BGA table dealt one. */
  /** `choosingSide` when a followed BGA table is still picking sides. */
  onStart: (game: Game, hand: number[] | null, choosingSide: boolean) => void;
}

/** A new game: who sits where, going left around the table, their boards, and which seat is you. */
export function Setup({ catalog, previous, onStart }: Props) {
  const [seats, setSeats] = useState<Seat[]>(
    previous?.players.map((p) => ({ name: p.name, wonder: null })) ??
      Array.from({ length: 4 }, (_, i) => ({ name: i === 0 ? "You" : "", wonder: null })),
  );
  const [viewer, setViewer] = useState(previous?.viewer ?? 0);
  const [leaders, setLeaders] = useState(previous?.leaders === true);

  const boardName = (id: number) => allWonders(catalog).find((w) => w.id === id)?.name;
  const leaderBoard = (id: number) => catalog.leaderWonders.some((w) => w.id === id);
  const names = seats.map((s, i) => s.name.trim() || `Seat ${i + 1}`);
  const problems: string[] = [];
  seats.forEach((seat, i) => {
    if (seat.wonder === null) problems.push(`${names[i]} needs a wonder board.`);
    else if (!leaders && leaderBoard(seat.wonder)) problems.push(`${names[i]}'s board comes with Leaders: turn Leaders on, or pick another board.`);
  });
  const boards = seats.flatMap((s) => (s.wonder === null ? [] : [boardName(s.wonder)]));
  if (new Set(boards).size < boards.length) problems.push("Each wonder can be at the table only once.");

  function resize(count: number) {
    setSeats((current) =>
      count <= current.length ? current.slice(0, count) : [...current, ...Array.from({ length: count - current.length }, () => ({ name: "", wonder: null }))],
    );
    setViewer((v) => Math.min(v, count - 1));
  }

  function update(index: number, change: Partial<Seat>) {
    setSeats((current) => current.map((seat, i) => (i === index ? { ...seat, ...change } : seat)));
  }

  function start() {
    if (problems.length > 0) return;
    onStart({
      players: seats.map((s, i) => ({ name: names[i]!, wonder: s.wonder! })),
      viewer,
      steps: [],
      hand: null,
      leaders,
    }, null, false);
  }

  return (
    <div className="setup">
      <h2 className="big">New game</h2>
      <BgaLink onFollow={(sync) => onStart({ ...sync.game, bga: sync.bga }, sync.hand, sync.choosingSide)} />
      <p className="hint">Or set up a table by hand:</p>
      <div className="setup-count">
        <span className="muted">players</span>
        <span className="seg" role="group" aria-label="Number of players">
          {Array.from({ length: PLAYERS_MAX - PLAYERS_MIN + 1 }, (_, i) => PLAYERS_MIN + i).map((count) => (
            <button key={count} type="button" aria-pressed={seats.length === count} onClick={() => resize(count)}>
              {count}
            </button>
          ))}
        </span>
      </div>
      <label className="check">
        <input type="checkbox" checked={leaders} onChange={(e) => setLeaders(e.target.checked)} /> Leaders expansion
      </label>
      <p className="hint">List the players in seat order, going left around the table from anyone. Tick the seat you advise.</p>
      <ol className="setup-seats">
        {seats.map((seat, i) => (
          <li key={i}>
            <span className="muted small">{i + 1}</span>
            <input value={seat.name} placeholder={`Seat ${i + 1}`} aria-label={`Name of seat ${i + 1}`} onChange={(e) => update(i, { name: e.target.value })} />
            <Combobox
              label={`Wonder board of seat ${i + 1}`}
              placeholder="wonder · side"
              value={seat.wonder === null ? undefined : wonderLabel(catalog, seat.wonder)}
              items={wonderItems(catalog, leaders)}
              onPick={(item) => update(i, { wonder: Number(item.key) })}
            />
            <label className="you-pick">
              <input type="radio" name="viewer" checked={viewer === i} onChange={() => setViewer(i)} /> you
            </label>
          </li>
        ))}
      </ol>
      {problems.length > 0 && <p className="hint">{problems[0]}</p>}
      <button type="button" className="primary" disabled={problems.length > 0} onClick={start}>
        Start game
      </button>
    </div>
  );
}

/** Follow a BGA table you play at: seats, boards, your hands and everyone's plays come from BGA. */
function BgaLink({ onFollow }: { onFollow: (sync: BgaSync) => void }) {
  const [link, setLink] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  async function follow(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setMessage(null);
    try {
      const sync = await api.bga({ link });
      setBusy(false);
      onFollow(sync);
    } catch (e) {
      setBusy(false);
      setMessage(e instanceof ApiError ? e.message : String(e));
    }
  }

  return (
    <form className="bga-link" onSubmit={follow}>
      <label htmlFor="bga-link">From a BGA table you play at</label>
      <span className="bga-link-row">
        <input id="bga-link" value={link} placeholder="boardgamearena.com/…?table=…" onChange={(e) => setLink(e.target.value)} />
        <button type="submit" className="primary" disabled={busy || link.trim() === ""}>
          {busy ? "reading…" : "follow"}
        </button>
      </span>
      {message !== null && <p className="error small">{message}</p>}
      <p className="hint">Read through your logged-in browser (Ardia). Your hand and every seat's plays fill in as the game goes.</p>
    </form>
  );
}
