import { useEffect, useState } from "react";
import { api, ApiError, type Catalog, type Game, type SavedGame, type SavedGames } from "./api";
import { parseGame, roman, wonderLabel } from "./game";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

interface GamesProps {
  catalog: Catalog;
  /** The game open in the app, marked in the list. */
  game: Game | null;
  onOpen: (game: Game) => void;
  /** The open game was deleted, so the app has none. */
  onDeleteCurrent: () => void;
}

/** Every game the server saved, newest first: open one, or delete it after a second click. */
export function Games({ catalog, game, onOpen, onDeleteCurrent }: GamesProps) {
  const [saved, setSaved] = useState<SavedGames | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    api.games(game).then(
      (reply) => live && setSaved(reply),
      (e: unknown) => live && setError(message(e)),
    );
    return () => {
      live = false;
    };
  }, [game]);

  async function open(id: string) {
    setError(null);
    try {
      const next = parseGame(await api.openGame(id));
      if (next === null) setError("That saved game is not a game the app can read.");
      else onOpen(next);
    } catch (e) {
      setError(message(e));
    }
  }

  async function remove(id: string) {
    if (saved === null) return;
    setError(null);
    try {
      await api.deleteGame(id);
    } catch (e) {
      setError(message(e));
      return;
    }
    setConfirming(null);
    setSaved({ ...saved, games: saved.games.filter((g) => g.id !== id), current: saved.current === id ? null : saved.current });
    if (saved.current === id) onDeleteCurrent();
  }

  if (saved === null) return error === null ? <p className="muted">Loading saved games…</p> : <p className="error">{error}</p>;
  if (saved.games.length === 0) return <p className="muted">No saved games yet. A game is saved once you type your first hand.</p>;

  return (
    <div>
      {error !== null && <p className="error">{error}</p>}
      <div className="games-scroll">
        <table className="games">
          <thead>
            <tr>
              <th>date</th>
              <th>players</th>
              <th>your board</th>
              <th>where</th>
              <th className="n">you</th>
              <th className="n">best</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {saved.games.map((row) => {
              const current = row.id === saved.current;
              return (
                <tr key={row.id} className={current ? "current" : undefined}>
                  <td>{dateText(row.date)}</td>
                  <td>{row.players.join(", ")}</td>
                  <td>{row.wonders[row.viewer] === undefined ? "" : wonderLabel(catalog, row.wonders[row.viewer]!)}</td>
                  <td className={row.error === null ? undefined : "broken"}>{whereText(row)}</td>
                  <td className="n">{row.totals?.[row.viewer] ?? "–"}</td>
                  <td className="n">{row.totals === null ? "–" : Math.max(...row.totals)}</td>
                  <td>
                    <span className="row-actions">
                      {confirming === row.id ? (
                        <>
                          <button type="button" className="danger" onClick={() => void remove(row.id)}>
                            delete for good
                          </button>
                          <button type="button" onClick={() => setConfirming(null)}>
                            keep
                          </button>
                        </>
                      ) : (
                        <>
                          {current ? (
                            <span className="small muted">open now</span>
                          ) : (
                            <button type="button" onClick={() => void open(row.id)}>
                              open
                            </button>
                          )}
                          <button type="button" aria-label={`Delete the game of ${dateText(row.date)}`} onClick={() => setConfirming(row.id)}>
                            delete
                          </button>
                        </>
                      )}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {saved.more && <p className="hint games-foot">Only the newest {saved.games.length} games are listed.</p>}
    </div>
  );
}

function whereText(row: SavedGame): string {
  if (row.error !== null) return row.error;
  if (row.next === "game_over") return "finished";
  return row.turn > 0 ? `age ${roman(row.age)}, turn ${row.turn}` : `age ${roman(row.age)}, leaders`;
}

/** "9 Dec" from "2026-12-09". */
function dateText(date: string): string {
  const [, month, day] = date.split("-").map(Number);
  return month === undefined || day === undefined ? date : `${day} ${MONTHS[month - 1] ?? month}`;
}

function message(e: unknown): string {
  return e instanceof ApiError ? e.message : String(e);
}
