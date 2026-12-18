import { useEffect, useRef, useState } from "react";
import { api, ApiError, type Catalog, type Game, type SearchResult, type Settings } from "./api";
import { percent } from "./Advice";

/** The pick stands as sure past this paired z-score, as the move search's gate does. */
const SURE_Z = 1;
const SIDE_NAMES = ["Day", "Night"] as const;

interface Props {
  catalog: Catalog;
  /** The log before its first turn; the viewer's board counts, not its side. */
  game: Game;
  settings: Settings;
}

/** Day or Night for the viewer's board, on one line: both sides played out
 * in the same freshly dealt worlds, running as soon as it shows. */
export function Sides({ catalog, game, settings }: Props) {
  const [results, setResults] = useState<{ worlds: number; asked: number; sides: [SearchResult, SearchResult] | null } | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  // The board's name and the seats are the question; a side placeholder or a rename is not.
  const board = catalog.wonders.find((w) => w.id === game.players[game.viewer]?.wonder)?.name ?? "your board";
  const key = JSON.stringify([game.players.map((p) => catalog.wonders.find((w) => w.id === p.wonder)?.name), game.viewer, settings.model, settings.rollouts]);

  useEffect(() => {
    const controller = new AbortController();
    abort.current = controller;
    setResults(null);
    setError(null);
    setRunning(true);
    api
      .sides(game, settings, controller.signal, (event) => {
        if (event.type === "start") setResults({ worlds: 0, asked: event.worlds, sides: null });
        else setResults((last) => ({ worlds: event.worlds, asked: last?.asked ?? event.worlds, sides: event.results }));
      })
      .catch((e: unknown) => setError(e instanceof ApiError ? e.message : String(e)))
      .finally(() => setRunning(false));
    return () => controller.abort();
    // `key` stands for the game and settings that change the answer.
  }, [key]);

  if (error !== null) {
    return (
      <div className="sides">
        <span className="pick">Day or Night?</span>
        <span className="detail error">{error}</span>
      </div>
    );
  }
  if (results === null || results.sides === null) {
    return (
      <div className="sides" aria-live="polite">
        <span className="pick">Day or Night?</span>
        <span className="detail muted">comparing {board}'s sides…</span>
      </div>
    );
  }
  const [day, night] = results.sides;
  const lead = night.score > day.score ? 1 : 0;
  const [best, other] = lead === 1 ? [night, day] : [day, night];
  const sure = Math.abs(night.z) >= SURE_Z;
  const worldsText = running ? `${results.worlds} of ${results.asked} worlds` : `${results.worlds} worlds`;
  return (
    <div className="sides" aria-live="polite">
      <span className="pick">{SIDE_NAMES[lead]}</span>
      <span className="detail">
        {signed(100 * (best.win - other.win))}% wins, {signed(best.points - other.points)} points over {SIDE_NAMES[1 - lead]} ·{" "}
        <span className="muted">
          {sure ? "sure" : "too close to call"}, {worldsText} · {percent(best.win)} wins, {best.points.toFixed(1)} pts
        </span>
      </span>
      {running && (
        <button type="button" onClick={() => abort.current?.abort()}>
          Stop
        </button>
      )}
    </div>
  );
}

const signed = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}`;
