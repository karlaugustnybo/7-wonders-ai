import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Advice } from "./Advice";
import { api, ApiError, type BgaSync, type BgaTable, type Catalog, type Game, type Play, type Step, type TrackError, type View } from "./api";
import { Entry } from "./Entry";
import { Games } from "./Games";
import { loadGame, roman, saveGame, stepLabels, tableCatalog } from "./game";
import { History } from "./History";
import { LeaderEntry } from "./LeaderEntry";
import { Odds } from "./Odds";
import { Review } from "./Review";
import { loadSettings, saveSettings, SettingsPanel } from "./Settings";
import { Setup } from "./Setup";
import { Sides } from "./Sides";
import { Scores, SeatStrip, statusText, TableView } from "./Table";

type Tab = "play" | "table" | "history" | "games" | "new";
const NO_SUGGESTION = { play: null, final: false };
// How often a followed BGA table is read again: each read is one BGA request
// and takes about 0.6 s of the (single-threaded) server, so advice waits at most that.
const BGA_SYNC_MS = 3_000;

export function App() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [game, setGame] = useState<Game | null>(loadGame);
  const [tab, setTab] = useState<Tab>(game === null ? "new" : "play");
  const [view, setView] = useState<View | null>(null);
  const [error, setError] = useState<TrackError | null>(null);
  const [hand, setHand] = useState<number[] | null>(null);
  const [suggested, setSuggested] = useState<{ play: Play | null; final: boolean }>(NO_SUGGESTION);
  const [settings, setSettings] = useState(loadSettings);
  const [settingsOpen, setSettingsOpen] = useState(false);
  // Your hand on the turn in progress, as the followed BGA table last dealt it.
  const [bgaHand, setBgaHand] = useState<number[] | null>(null);
  // The leaders you pick from now, the same way.
  const [bgaLeaders, setBgaLeaders] = useState<number[] | null>(null);
  const [bgaSync, setBgaSync] = useState<{ at: Date | null; error: string | null }>({ at: null, error: null });
  const [bgaAgain, setBgaAgain] = useState(0);
  // The followed BGA table's seats are still picking their boards' sides.
  const [bgaChoosing, setBgaChoosing] = useState(false);
  const showDealt = useCallback((sync: BgaSync | null) => {
    setBgaHand(sync?.hand ?? null);
    setBgaLeaders(sync?.leaderHand ?? null);
    setBgaChoosing(sync?.choosingSide ?? false);
    setBgaSync({ at: sync === null ? null : new Date(), error: null });
  }, []);
  const request = useRef(0);
  const gameRef = useRef(game);
  gameRef.current = game;

  const fetchCatalog = useCallback(() => {
    setCatalogError(null);
    api.catalog().then(setCatalog, (e: unknown) => setCatalogError(e instanceof ApiError ? e.message : String(e)));
  }, []);
  useEffect(fetchCatalog, [fetchCatalog]);

  useEffect(() => saveGame(game), [game]);
  useEffect(() => saveSettings(settings), [settings]);
  const closeSettings = useCallback(() => setSettingsOpen(false), []);
  const chrome = {
    settingsOpen,
    onSettings: () => setSettingsOpen(!settingsOpen),
    panel: settingsOpen && <SettingsPanel settings={settings} onChange={setSettings} onClose={closeSettings} />,
  };

  // Replay the log on every change; only the latest answer counts.
  useEffect(() => {
    if (game === null) return;
    const ticket = ++request.current;
    api.state({ ...game, hand: null }).then(
      (reply) => {
        if (ticket !== request.current) return;
        setError(reply.error ?? null);
        // No view means no table can be shown; a stale one would mislead.
        setView(reply.view ?? null);
      },
      (e: unknown) => {
        if (ticket === request.current) setError({ step: null, message: e instanceof ApiError ? e.message : String(e) });
      },
    );
  }, [game]);

  // Follow a BGA table: read it now and every BGA_SYNC_MS while the page is
  // in view, until the game ends. BGA's log replaces the steps: it is the record.
  const bgaTable = game?.bga?.table;
  const bgaServer = game?.bga?.gameserver;
  const over = view?.next === "game_over";
  useEffect(() => {
    if (bgaTable === undefined || bgaServer === undefined || over) return;
    const table: BgaTable = { table: bgaTable, gameserver: bgaServer };
    let stopped = false;
    let reading = false;
    const sync = async () => {
      if (reading || document.visibilityState !== "visible") return;
      reading = true;
      try {
        const reply = await api.bga(table);
        if (stopped) return;
        const current = gameRef.current;
        if (current?.bga?.table === table.table) {
          // The boards change once when the seats have picked their sides; names stay as you typed them.
          const wonders = reply.game.players.map((p) => p.wonder);
          if (wonders.length === current.players.length && wonders.some((w, i) => w !== current.players[i]!.wonder)) {
            setGame({ ...current, players: current.players.map((p, i) => ({ ...p, wonder: wonders[i]! })), steps: reply.game.steps });
            setHand(null);
            setSuggested(NO_SUGGESTION);
          } else if (JSON.stringify([current.steps, current.snapshot ?? null]) !== JSON.stringify([reply.game.steps, reply.game.snapshot ?? null])) {
            const { steps, pile, lastCardFirst, snapshot, leaders, expertLeaders, edifices } = reply.game;
            setGame({ ...current, steps, pile: pile ?? null, lastCardFirst, snapshot, leaders, expertLeaders, edifices });
            setHand(null);
            setSuggested(NO_SUGGESTION);
          } else if (JSON.stringify(current.pile ?? null) !== JSON.stringify(reply.game.pile ?? null)) {
            // BGA can open the pile a read after the step that earned the build.
            setGame({ ...current, pile: reply.game.pile ?? null });
          }
        }
        showDealt(reply);
      } catch (e) {
        if (!stopped) setBgaSync((last) => ({ at: last.at, error: e instanceof ApiError ? e.message : String(e) }));
      } finally {
        reading = false;
      }
    };
    void sync();
    const timer = setInterval(() => void sync(), BGA_SYNC_MS);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [bgaTable, bgaServer, over, bgaAgain, showDealt]);

  const onHand = useCallback((next: number[] | null) => {
    setHand(next);
    setSuggested(NO_SUGGESTION);
  }, []);
  const onSuggest = useCallback((play: Play | null, final: boolean) => setSuggested({ play, final }), []);

  // A followed BGA game shows the trading posts under BGA's names.
  const cards = useMemo(() => (catalog === null || game === null ? null : tableCatalog(catalog, game)), [catalog, game]);

  if (catalog === null) {
    return (
      <Shell tab={tab} setTab={setTab} hasGame={false} {...chrome}>
        {catalogError === null ? (
          <p className="muted">Connecting to the engine…</p>
        ) : (
          <div className="notice">
            <p className="error">{catalogError}</p>
            <p className="hint">
              Start it from the repo: <code>cd python && uv run python -m py7wonders_ml.tracker_api</code>
            </p>
            <button type="button" onClick={fetchCatalog}>
              try again
            </button>
          </div>
        )}
      </Shell>
    );
  }

  // The server keeps every game with a hand typed, so switching loses nothing.
  const switchGame = (next: Game | null) => {
    setView(null);
    setError(null);
    setHand(null);
    setSuggested(NO_SUGGESTION);
    showDealt(null);
    setGame(next);
  };

  if (tab === "games") {
    return (
      <Shell tab="games" setTab={setTab} hasGame={game !== null} {...chrome}>
        <Games
          catalog={catalog}
          game={game}
          onOpen={(next) => {
            switchGame(next);
            setTab("play");
          }}
          onDeleteCurrent={() => switchGame(null)}
        />
      </Shell>
    );
  }

  if (game === null || cards === null || tab === "new") {
    return (
      <Shell tab="new" setTab={setTab} hasGame={game !== null} {...chrome}>
        <Setup
          catalog={catalog}
          previous={game}
          onStart={(next, sync) => {
            switchGame(next);
            showDealt(sync);
            setTab("play");
          }}
        />
      </Shell>
    );
  }

  const rename = (seat: number, name: string) => setGame({ ...game, players: game.players.map((p, i) => (i === seat ? { ...p, name } : p)) });
  const changeWonder = (seat: number, wonder: number) => setGame({ ...game, players: game.players.map((p, i) => (i === seat ? { ...p, wonder } : p)) });
  // A new log starts a new question, so the typed hand and its advice go.
  const setSteps = (steps: Step[]) => {
    setGame({ ...game, steps });
    setHand(null);
    setSuggested(NO_SUGGESTION);
  };

  // Check a new step against the whole log before keeping it.
  async function record(step: Step): Promise<string | null> {
    if (game === null) return "no game";
    const steps = [...game.steps, step];
    try {
      const reply = await api.state({ ...game, steps, hand: null });
      if (reply.error !== undefined) return reply.error.message;
      // Show the new table at once rather than the old one until the replay returns.
      if (reply.view !== undefined) setView(reply.view);
    } catch (e) {
      return e instanceof ApiError ? e.message : String(e);
    }
    setSteps(steps);
    return null;
  }

  const labels = stepLabels(game.steps, game.players.length);
  const brokenLabel = error?.step != null && labels[error.step] ? labels[error.step] : null;
  const ready = view !== null && error === null;
  const leaderStep = view !== null && (view.next === "draft" || view.next === "recruit" || view.next === "leader_power");
  // BGA's hand starts the entry when it fits the turn you are on.
  const viewerSeat = view?.seats[game.viewer];
  const dealtHand =
    game.bga !== undefined && bgaHand !== null && view?.next === "turn" && view.acting.includes(game.viewer) && bgaHand.length === viewerSeat?.hand_size
      ? bgaHand
      : null;
  const dealtLeaders =
    game.bga !== undefined && bgaLeaders !== null && view?.next === "draft" && bgaLeaders.length === view.leader_draft.length ? bgaLeaders : null;
  const strip = view && <SeatStrip catalog={cards} game={game} view={view} onRename={rename} onWonder={changeWonder} />;

  return (
    <Shell tab={tab} setTab={setTab} hasGame {...chrome}>
      {tab === "play" && (
        <>
          {error !== null && (
            <div className="notice">
              <p className="error">
                {brokenLabel ? `Age ${roman(brokenLabel.age)}, turn ${brokenLabel.turn}: ` : ""}
                {error.message}
              </p>
              {error.step !== null && (
                <button type="button" onClick={() => setTab("history")}>
                  fix it in history
                </button>
              )}
            </div>
          )}
          {ready && view.next === "game_over" && (
            <>
              <Scores catalog={cards} game={game} view={view} />
              <Odds game={game} over />
            </>
          )}
          {ready && view.next !== "game_over" && (
            <>
              <div className="status small muted">{statusText(view)}</div>
              {game.bga !== undefined && (
                <BgaStatus
                  table={game.bga.table}
                  sync={bgaSync}
                  onSync={() => setBgaAgain((n) => n + 1)}
                  onStop={() => setGame({ ...game, bga: undefined })}
                />
              )}
              {game.bga !== undefined && bgaChoosing && game.steps.length === 0 && <Sides catalog={catalog} game={game} />}
              {hand !== null && view.next === "turn" && <Advice catalog={cards} game={{ ...game, hand }} onSuggest={onSuggest} />}
              {hand !== null && view.next === "draft" && <Advice catalog={cards} game={{ ...game, hand: null, leaderHand: hand }} onSuggest={onSuggest} />}
              {/* The log knows the leaders you hold after the draft. */}
              {(view.next === "recruit" || view.next === "leader_power") && view.acting.includes(game.viewer) && (
                <Advice catalog={cards} game={{ ...game, hand: null }} onSuggest={onSuggest} />
              )}
              {/* A build from the discard pile and an Edifice's choice need no hand: what they pick from is public. */}
              {(view.next === "discard_build" || view.next === "choose") && view.acting.includes(game.viewer) && (
                <Advice catalog={cards} game={{ ...game, hand: null }} onSuggest={onSuggest} />
              )}
              {leaderStep ? (
                <LeaderEntry
                  key={`${game.steps.length}-${view.age}-${view.turn}-${view.next}-${dealtLeaders?.join(",") ?? ""}`}
                  catalog={cards}
                  game={game}
                  view={view}
                  initial={dealtLeaders === null ? undefined : { type: "draft", hand: dealtLeaders, keep: null }}
                  onHand={onHand}
                  onCommit={record}
                />
              ) : (
                <Entry
                  key={`${game.steps.length}-${view.age}-${view.turn}-${view.next}-${dealtHand?.join(",") ?? ""}`}
                  catalog={cards}
                  game={game}
                  view={view}
                  initial={dealtHand === null ? undefined : { type: "turn", hand: dealtHand, plays: [] }}
                  suggested={suggested.play}
                  // A followed BGA table records every play itself. Autoplay there would
                  // log your play before you make it, and on a turn only you act
                  // (Babylon's extra turn) that hides the advice at once.
                  autoplay={settings.play && game.bga === undefined && suggested.final ? suggested.play : null}
                  onHand={onHand}
                  onCommit={record}
                />
              )}
              {game.steps.some((step) => step.type === "turn") && <Review catalog={cards} game={game} />}
            </>
          )}
          {game.steps.length > 0 && (
            <div className="undo">
              <button type="button" className="link" onClick={() => setSteps(game.steps.slice(0, -1))}>
                undo the last step
              </button>
            </div>
          )}
          {strip}
        </>
      )}
      {tab === "table" && view && <TableView catalog={cards} game={game} view={view} onRename={rename} onWonder={changeWonder} />}
      {tab === "history" && (
        <>
          {ready && game.steps.some((step) => step.type === "turn") && <Odds game={game} over={view.next === "game_over"} />}
          <History catalog={cards} game={game} error={error} onSteps={setSteps} />
        </>
      )}
    </Shell>
  );
}

/** Which BGA table the log follows and when it was last read. */
function BgaStatus({ table, sync, onSync, onStop }: { table: string; sync: { at: Date | null; error: string | null }; onSync: () => void; onStop: () => void }) {
  const at = sync.at?.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  return (
    <div className="bga-status small">
      <span className="muted">
        following BGA table {table}
        {at !== undefined && ` · read ${at}`}
      </span>
      {sync.error !== null && <span className="error">{sync.error}</span>}
      <button type="button" className="link" onClick={onSync}>
        read now
      </button>
      <button type="button" className="link" onClick={onStop}>
        stop following
      </button>
    </div>
  );
}

interface ShellProps {
  tab: Tab;
  setTab: (tab: Tab) => void;
  hasGame: boolean;
  settingsOpen: boolean;
  onSettings: () => void;
  /** The settings panel while it is open. */
  panel: React.ReactNode;
  children: React.ReactNode;
}

function Shell({ tab, setTab, hasGame, settingsOpen, onSettings, panel, children }: ShellProps) {
  const tabs: Tab[] = hasGame ? ["play", "table", "history", "games", "new"] : ["games", "new"];
  return (
    <main className="app">
      <nav>
        <span className="logo">seven wonders · tracker</span>
        <span className="menu">
          {tabs.map((t) => (
            <button key={t} type="button" aria-current={tab === t ? "page" : undefined} onClick={() => setTab(t)}>
              {t === "new" ? "new game" : t}
            </button>
          ))}
          <button type="button" className="settings-toggle" aria-expanded={settingsOpen} onClick={onSettings}>
            settings
          </button>
        </span>
        {panel}
      </nav>
      {children}
    </main>
  );
}
