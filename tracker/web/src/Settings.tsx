import { useEffect, useRef, useState } from "react";
import { api, ApiError, type Models, type Settings } from "./api";

/** Versioned: v2 moved the defaults to the best search measured against a
 * human-like field (4 moves x 256 worlds, people-model rollouts), so
 * settings saved under the old key are dropped rather than kept at 512 / all. */
const STORAGE_KEY = "seven-wonders-tracker-settings-v2";
export const SETTINGS_DEFAULT: Settings = { model: null, worlds: 256, moves: 4, rollouts: null, search: true, play: true };
/** Choices for how many of the network's top moves to search; null is all.
 * 4 is the tested default; 8 gained a little at 7p, at about twice the time. */
const MOVES_CHOICES = [null, 4, 8] as const;
/** Rollout opponents' softmax temperatures: greedy, people-like, the
 * network's own spread, and the noisy rollouts that beat greedy ones. */
const TEMPERATURE_CHOICES = [0, 0.3, 1, 5] as const;
/** In a rollouts spec: the advising network itself. */
const SELF = "self";
/** The server's bound on a request; it only stops a runaway number. */
const WORLDS_MAX = 1 << 20;
/** Slider stops: roughly doubling, so each stop narrows the intervals by about 1.4×. */
const WORLDS_STOPS = [32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000];
/** Seconds per world per player, from searches timed on this laptop (2.1 s
 * for 512 worlds at 3 players, 4.8 s at 7). Hands with more moves take longer. */
const SECONDS_PER_WORLD_PLAYER = 0.00134;

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === null) return SETTINGS_DEFAULT;
    const value: unknown = JSON.parse(raw);
    if (typeof value !== "object" || value === null) return SETTINGS_DEFAULT;
    const { model, worlds, moves, rollouts, search, play } = value as Partial<Record<keyof Settings, unknown>>;
    return {
      model: typeof model === "string" ? model : null,
      worlds: typeof worlds === "number" && Number.isInteger(worlds) && worlds >= 1 && worlds <= WORLDS_MAX ? worlds : SETTINGS_DEFAULT.worlds,
      moves: moves === null || (typeof moves === "number" && MOVES_CHOICES.some((choice) => choice === moves)) ? moves : SETTINGS_DEFAULT.moves,
      rollouts: typeof rollouts === "string" && parseRollouts(rollouts) !== null ? rollouts : null,
      search: typeof search === "boolean" ? search : SETTINGS_DEFAULT.search,
      play: typeof play === "boolean" ? play : SETTINGS_DEFAULT.play,
    };
  } catch {
    return SETTINGS_DEFAULT;
  }
}

export function saveSettings(settings: Settings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Private windows and full storage: the settings last until reload.
  }
}

interface Props {
  settings: Settings;
  players: number;
  onChange: (settings: Settings) => void;
  onClose: () => void;
}

/** Which network advises, how many worlds and moves the search plays, who
 * plays the other seats in its rollouts, whether it runs, and whether its
 * move is played for you. Opens from the nav, closes on Escape or a click outside. */
export function SettingsPanel({ settings, players, onChange, onClose }: Props) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    const onPointer = (e: PointerEvent) => {
      const target = e.target;
      if (target instanceof Element && !panel.current?.contains(target) && !target.closest(".settings-toggle")) onClose();
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointer);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointer);
    };
  }, [onClose]);
  const [models, setModels] = useState<Models | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.models().then(setModels, (e: unknown) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);

  return (
    <div className="settings" ref={panel} role="dialog" aria-label="Settings">
      {error !== null && <p className="error small">{error}</p>}
      {models === null && error === null && <p className="hint">Listing checkpoints…</p>}
      {models !== null && <ModelPicker models={models} model={settings.model} onPick={(model) => onChange({ ...settings, model })} />}
      <WorldsPicker worlds={settings.worlds} players={players} onPick={(worlds) => onChange({ ...settings, worlds })} />
      <MovesPicker moves={settings.moves} onPick={(moves) => onChange({ ...settings, moves })} />
      {models !== null && <RolloutsPicker models={models} rollouts={settings.rollouts} onPick={(rollouts) => onChange({ ...settings, rollouts })} />}
      <label className="check">
        <input type="checkbox" checked={settings.search} onChange={(e) => onChange({ ...settings, search: e.target.checked })} />
        search each turn <span className="muted">· off: the network's choice</span>
      </label>
      <label className="check">
        <input type="checkbox" checked={settings.play} onChange={(e) => onChange({ ...settings, play: e.target.checked })} />
        play the advice for you
      </label>
    </div>
  );
}

function ModelPicker({ models, model, onPick }: { models: Models; model: string | null; onPick: (model: string | null) => void }) {
  const current = model ?? models.default;
  return (
    <section>
      <h3 className="small">model</h3>
      <ModelList
        label="Models"
        paths={models.models.map(({ path }) => path)}
        current={current}
        defaultPath={models.default}
        // The default is stored as null, so a later change of default follows.
        onPick={(path) => onPick(path === models.default ? null : path)}
      />
    </section>
  );
}

/** Who plays the other seats in the search's rollouts: a network and a
 * temperature. The default (people-a at 0.3) beat the network's own noisy
 * rollouts against a human-like field. */
function RolloutsPicker({ models, rollouts, onPick }: { models: Models; rollouts: string | null; onPick: (rollouts: string | null) => void }) {
  const current = parseRollouts(rollouts ?? models.rollouts) ?? { path: SELF, temperature: 0 };
  // The default is stored as null, so a later change of default follows.
  const pick = (path: string, temperature: number) => {
    const spec = `${path}@${temperature}`;
    onPick(sameRollouts(spec, models.rollouts) ? null : spec);
  };
  const defaultSpec = parseRollouts(models.rollouts);
  return (
    <section>
      <h3 className="small">
        rollout opponents <span className="muted">· who plays the other seats in the search</span>
      </h3>
      <span className="seg" role="group" aria-label="Rollout opponents' temperature">
        {TEMPERATURE_CHOICES.map((choice) => (
          <button key={choice} type="button" aria-pressed={choice === current.temperature} onClick={() => pick(current.path, choice)}>
            {choice === 0 ? "greedy" : `T ${choice}`}
          </button>
        ))}
      </span>
      <ModelList
        label="Rollout opponents"
        paths={[SELF, ...models.models.map(({ path }) => path)]}
        current={current.path}
        defaultPath={defaultSpec?.path ?? null}
        names={{ [SELF]: "the advising network" }}
        onPick={(path) => pick(path, current.temperature)}
      />
      <p className="hint">Default {models.rollouts}: a model of BGA players, sampled like people play.</p>
    </section>
  );
}

interface ModelListProps {
  label: string;
  paths: string[];
  current: string;
  defaultPath: string | null;
  names?: Record<string, string>;
  onPick: (path: string) => void;
}

function ModelList({ label, paths, current, defaultPath, names = {}, onPick }: ModelListProps) {
  const [query, setQuery] = useState("");
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const found = paths.filter((path) => words.every((word) => (names[path] ?? path).toLowerCase().includes(word)));
  return (
    <>
      <input value={query} placeholder="search models…" aria-label={`Search ${label.toLowerCase()}`} onChange={(e) => setQuery(e.target.value)} />
      <ul className="models" aria-label={label}>
        {found.length === 0 && <li className="hint">No model matches.</li>}
        {found.map((path) => (
          <li key={path}>
            <button type="button" aria-pressed={path === current} onClick={() => onPick(path)}>
              <span>{names[path] ?? path}</span>
              {path === defaultPath && <span className="muted">default</span>}
            </button>
          </li>
        ))}
      </ul>
    </>
  );
}

/** A rollouts spec `PATH@TEMPERATURE` split, or null when it is not one. */
function parseRollouts(spec: string): { path: string; temperature: number } | null {
  const at = spec.lastIndexOf("@");
  if (at <= 0) return null;
  const temperature = Number(spec.slice(at + 1));
  if (!Number.isFinite(temperature) || temperature < 0) return null;
  return { path: spec.slice(0, at), temperature };
}

function sameRollouts(a: string, b: string): boolean {
  const left = parseRollouts(a);
  const right = parseRollouts(b);
  return left !== null && right !== null && left.path === right.path && left.temperature === right.temperature;
}

function WorldsPicker({ worlds, players, onPick }: { worlds: number; players: number; onPick: (worlds: number) => void }) {
  const [typed, setTyped] = useState(String(worlds));
  useEffect(() => setTyped(String(worlds)), [worlds]);
  const stop = nearestStop(worlds);
  const seconds = worlds * players * SECONDS_PER_WORLD_PLAYER;
  const commit = () => {
    const value = Number(typed);
    if (Number.isInteger(value) && value >= 1 && value <= WORLDS_MAX) onPick(value);
    else setTyped(String(worlds));
  };
  return (
    <section>
      <h3 className="small">
        worlds per move <span className="muted">· about {duration(seconds)} at {players} players</span>
      </h3>
      <div className="worlds">
        <input
          type="range"
          min={0}
          max={WORLDS_STOPS.length - 1}
          step={1}
          value={stop}
          aria-label="Worlds per move"
          aria-valuetext={`${worlds} worlds`}
          onChange={(e) => onPick(WORLDS_STOPS[Number(e.target.value)]!)}
        />
        <input
          className="worlds-number"
          inputMode="numeric"
          value={typed}
          aria-label="Worlds per move, exact"
          onChange={(e) => setTyped(e.target.value.replace(/\D/g, ""))}
          onBlur={commit}
          onKeyDown={(e) => e.key === "Enter" && commit()}
        />
      </div>
      <div className="ticks small muted" aria-hidden>
        {WORLDS_STOPS.filter((_, i) => i % 2 === 0).map((value) => (
          <span key={value}>{value >= 1000 ? `${value / 1000}k` : value}</span>
        ))}
      </div>
      <p className="hint">Four times the worlds halve the intervals. Type any number up to {WORLDS_MAX.toLocaleString("en")}.</p>
    </section>
  );
}

function MovesPicker({ moves, onPick }: { moves: number | null; onPick: (moves: number | null) => void }) {
  return (
    <section>
      <h3 className="small">moves searched <span className="muted">· the network's top</span></h3>
      <span className="seg" role="group" aria-label="Moves searched">
        {MOVES_CHOICES.map((choice) => (
          <button key={choice ?? "all"} type="button" aria-pressed={choice === moves} onClick={() => onPick(choice)}>
            {choice === null ? "all" : choice}
          </button>
        ))}
      </span>
      <p className="hint">The network's most likely moves. Fewer moves get the same worlds in less time.</p>
    </section>
  );
}

function nearestStop(worlds: number): number {
  let best = 0;
  WORLDS_STOPS.forEach((value, i) => {
    if (Math.abs(Math.log(value / worlds)) < Math.abs(Math.log(WORLDS_STOPS[best]! / worlds))) best = i;
  });
  return best;
}

function duration(seconds: number): string {
  if (seconds < 1) return "under a second";
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}
