import { useEffect, useRef, useState } from "react";
import { api, ApiError, type Game } from "./api";
import { percent } from "./Advice";
import { roman, seatsFrom, stepLabels } from "./game";

/** Line colours, all blues: you get the first, the others follow round the
 * table from you. Hue and lightness both step, so seven stay apart. */
const BLUES = ["#0b2545", "#2f80ed", "#0f8fb3", "#5b5fd6", "#7fb6f5", "#1d4f91", "#9ccbe0"];
const HEIGHT = 220;
const FRAME = { left: 34, right: 84, top: 8, bottom: 22 };
const LABEL_GAP = 12;

interface Props {
  game: Game;
  /** The network to play out with; null for the server's default. */
  model: string | null;
  /** The game is over, so the last position is its real result. */
  over: boolean;
}

interface Chances {
  key: string;
  /** Log index of each position; the log's length is the table now. */
  positions: number[];
  /** Per position received so far, each seat's chance of winning. */
  win: number[][];
  done: boolean;
}

/** Every seat's chance of winning at the start of each turn, as the network
 * sees it: a line per seat, you in the darkest blue. Pointing at (or arrowing
 * to) a turn lists every seat's chance there. */
export function Odds({ game, model, over }: Props) {
  // The pending hand is not part of the log, so it changes nothing here.
  const request: Game = { ...game, hand: null };
  const key = JSON.stringify([request.steps, request.players.map((p) => p.wonder), request.viewer, model, over]);
  const [chances, setChances] = useState<Chances | null>(null);
  const [error, setError] = useState<{ key: string; message: string } | null>(null);
  const [focus, setFocus] = useState<number | null>(null);
  const [width, setWidth] = useState(720);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const element = box.current;
    if (element === null) return;
    const observer = new ResizeObserver(([entry]) => entry && setWidth(Math.max(240, Math.round(entry.contentRect.width))));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let current: Chances | null = null;
    setFocus(null);
    api
      .odds(request, model, controller.signal, (event) => {
        if (event.type === "start") {
          current = { key, positions: event.positions, win: [], done: false };
        } else {
          if (current === null || event.index !== current.win.length) throw new Error("win chances arrived out of order");
          current = { ...current, win: [...current.win, event.win] };
        }
        setChances(current);
      })
      .then(() => current !== null && !controller.signal.aborted && setChances({ ...current, done: true }))
      .catch((e: unknown) => !controller.signal.aborted && setError({ key, message: e instanceof ApiError ? e.message : String(e) }));
    return () => controller.abort();
    // `key` stands for the log and the model.
  }, [key]);

  const shown = chances?.key === key ? chances : null;
  if (error?.key === key) return <p className="odds error small">{error.message}</p>;
  if (shown !== null && shown.positions.length === 0) return null;

  const players = game.players.length;
  const labels = stepLabels(game.steps, players);
  const count = shown?.positions.length ?? 0;
  const plotWidth = width - FRAME.left - FRAME.right;
  const x = (i: number) => FRAME.left + (count > 1 ? (i * plotWidth) / (count - 1) : plotWidth / 2);
  const y = (v: number) => FRAME.top + (1 - v) * (HEIGHT - FRAME.top - FRAME.bottom);
  const colour = new Map(seatsFrom(game.viewer, players).map((seat, rank) => [seat, BLUES[rank % BLUES.length]!]));
  const name = (position: number) => {
    if (position < game.steps.length) {
      const label = labels[position]!;
      return `age ${roman(label.age)}, turn ${label.turn}`;
    }
    return over ? "the end" : "now";
  };
  const ageOf = (position: number) => (position < game.steps.length ? labels[position]!.age : null);
  const ages = (shown?.positions ?? []).flatMap((position, i, all) => {
    const age = ageOf(position);
    if (age === null || (i > 0 && ageOf(all[i - 1]!) === age)) return [];
    return [{ i, age }];
  });
  const win = shown?.win ?? [];
  const last = win.length - 1;
  const at = focus !== null && focus <= last ? focus : last;
  // You are drawn last, on top.
  const order = [...game.players.keys()].sort((a, b) => Number(a === game.viewer) - Number(b === game.viewer));
  const ends = endLabels(order, last >= 0 ? win[last]! : [], y);

  function pick(clientX: number, element: SVGSVGElement) {
    if (count < 2 || last < 0) return;
    const local = clientX - element.getBoundingClientRect().left;
    setFocus(Math.max(0, Math.min(last, Math.round(((local - FRAME.left) * (count - 1)) / plotWidth))));
  }

  function step(event: React.KeyboardEvent) {
    if (last < 0) return;
    const move = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
    if (move === 0) return;
    event.preventDefault();
    setFocus(Math.max(0, Math.min(last, at + move)));
  }

  return (
    <section className="odds" aria-label="Every seat's chance of winning over the game, as the network sees it">
      <div className="odds-head">
        <h3>chance of winning</h3>
        <span className="small muted">
          {shown === null ? "playing the game out…" : shown.done ? "the network playing every seat out" : `playing out ${win.length} of ${count}…`}
        </span>
      </div>
      <div ref={box} className="odds-box">
        <svg
          width={width}
          height={HEIGHT}
          tabIndex={0}
          role="img"
          aria-label={`Win chances at ${name(shown?.positions[at] ?? 0)}: ${game.players.map((p, s) => `${p.name} ${percent(win[at]?.[s] ?? 0)}`).join(", ")}`}
          onPointerMove={(event) => pick(event.clientX, event.currentTarget)}
          onPointerLeave={() => setFocus(null)}
          onKeyDown={step}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line className="grid" x1={FRAME.left} x2={width - FRAME.right} y1={y(v)} y2={y(v)} />
              <text x={FRAME.left - 6} y={y(v) + 3} textAnchor="end">
                {v * 100}%
              </text>
            </g>
          ))}
          {ages.map(({ i, age }) => (
            <g key={age}>
              <line className="age" x1={x(i)} x2={x(i)} y1={FRAME.top} y2={y(0)} />
              <text x={x(i) + 3} y={y(0) + 14}>
                age {roman(age)}
              </text>
            </g>
          ))}
          {at >= 0 && <line className="guide" x1={x(at)} x2={x(at)} y1={FRAME.top} y2={y(0)} />}
          {order.map((seat) => (
            <path
              key={seat}
              className={seat === game.viewer ? "line you" : "line"}
              stroke={colour.get(seat)}
              d={win.map((row, i) => `${i === 0 ? "M" : "L"}${x(i)},${y(row[seat] ?? 0)}`).join("")}
            />
          ))}
          {at >= 0 &&
            order.map((seat) => <circle key={seat} cx={x(at)} cy={y(win[at]![seat] ?? 0)} r={seat === game.viewer ? 3.5 : 2.5} fill={colour.get(seat)} />)}
          {last >= 0 &&
            ends.map(({ seat, top }) => (
              <text key={seat} className={seat === game.viewer ? "end you" : "end"} x={x(last) + 8} y={top + 3}>
                {game.players[seat]?.name}
              </text>
            ))}
        </svg>
      </div>
      {at >= 0 && shown !== null && (
        <div className="odds-readout small">
          <span className="muted">{name(shown.positions[at]!)}</span>
          {[...game.players.keys()]
            .sort((a, b) => (win[at]![b] ?? 0) - (win[at]![a] ?? 0))
            .map((seat) => (
              <span key={seat} className={seat === game.viewer ? "you" : ""}>
                <i style={{ background: colour.get(seat) }} />
                {game.players[seat]?.name} {percent(win[at]![seat] ?? 0)}
              </span>
            ))}
        </div>
      )}
    </section>
  );
}

/** Where each seat's name goes at the right end of its line: at the line's
 * height, nudged apart so no two names overlap. */
function endLabels(seats: number[], chances: number[], y: (v: number) => number): { seat: number; top: number }[] {
  const placed = seats.map((seat) => ({ seat, top: y(chances[seat] ?? 0) })).sort((a, b) => a.top - b.top);
  for (let i = 1; i < placed.length; i++) placed[i]!.top = Math.max(placed[i]!.top, placed[i - 1]!.top + LABEL_GAP);
  // Names bunched at 0% would run off the bottom: push them back up from the axis.
  let floor = y(0);
  for (let i = placed.length - 1; i >= 0; i--) {
    placed[i]!.top = Math.min(placed[i]!.top, floor);
    floor = placed[i]!.top - LABEL_GAP;
  }
  return placed;
}
