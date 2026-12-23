import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api, ApiError, type Catalog, type Game, type LeaderOption, type LeaderPlay, type Step, type View } from "./api";
import { Choices } from "./Choices";
import { Combobox, type Item } from "./Combobox";
import { buildsStage, leaderById, leaderCostText, leaderPlayText, paymentText, seatsFrom, stageText } from "./game";

type Question = { kind: "draft_hand" } | { kind: "keep" } | { kind: "play"; seat: number } | { kind: "drawn" };

/** A leader picked for a seat, waiting for how it was played. */
interface Choosing {
  seat: number;
  leader: number | null;
  options: LeaderOption[];
}

interface Props {
  catalog: Catalog;
  /** The log before this entry. */
  game: Game;
  /** The table that log leads to: a draft, recruitment or leader power. */
  view: View;
  /** Editing a logged step, or a draft hand a followed table dealt: its answers start filled in. */
  initial?: Step;
  /** Records the step; resolves to an error message when no game fits it. */
  onCommit: (step: Step) => Promise<string | null>;
  onCancel?: () => void;
  /** The draft hand once it is complete, null while it is not. */
  onHand?: (hand: number[] | null) => void;
}

const WONDER_ITEM: Item = { key: "wonder", label: "wonder stage", colour: "face", hint: "face down", first: true };
const DISCARD_ITEM: Item = { key: "discard", label: "discard", colour: "face", hint: "face down, for 3 coins", first: true };

export function leaderItem(catalog: Catalog, id: number): Item {
  const leader = leaderById(catalog, id);
  return { key: String(id), label: leader.name, colour: "leader", hint: leaderCostText(leader) };
}

/** Enter one leader step the way a turn is entered: in the draft your hand
 * and the leader you kept; at a recruitment or leader power what each seat
 * did, going left from you, then the leaders you drew if you built Roma's stage. */
export function LeaderEntry({ catalog, game, view, initial, onCommit, onCancel, onHand }: Props) {
  const names = game.players.map((p) => p.name);
  const viewer = game.viewer;
  const questions = questionsFor(view, viewer, names.length);
  const handSize = view.leader_draft.length;

  const [hand, setHand] = useState<number[]>(initial?.type === "draft" ? initial.hand : []);
  const [keep, setKeep] = useState<number | null>(initial?.type === "draft" ? initial.keep : null);
  const [plays, setPlays] = useState<Record<number, LeaderPlay>>(() =>
    initial?.type === "recruit" || initial?.type === "leader_power" ? Object.fromEntries(initial.plays.map((p) => [p.seat, p])) : {},
  );
  const [drawn, setDrawn] = useState<number[]>(initial?.type === "recruit" ? (initial.drawn ?? []) : []);
  const [index, setIndex] = useState(0);
  const [choosing, setChoosing] = useState<Choosing | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const request = useRef(0);

  const question = questions[index];
  const handDone = hand.length === handSize;
  const item = (id: number) => leaderItem(catalog, id);
  // You draw leaders only when your play builds the stage that draws them.
  const draws = (nextPlays: Record<number, LeaderPlay>) => nextPlays[viewer]?.kind === "wonder";

  useEffect(() => {
    if (view.next === "draft") onHand?.(handDone ? hand : null);
  }, [view.next, handDone, hand, onHand]);

  function go(next: number) {
    setChoosing(null);
    setMessage(null);
    setIndex(Math.max(0, next));
  }

  async function commit(step: Step) {
    setBusy(true);
    const error = await onCommit(step);
    setBusy(false);
    if (error !== null) setMessage(error);
  }

  function commitPlays(nextPlays: Record<number, LeaderPlay>, nextDrawn: number[]) {
    const ordered = view.acting.map((seat) => nextPlays[seat]!);
    void commit(
      view.next === "recruit"
        ? { type: "recruit", hand: view.leader_hand, plays: ordered, drawn: draws(nextPlays) ? nextDrawn : [] }
        : { type: "leader_power", plays: ordered },
    );
  }

  function answer(seat: number, play: LeaderPlay) {
    const next = { ...plays, [seat]: play };
    setPlays(next);
    setChoosing(null);
    setMessage(null);
    const following = questions[index + 1];
    if (following !== undefined && (following.kind !== "drawn" || draws(next))) setIndex(index + 1);
    else commitPlays(next, drawn);
  }

  // What the seat could pick: the leaders it holds when we know them, its
  // recruited ones for Abu Simbel, or any leader (and face-down plays) otherwise.
  function itemsFor(seat: number): Item[] {
    const state = view.seats[seat];
    if (state?.leader_power === "entomb") return state.leaders.map(item);
    if (seat === viewer) return view.leader_hand.map(item);
    const faceUp = catalog.leaders.map((l) => item(l.id));
    return view.next === "recruit" ? [WONDER_ITEM, DISCARD_ITEM, ...faceUp] : faceUp;
  }

  async function pickLeader(seat: number, picked: Item) {
    if (picked.key === "discard") {
      answer(seat, { seat, kind: "discard", leader: null, left: 0, right: 0 });
      return;
    }
    const leader = picked.key === "wonder" ? null : Number(picked.key);
    const ticket = ++request.current;
    setBusy(true);
    setMessage(null);
    try {
      const all = await api.leaderOptions({ ...game, hand: null }, seat, leader);
      if (ticket !== request.current) return;
      const mine = seat === viewer;
      // Others play face up only to recruit or entomb; a face-down leader can only go to a stage here.
      const options = mine ? all : all.filter((o) => (leader === null ? buildsStage(o.kind) : o.kind === "recruit" || o.kind === "entomb"));
      if (options.length === 0) {
        setMessage(noOptionText(seat, leader));
      } else if (options.length === 1 && (!mine || view.next === "leader_power")) {
        answer(seat, fromOption(seat, leader, options[0]!));
      } else {
        setChoosing({ seat, leader, options });
      }
    } catch (error) {
      if (ticket === request.current) setMessage(error instanceof ApiError ? error.message : String(error));
    } finally {
      if (ticket === request.current) setBusy(false);
    }
  }

  function noOptionText(seat: number, leader: number | null): string {
    const who = names[seat];
    if (leader === null) return `${who} cannot build a wonder stage now.`;
    const name = leaderById(catalog, leader).name;
    if (view.seats[seat]?.leader_power === "entomb") return `${who} has not recruited ${name}.`;
    return `${who} cannot recruit ${name} now: it costs ${leaderCostText(leaderById(catalog, leader))}, or is taken.`;
  }

  // Keys the field leaves alone, as in a turn: ⇧ Enter, ⇧ Tab or ← on an
  // empty field go back; Enter or → on an empty field keep the answer.
  function fieldKey(event: KeyboardEvent<HTMLInputElement>, query: string) {
    const back = (event.key === "Enter" && event.shiftKey) || (event.key === "Tab" && event.shiftKey) || (query === "" && event.key === "ArrowLeft");
    if (back) {
      if (index > 0) {
        event.preventDefault();
        go(index - 1);
      }
      return;
    }
    if (query !== "" || question === undefined) return;
    const next = event.key === "Enter" || event.key === "ArrowRight";
    if (question.kind === "draft_hand" && event.key === "Backspace") {
      setHand(hand.slice(0, -1));
      event.preventDefault();
    } else if (question.kind === "draft_hand" && next && handDone) {
      event.preventDefault();
      go(index + 1);
    } else if (question.kind === "keep" && next && keep !== null && hand.includes(keep)) {
      event.preventDefault();
      void commit({ type: "draft", hand, keep });
    } else if (question.kind === "play" && (next || event.key === "Tab")) {
      const kept = plays[question.seat];
      if (kept) {
        event.preventDefault();
        answer(question.seat, kept);
      }
    }
  }

  if (question === undefined) return null;
  const seatName = (seat: number) => (seat === viewer ? "you" : names[seat]);
  const verb = (seat: number) => (view.seats[seat]?.leader_power === "entomb" ? "entomb" : view.next === "leader_power" ? "recruit" : "do with a leader");

  return (
    <div className="prompt" aria-busy={busy}>
      {question.kind === "draft_hand" && (
        <>
          <div className="q">
            Leaders you were passed <span className="muted">· {hand.length} of {handSize}</span>
          </div>
          <div className="chips hand-chips">
            {hand.map((id) => (
              <button key={id} type="button" className="chip leader chip-button" title="Remove" onClick={() => setHand(hand.filter((other) => other !== id))}>
                {leaderById(catalog, id).name}
              </button>
            ))}
          </div>
          <Combobox
            key={`draft-${index}`}
            className="big"
            label="Add a leader to your draft hand"
            placeholder={handDone ? "Enter to go on" : "type a leader"}
            items={catalog.leaders.filter((l) => !hand.includes(l.id)).map((l) => item(l.id))}
            autoFocus
            onPick={(picked) => {
              const next = [...hand, Number(picked.key)];
              setHand(next);
              if (next.length === handSize) go(index + 1);
            }}
            onKey={fieldKey}
          />
        </>
      )}

      {question.kind === "keep" && (
        <>
          <div className="q">Which leader did you keep?</div>
          <Combobox
            key={`keep-${index}`}
            className="big"
            label="The leader you kept"
            placeholder={keep !== null && hand.includes(keep) ? `${leaderById(catalog, keep).name} · Enter keeps it` : "pick from the hand"}
            items={hand.map(item)}
            showAll
            autoFocus
            onPick={(picked) => {
              setKeep(Number(picked.key));
              void commit({ type: "draft", hand, keep: Number(picked.key) });
            }}
            onKey={fieldKey}
          />
        </>
      )}

      {question.kind === "play" && (
        <>
          <div className="q">
            What did <b>{seatName(question.seat)}</b> {verb(question.seat)}?
          </div>
          {choosing === null ? (
            <Combobox
              key={`play-${index}`}
              className="big"
              label={`${names[question.seat]}'s leader`}
              placeholder={
                plays[question.seat]
                  ? `${leaderPlayText(catalog, plays[question.seat]!, names)} · Enter keeps it`
                  : question.seat === viewer || view.seats[question.seat]?.leader_power === "entomb"
                    ? "pick a leader"
                    : view.next === "recruit"
                      ? "type a leader, or w / d"
                      : "type a leader"
              }
              items={itemsFor(question.seat)}
              showAll={question.seat === viewer || view.seats[question.seat]?.leader_power === "entomb"}
              autoFocus
              onPick={(picked) => void pickLeader(question.seat, picked)}
              onKey={fieldKey}
            />
          ) : (
            <>
              <div className="picked">
                {choosing.leader === null ? "wonder stage" : <span className="chip leader">{leaderById(catalog, choosing.leader).name}</span>}
              </div>
              <Choices
                key={`${choosing.seat}-${choosing.leader}`}
                options={choosing.options}
                initial={choosing.options.findIndex((o) => o.kind === "recruit")}
                label="How the leader was played"
                text={(option) => optionText(option, choosing.seat, names)}
                onPick={(option) => answer(choosing.seat, fromOption(choosing.seat, choosing.leader, option))}
                onBack={() => setChoosing(null)}
              />
            </>
          )}
        </>
      )}

      {question.kind === "drawn" && (
        <DrawnQuestion
          key={`drawn-${index}`}
          catalog={catalog}
          drawn={drawn}
          count={view.seats[viewer]?.next_stage_draws ?? 0}
          onChange={setDrawn}
          onDone={(list) => commitPlays(plays, list)}
          onBack={() => go(index - 1)}
        />
      )}

      {message !== null && (
        <p className="error" role="alert">
          {message}
        </p>
      )}

      <div className="after">
        {index > 0 && (
          <button type="button" onClick={() => go(index - 1)}>
            back
          </button>
        )}
        {onCancel && (
          <button type="button" onClick={onCancel}>
            cancel
          </button>
        )}
        <span className="hint">
          <kbd>Enter</kbd> next · <kbd>⇧ Enter</kbd> back · <kbd>←</kbd> <kbd>→</kbd>
        </span>
      </div>

      <div className="answers">
        {questions.map((q, i) =>
          q.kind === "play" ? (
            <button key={q.seat} type="button" className={i === index ? "current" : plays[q.seat] ? "" : "muted"} onClick={() => go(i)}>
              {names[q.seat]}
              {plays[q.seat] && <span className="muted"> → </span>}
              {plays[q.seat] && leaderPlayText(catalog, plays[q.seat]!, names)}
            </button>
          ) : null,
        )}
      </div>
    </div>
  );
}

interface DrawnProps {
  catalog: Catalog;
  drawn: number[];
  /** How many leaders the stage draws. */
  count: number;
  onChange: (drawn: number[]) => void;
  /** Called with the full list once it is complete, or on Enter. */
  onDone: (drawn: number[]) => void;
  onBack: () => void;
}

/** The leaders you drew from the box when your wonder stage drew some (Roma, Night). */
export function DrawnQuestion({ catalog, drawn, count, onChange, onDone, onBack }: DrawnProps) {
  function onKey(event: KeyboardEvent<HTMLInputElement>, query: string) {
    const back = (event.key === "Enter" && event.shiftKey) || (event.key === "Tab" && event.shiftKey) || (query === "" && event.key === "ArrowLeft");
    if (back) {
      event.preventDefault();
      onBack();
    } else if (query !== "") {
      return;
    } else if (event.key === "Backspace") {
      event.preventDefault();
      onChange(drawn.slice(0, -1));
    } else if (event.key === "Enter" || event.key === "ArrowRight") {
      // The box can hold fewer leaders than the stage draws; the engine checks the count.
      event.preventDefault();
      onDone(drawn);
    }
  }

  return (
    <>
      <div className="q">
        Which leaders did you draw? <span className="muted">· {drawn.length} of {count}</span>
      </div>
      <div className="chips hand-chips">
        {drawn.map((id) => (
          <button key={id} type="button" className="chip leader chip-button" title="Remove" onClick={() => onChange(drawn.filter((other) => other !== id))}>
            {leaderById(catalog, id).name}
          </button>
        ))}
      </div>
      <Combobox
        className="big"
        label="Add a leader you drew"
        placeholder={drawn.length === count ? "Enter to go on" : "type a leader"}
        items={catalog.leaders.filter((l) => !drawn.includes(l.id)).map((l) => leaderItem(catalog, l.id))}
        autoFocus
        onPick={(picked) => {
          const next = [...drawn, Number(picked.key)];
          onChange(next);
          if (next.length === count) onDone(next);
        }}
        onKey={onKey}
      />
    </>
  );
}

/** What this step asks, in order: the draft hand and the kept leader; or
 * each acting seat from you going left, then the leaders you drew. */
function questionsFor(view: View, viewer: number, players: number): Question[] {
  if (view.next === "draft") return [{ kind: "draft_hand" }, { kind: "keep" }];
  const acting = new Set(view.acting);
  const plays: Question[] = seatsFrom(viewer, players)
    .filter((seat) => acting.has(seat))
    .map((seat) => ({ kind: "play", seat }));
  const drawing = view.next === "recruit" && acting.has(viewer) && (view.seats[viewer]?.next_stage_draws ?? 0) > 0;
  return drawing ? [...plays, { kind: "drawn" }] : plays;
}

function fromOption(seat: number, leader: number | null, { kind, left, right }: LeaderOption): LeaderPlay {
  return { seat, leader, kind, left, right };
}

function optionText(option: LeaderOption, seat: number, names: string[]): string {
  switch (option.kind) {
    case "recruit":
      return "recruit";
    case "entomb":
      return "entomb";
    case "discard":
      return "discard for 3 coins";
    case "wonder":
    case "wonder_second":
    case "wonder_join":
    case "wonder_second_join":
      return `${stageText(option)} · ${paymentText({ kind: "wonder", left: option.left, right: option.right, free: "paid" }, seat, names)}`;
  }
}
