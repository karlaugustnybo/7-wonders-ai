import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api, ApiError, type Catalog, type Game, type Play, type PlayOption, type Step, type View } from "./api";
import { Choices } from "./Choices";
import { Combobox, type Item } from "./Combobox";
import { buildsStage, cardById, paymentText, playText, seatsFrom, stageText } from "./game";
import { DrawnQuestion } from "./LeaderEntry";

type Question = { kind: "hand" } | { kind: "play"; seat: number } | { kind: "discard_build"; seat: number } | { kind: "drawn" };

/** A card picked for a seat, waiting for how it was played and paid. */
interface Choosing {
  seat: number;
  card: number | null;
  options: PlayOption[];
}

interface Props {
  catalog: Catalog;
  /** The log before this entry; its `hand` is ignored. */
  game: Game;
  /** The table that log leads to. */
  view: View;
  /** Editing a logged step: its answers start filled in. */
  initial?: Step;
  /** The advised play for the viewer; Enter on an empty field takes it. */
  suggested?: Play | null;
  /** The advice once final, when it should be played without asking: it
   * answers your play the first time that question comes up. */
  autoplay?: Play | null;
  /** Called whenever the viewer's hand is complete (or no longer is). */
  onHand?: (hand: number[] | null) => void;
  /** Records the step; resolves to an error message when no game fits it. */
  onCommit: (step: Step) => Promise<string | null>;
  onCancel?: () => void;
}

const WONDER_ITEM: Item = { key: "wonder", label: "wonder stage", colour: "face", hint: "face down", first: true };
const DISCARD_ITEM: Item = { key: "discard", label: "discard", colour: "face", hint: "face down", first: true };

/** Enter one step of the game, one question at a time: your hand, then what
 * each seat played, going left from you. */
export function Entry({ catalog, game, view, initial, suggested, autoplay, onHand, onCommit, onCancel }: Props) {
  const names = game.players.map((p) => p.name);
  const viewer = game.viewer;
  const questions = questionsFor(view, viewer, names.length, game.leaders === true);
  const handSize = view.seats[viewer]?.hand_size ?? 0;

  const [hand, setHand] = useState<number[]>(initial?.type === "turn" ? (initial.hand ?? []) : []);
  const [plays, setPlays] = useState<Record<number, Play>>(() =>
    initial?.type === "turn" ? Object.fromEntries(initial.plays.map((p) => [p.seat, p])) : {},
  );
  const [built, setBuilt] = useState<number | null>(initial?.type === "discard_build" ? initial.card : null);
  const [drawn, setDrawn] = useState<number[]>(initial?.type === "turn" ? (initial.drawn ?? []) : []);
  const [index, setIndex] = useState(0);
  const [choosing, setChoosing] = useState<Choosing | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const request = useRef(0);
  const autoplayed = useRef(false);

  const question = questions[index];
  const handDone = hand.length === handSize;
  const asksHand = questions.some((q) => q.kind === "hand");

  useEffect(() => {
    if (asksHand) onHand?.(handDone ? hand : null);
  }, [asksHand, handDone, hand, onHand]);

  // Once per entry: going back to your play afterwards lets you change it.
  useEffect(() => {
    if (autoplay == null || autoplayed.current) return;
    if (question?.kind !== "play" || question.seat !== viewer || plays[viewer] !== undefined || choosing !== null) return;
    autoplayed.current = true;
    answer(viewer, autoplay);
  });

  const ageCards = catalog.cards.filter((c) => c.age === view.age);
  const cardItem = (id: number): Item => {
    const card = cardById(catalog, id);
    return { key: String(id), label: card.name, colour: card.colour };
  };

  function go(next: number) {
    setChoosing(null);
    setMessage(null);
    setIndex(Math.max(0, next));
  }

  // You draw leaders only when your play builds the stage that draws them.
  const draws = (nextPlays: Record<number, Play>) => nextPlays[viewer]?.kind === "wonder";

  async function commit(nextPlays: Record<number, Play>, nextBuilt: number | null, nextDrawn: number[]) {
    const step: Step =
      view.next === "discard_build"
        ? { type: "discard_build", seat: view.acting[0] ?? 0, card: nextBuilt ?? 0 }
        : {
            type: "turn",
            hand: asksHand ? hand : null,
            plays: view.acting.map((seat) => nextPlays[seat]!),
            drawn: draws(nextPlays) ? nextDrawn : [],
          };
    setBusy(true);
    const error = await onCommit(step);
    setBusy(false);
    if (error !== null) setMessage(error);
  }

  function answer(seat: number, play: Play) {
    const next = { ...plays, [seat]: play };
    setPlays(next);
    setChoosing(null);
    setMessage(null);
    const following = questions[index + 1];
    const asksDrawn = following?.kind === "drawn" && draws(next);
    if (following !== undefined && (following.kind !== "drawn" || asksDrawn)) setIndex(index + 1);
    else void commit(next, built, drawn);
  }

  // The engine lists how the seat could play the card now; one way needs no question.
  async function pickCard(seat: number, item: Item) {
    if (item.key === "discard") {
      answer(seat, { seat, kind: "discard", card: null, left: 0, right: 0, olympia: false });
      return;
    }
    const card = item.key === "wonder" ? null : Number(item.key);
    const ticket = ++request.current;
    setBusy(true);
    setMessage(null);
    try {
      const all = await api.options({ ...game, hand: asksHand ? hand : null }, seat, card);
      if (ticket !== request.current) return;
      const mine = seat === viewer;
      const options = mine ? all : all.filter((o) => card === null ? buildsStage(o.kind) : o.kind === "build");
      if (options.length === 0) {
        setMessage(
          card === null
            ? `${names[seat]} cannot build a wonder stage now.`
            : `${names[seat]} cannot build ${item.label} now: it is too expensive, or already built.`,
        );
      } else if (options.length === 1 && !mine) {
        answer(seat, fromOption(seat, card, options[0]!));
      } else {
        setChoosing({ seat, card, options });
      }
    } catch (error) {
      if (ticket === request.current) setMessage(error instanceof ApiError ? error.message : String(error));
    } finally {
      if (ticket === request.current) setBusy(false);
    }
  }

  // Keys the card field leaves alone. Shift+Enter goes back from anywhere;
  // on an empty field Enter or → goes on (keeping the answer, taking the
  // advice) and ← goes back, so the arrows still move the caret in a word.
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
    if (question.kind === "hand" && event.key === "Backspace") {
      setHand(hand.slice(0, -1));
      event.preventDefault();
    } else if (question.kind === "hand" && next && handDone) {
      event.preventDefault();
      go(index + 1);
    } else if (question.kind === "play" && (next || event.key === "Tab")) {
      const kept = plays[question.seat] ?? (question.seat === viewer ? suggested : null);
      if (kept) {
        event.preventDefault();
        answer(question.seat, kept);
      }
    } else if (question.kind === "discard_build" && next) {
      const card = built ?? (question.seat === viewer ? (suggested?.card ?? null) : null);
      if (card !== null) {
        event.preventDefault();
        void commit(plays, card, drawn);
      }
    }
  }

  if (question === undefined) return null;
  const seatName = (seat: number) => (seat === viewer ? "you" : names[seat]);

  return (
    <div className="prompt" aria-busy={busy}>
      {question.kind === "hand" && (
        <>
          <div className="q">
            Your hand <span className="muted">· {hand.length} of {handSize}</span>
          </div>
          <div className="chips hand-chips">
            {hand.map((id, i) => (
              <button key={`${id}-${i}`} type="button" className={`chip ${cardById(catalog, id).colour} chip-button`} title="Remove" onClick={() => setHand(hand.filter((_, j) => j !== i))}>
                {cardById(catalog, id).name}
              </button>
            ))}
          </div>
          <Combobox
            key={`hand-${index}`}
            className="big"
            label="Add a card to your hand"
            placeholder={handDone ? "Enter to go on" : "type a card"}
            items={ageCards.map((c) => cardItem(c.id))}
            autoFocus
            onPick={(item) => {
              const next = [...hand, Number(item.key)];
              setHand(next);
              if (next.length === handSize) go(index + 1);
            }}
            onKey={fieldKey}
          />
        </>
      )}

      {question.kind === "play" && (
        <>
          <div className="q">
            What did <b>{seatName(question.seat)}</b> play?
          </div>
          {choosing === null ? (
            <Combobox
              key={`play-${index}`}
              className="big"
              label={`${names[question.seat]}'s card`}
              placeholder={placeholderFor(catalog, plays[question.seat], question.seat === viewer ? suggested : null, names, question.seat === viewer)}
              items={question.seat === viewer ? hand.map(cardItem) : [WONDER_ITEM, DISCARD_ITEM, ...ageCards.map((c) => cardItem(c.id))]}
              showAll={question.seat === viewer}
              autoFocus
              onPick={(item) => void pickCard(question.seat, item)}
              onKey={fieldKey}
            />
          ) : (
            <>
              <div className="picked">
                {choosing.card === null ? "wonder stage" : <span className={`chip ${cardById(catalog, choosing.card).colour}`}>{cardById(catalog, choosing.card).name}</span>}
              </div>
              <Choices
                key={`${choosing.seat}-${choosing.card}`}
                options={choosing.options}
                initial={choosing.options.findIndex((o) => o.kind === "build")}
                label="How it was played"
                text={(option) => optionText(option, choosing.seat, names)}
                onPick={(option) => answer(choosing.seat, fromOption(choosing.seat, choosing.card, option))}
                onBack={() => setChoosing(null)}
              />
            </>
          )}
        </>
      )}

      {question.kind === "discard_build" && (
        <>
          <div className="q">
            What did <b>{seatName(question.seat)}</b> build from the discard pile?
          </div>
          <Combobox
            key={`discard-build-${index}`}
            className="big"
            label="Card built from the discard pile"
            placeholder={discardPlaceholder(catalog, built, question.seat === viewer ? suggested : null)}
            items={catalog.cards.filter((c) => c.age <= view.age).map((c) => ({ ...cardItem(c.id), hint: `age ${c.age}` }))}
            autoFocus
            onPick={(item) => {
              setBuilt(Number(item.key));
              void commit(plays, Number(item.key), drawn);
            }}
            onKey={fieldKey}
          />
        </>
      )}

      {question.kind === "drawn" && (
        <DrawnQuestion
          key={`drawn-${index}`}
          catalog={catalog}
          drawn={drawn}
          count={view.seats[viewer]?.next_stage_draws ?? 0}
          onChange={setDrawn}
          onDone={(list) => void commit(plays, built, list)}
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
          <kbd>Enter</kbd> next · <kbd>⇧ Enter</kbd> back · <kbd>←</kbd> <kbd>→</kbd>{question.kind === "play" && question.seat !== viewer ? " · w wonder stage · d discard" : ""}
        </span>
      </div>

      <div className="answers">
        {questions.map((q, i) =>
          q.kind === "play" ? (
            <button key={q.seat} type="button" className={i === index ? "current" : plays[q.seat] ? "" : "muted"} onClick={() => go(i)}>
              {names[q.seat]}
              {plays[q.seat] && <span className="muted"> → </span>}
              {plays[q.seat] && playText(catalog, plays[q.seat]!, names)}
            </button>
          ) : null,
        )}
      </div>
    </div>
  );
}

/** What this step asks, in order: your hand when you act on a turn, then
 * each acting seat from you going left, then the leaders you drew if your
 * next wonder stage draws some; or the one discard build. */
function questionsFor(view: View, viewer: number, players: number, leaders: boolean): Question[] {
  if (view.next === "discard_build") {
    return view.acting.map((seat) => ({ kind: "discard_build", seat }));
  }
  if (view.next !== "turn") return [];
  const acting = new Set(view.acting);
  const plays: Question[] = seatsFrom(viewer, players)
    .filter((seat) => acting.has(seat))
    .map((seat) => ({ kind: "play", seat }));
  if (!acting.has(viewer)) return plays;
  const drawing = leaders && (view.seats[viewer]?.next_stage_draws ?? 0) > 0;
  return [{ kind: "hand" }, ...plays, ...(drawing ? [{ kind: "drawn" } as const] : [])];
}

function fromOption(seat: number, card: number | null, option: PlayOption): Play {
  return { seat, kind: option.kind, card, left: option.left, right: option.right, olympia: option.free === "wonder" };
}

function optionText(option: PlayOption, seat: number, names: string[]): string {
  const what = option.kind === "build" ? "build" : buildsStage(option.kind) ? stageText(option) : "discard";
  return option.kind === "discard" ? "discard for 3 coins" : `${what} · ${paymentText(option, seat, names)}`;
}

function placeholderFor(catalog: Catalog, kept: Play | undefined, suggested: Play | null | undefined, names: string[], mine: boolean): string {
  if (kept) return `${playText(catalog, kept, names)} · Enter keeps it`;
  if (suggested) return `${playText(catalog, suggested, names)} · Enter follows the advice`;
  return mine ? "pick from your hand" : "type a card, or w / d";
}

function discardPlaceholder(catalog: Catalog, built: number | null, suggested: Play | null | undefined): string {
  if (built !== null) return `${cardById(catalog, built).name} · Enter keeps it`;
  if (suggested?.card != null) return `${cardById(catalog, suggested.card).name} · Enter follows the advice`;
  return "type a card";
}
