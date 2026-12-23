import { useEffect, useState } from "react";
import { api, ApiError, type Catalog, type Game, type Kind, type PlayRating, type Review as ReviewReply } from "./api";
import { buildsStage, cardById, joinsEdifice } from "./game";
import { percent } from "./Advice";

/** Below this share of the network's favourite, a play reads as a slip. */
const SLIP = 0.25;

interface Props {
  catalog: Catalog;
  game: Game;
}

/** The other seats' plays on the last turn, through the network's eyes: a
 * square as large as the play's share of the move it liked best, and the
 * move it would have made instead. Others' hands are the tracker's guess,
 * so this is a read on the table, not a verdict. */
export function Review({ catalog, game }: Props) {
  // The viewer's pending hand does not change the last turn, so it asks nothing new.
  const request: Game = { ...game, hand: null };
  const key = JSON.stringify(request);
  const [reply, setReply] = useState<{ key: string; review: ReviewReply } | null>(null);
  const [error, setError] = useState<{ key: string; message: string } | null>(null);

  useEffect(() => {
    let live = true;
    api
      .review(request)
      .then((review) => live && setReply({ key, review }))
      .catch((e: unknown) => live && setError({ key, message: e instanceof ApiError ? e.message : String(e) }));
    return () => {
      live = false;
    };
    // `key` stands for the log.
  }, [key]);

  const names = game.players.map((p) => p.name);
  const review = reply?.key === key ? reply.review : null;
  if (error?.key === key) return <p className="review error small">{error.message}</p>;
  if (review === null) return <p className="review hint">Reading the last turn…</p>;
  if (review.step === null || review.seats.length === 0) return null;
  return (
    <section className="review" aria-label="The other seats' last plays, as the network rates them">
      <div className="small muted">last turn, through the AI's eyes</div>
      {review.seats.map((rating) => (
        <div key={rating.seat} className={`review-row ${rating.rating < SLIP ? "slip" : ""}`} title={`${percent(rating.probability)} of the network's weight · its ${ordinal(rating.place)} choice of ${rating.count}`}>
          <span className="who">{names[rating.seat]}</span>
          <PlayChip catalog={catalog} kind={rating.kind} card={rating.card} />
          <span className="square" aria-hidden="true">
            <i style={{ "--s": Math.sqrt(rating.rating) } as React.CSSProperties} />
          </span>
          <span className="n">{percent(rating.rating)}</span>
          <span className="instead small muted">{rating.place === 1 ? "its pick" : `would have: ${bestText(catalog, rating.best)}`}</span>
        </div>
      ))}
    </section>
  );
}

function PlayChip({ catalog, kind, card }: { catalog: Catalog; kind: Kind; card: number | null }) {
  if (card === null) return <span className="chip face">{buildsStage(kind) ? (joinsEdifice(kind) ? "wonder stage, joined" : "wonder stage") : "discard"}</span>;
  const found = cardById(catalog, card);
  const verb = kind === "build" ? "" : joinsEdifice(kind) ? "stage, joined, with " : buildsStage(kind) ? "stage with " : "discard ";
  return (
    <span className={`chip ${found.colour}`}>
      {verb}
      {found.name}
    </span>
  );
}

function bestText(catalog: Catalog, best: PlayRating["best"]): string {
  const name = cardById(catalog, best.card).name;
  if (best.kind === "discard") return `discard ${name}`;
  if (joinsEdifice(best.kind)) return `wonder stage, joined, with ${name}`;
  return buildsStage(best.kind) ? `wonder stage with ${name}` : name;
}

function ordinal(n: number): string {
  const tail = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${tail}`;
}
