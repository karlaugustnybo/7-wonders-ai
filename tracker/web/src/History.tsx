import { useState } from "react";
import { api, ApiError, type Catalog, type Game, type Step, type TrackError, type View } from "./api";
import { Entry } from "./Entry";
import { cardById, leaderById, leaderPlayText, pickText, playText, roman, stepLabels, stepName } from "./game";
import { LeaderEntry } from "./LeaderEntry";

interface Props {
  catalog: Catalog;
  game: Game;
  /** The first step no game fits, if any. */
  error: TrackError | null;
  onSteps: (steps: Step[]) => void;
}

/** Every logged step, editable. An edit replaces one step; the server
 * replays the whole log, so a later step that no longer fits is flagged. */
export function History({ catalog, game, error, onSteps }: Props) {
  const names = game.players.map((p) => p.name);
  const labels = stepLabels(game.steps, names.length);
  const [editing, setEditing] = useState<{ index: number; view: View } | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  async function edit(index: number) {
    setMessage(null);
    try {
      const reply = await api.state({ ...game, steps: game.steps.slice(0, index), hand: null });
      if (reply.view === undefined || reply.error !== undefined) {
        setMessage(`Fix the earlier error first: ${reply.error?.message ?? "the table is unknown"}`);
        return;
      }
      setEditing({ index, view: reply.view });
    } catch (e) {
      setMessage(e instanceof ApiError ? e.message : String(e));
    }
  }

  // Accept an edit unless the edited step itself no longer fits; later steps
  // that break are flagged in the list for fixing in turn.
  async function save(index: number, step: Step): Promise<string | null> {
    const steps = game.steps.map((s, i) => (i === index ? step : s));
    try {
      const reply = await api.state({ ...game, steps, hand: null });
      if (reply.error !== undefined && reply.error.step !== null && reply.error.step <= index) return reply.error.message;
    } catch (e) {
      return e instanceof ApiError ? e.message : String(e);
    }
    onSteps(steps);
    setEditing(null);
    return null;
  }

  function remove(index: number) {
    // Undo only drops the newest step, so a deleted middle step is gone for good.
    if (!window.confirm("Delete this step? Later steps may stop fitting.")) return;
    onSteps(game.steps.filter((_, i) => i !== index));
    setEditing(null);
  }

  if (game.steps.length === 0) return <p className="muted">Nothing logged yet. Turns you enter on the play tab show up here.</p>;

  return (
    <div className="history">
      {message !== null && <p className="error">{message}</p>}
      <ol>
        {game.steps.map((step, index) => {
          const label = labels[index]!;
          const broken = error?.step === index;
          const newAge = index === 0 || labels[index - 1]!.age !== label.age;
          return (
            <li key={index} className={broken ? "broken" : ""}>
              {newAge && <h3 className="age">Age {roman(label.age)}</h3>}
              {editing?.index === index ? (
                step.type === "turn" || step.type === "discard_build" || step.type === "choose" ? (
                  <Entry
                    catalog={catalog}
                    game={{ ...game, steps: game.steps.slice(0, index), hand: null }}
                    view={editing.view}
                    initial={step}
                    onCommit={(next) => save(index, next)}
                    onCancel={() => setEditing(null)}
                  />
                ) : (
                  <LeaderEntry
                    catalog={catalog}
                    game={{ ...game, steps: game.steps.slice(0, index), hand: null }}
                    view={editing.view}
                    initial={step}
                    onCommit={(next) => save(index, next)}
                    onCancel={() => setEditing(null)}
                  />
                )
              ) : (
                <div className="history-row">
                  <span className="when small">{stepName(step, label.turn)}</span>
                  <div className="what">
                    <StepDetail catalog={catalog} game={game} step={step} names={names} />
                    {broken && <p className="error">{error?.message}</p>}
                  </div>
                  <span className="row-actions">
                    {/* An Edifice's choice comes from a followed table only: it has no entry form. */}
                    {step.type !== "choose" && (
                      <button type="button" onClick={() => void edit(index)}>
                        edit
                      </button>
                    )}
                    <button type="button" onClick={() => remove(index)} aria-label={`Delete step ${index + 1}`}>
                      delete
                    </button>
                  </span>
                </div>
              )}
            </li>
          );
        })}
      </ol>
      {error !== null && error.step === game.steps.length && <p className="error">The hand you are entering now: {error.message}</p>}
    </div>
  );
}

/** What a logged step says: your hand and each seat's play, or a draft pick. */
function StepDetail({ catalog, game, step, names }: { catalog: Catalog; game: Game; step: Step; names: string[] }) {
  const leaderChips = (label: string, ids: number[]) => (
    <div className="chips">
      <span className="small muted">{label}</span>
      {ids.map((id) => (
        <span key={id} className="chip leader">
          {leaderById(catalog, id).name}
        </span>
      ))}
    </div>
  );
  switch (step.type) {
    case "turn":
      return (
        <>
          {step.hand !== null && (
            <div className="chips">
              <span className="small muted">hand</span>
              {step.hand.map((id, i) => (
                <span key={`${id}-${i}`} className={`chip ${cardById(catalog, id).colour}`}>
                  {cardById(catalog, id).name}
                </span>
              ))}
            </div>
          )}
          <div className="plays">
            {step.plays.map((play) => (
              <span key={play.seat}>
                {names[play.seat]} <span className="muted">→</span> {playText(catalog, play, names)}
              </span>
            ))}
          </div>
          {(step.drawn ?? []).length > 0 && leaderChips("drew", step.drawn ?? [])}
        </>
      );
    case "discard_build":
      return (
        <div className="plays">
          <span>
            {names[step.seat]} <span className="muted">→</span> {step.card === null ? "took nothing from the pile" : cardById(catalog, step.card).name}
          </span>
        </div>
      );
    case "draft":
      return (
        <>
          {leaderChips("passed", step.hand)}
          <div className="plays">
            <span>
              kept <span className="muted">→</span> {step.keep === null ? "not shown" : leaderById(catalog, step.keep).name}
            </span>
          </div>
        </>
      );
    case "choose":
      return (
        <div className="plays">
          {step.picks.map((pick) => (
            <span key={pick.seat}>
              {names[pick.seat]} <span className="muted">→</span> {pickText(catalog, game, pick)}
            </span>
          ))}
        </div>
      );
    case "recruit":
    case "leader_power":
      return (
        <>
          <div className="plays">
            {step.plays.map((play) => (
              <span key={play.seat}>
                {names[play.seat]} <span className="muted">→</span> {leaderPlayText(catalog, play, names)}
              </span>
            ))}
          </div>
          {step.type === "recruit" && (step.drawn ?? []).length > 0 && leaderChips("drew", step.drawn ?? [])}
        </>
      );
  }
}
