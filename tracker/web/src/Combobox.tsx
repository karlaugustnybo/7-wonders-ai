import { useId, useState, type KeyboardEvent, type Ref } from "react";

export interface Item {
  key: string;
  label: string;
  /** Card colour for the chip; "face" draws an empty square (face down). */
  colour?: string;
  /** Muted text after the label, e.g. the age. */
  hint?: string;
  /** Picked ahead of equally good matches, e.g. "wonder stage" for "w". */
  first?: boolean;
  /** Another spelling that also matches, e.g. "Ephesus" for Ephesos. */
  alias?: string;
}

const MATCHES_MAX = 8;

/** Prefix first, then word starts ("tra" → East Trading Post), initials
 * ("etp"), then anywhere; -1 when the name does not match. */
function rank(query: string, label: string): number {
  // Separators count as one space, so "gizah d" finds "Gizah · day".
  const q = query.toLowerCase().replace(/[\s·]+/g, " ");
  const name = label.toLowerCase().replace(/[\s·]+/g, " ");
  const words = name.split(" ");
  if (name.startsWith(q)) return 0;
  if (words.some((word) => word.startsWith(q))) return 1;
  if (words.map((word) => word[0]).join("").startsWith(q)) return 2;
  if (name.includes(q)) return 3;
  return -1;
}

/** The better of the label's and the alias's rank. */
function bestRank(query: string, item: Item): number {
  const ranks = [rank(query, item.label), item.alias === undefined ? -1 : rank(query, item.alias)].filter((r) => r >= 0);
  return ranks.length === 0 ? -1 : Math.min(...ranks);
}

export function matches(items: Item[], query: string, showAll: boolean): Item[] {
  const q = query.trim();
  if (q === "") return showAll ? items.slice(0, MATCHES_MAX * 2) : [];
  return items
    .map((item) => ({ item, rank: bestRank(q, item) }))
    .filter((m) => m.rank >= 0)
    .sort((a, b) => a.rank - b.rank || Number(b.item.first ?? false) - Number(a.item.first ?? false) || a.item.label.localeCompare(b.item.label))
    .slice(0, MATCHES_MAX)
    .map((m) => m.item);
}

interface Props {
  items: Item[];
  onPick: (item: Item) => void;
  label: string;
  placeholder?: string;
  /** The text shown when not editing, e.g. the current wonder. */
  value?: string;
  /** List every item while the field is empty, for short lists like a hand. */
  showAll?: boolean;
  className?: string;
  autoFocus?: boolean;
  inputRef?: Ref<HTMLInputElement>;
  /** Keys the list does not use: Shift+Enter, Shift+Tab, and Enter, arrows or Backspace with nothing typed. */
  onKey?: (event: KeyboardEvent<HTMLInputElement>, query: string) => void;
}

/** A text field that completes from `items`: Tab or Enter takes the
 * highlighted match, arrows move, Escape closes. */
export function Combobox({ items, onPick, label, placeholder, value, showAll = false, className = "", autoFocus, inputRef, onKey }: Props) {
  const id = useId();
  const [query, setQuery] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  // With nothing typed, no item is highlighted until an arrow key moves to
  // one, so Enter on an empty field reaches `onKey` (follow the advice).
  const [navigated, setNavigated] = useState(false);
  const found = open ? matches(items, query ?? "", showAll) : [];
  const expanded = found.length > 0;
  const typed = (query ?? "").trim() !== "";
  const highlighted = expanded && (typed || navigated) ? Math.min(active, found.length - 1) : -1;

  function pick(item: Item) {
    setQuery(null);
    setActive(0);
    setNavigated(false);
    onPick(item);
  }

  // Tab or Enter takes the highlighted match; Shift+Tab never does.
  function accepts(event: KeyboardEvent<HTMLInputElement>): boolean {
    if (event.shiftKey) return false;
    return event.key === "Enter" || event.key === "Tab";
  }

  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (expanded && event.key === "ArrowDown") {
      setActive(highlighted < 0 ? 0 : Math.min(highlighted + 1, found.length - 1));
      setNavigated(true);
      event.preventDefault();
    } else if (expanded && event.key === "ArrowUp") {
      setActive(Math.max(highlighted - 1, 0));
      setNavigated(true);
      event.preventDefault();
    } else if (highlighted >= 0 && accepts(event)) {
      event.preventDefault();
      pick(found[highlighted]!);
    } else if (event.key === "Escape") {
      setOpen(false);
    } else {
      onKey?.(event, query ?? "");
    }
  }

  return (
    <div className={`combo ${className}`}>
      <input
        ref={inputRef}
        role="combobox"
        aria-label={label}
        aria-expanded={expanded}
        aria-controls={id}
        aria-activedescendant={highlighted >= 0 ? `${id}-${highlighted}` : undefined}
        autoComplete="off"
        spellCheck={false}
        autoFocus={autoFocus}
        placeholder={placeholder}
        value={query ?? value ?? ""}
        onChange={(event) => {
          setQuery(event.target.value);
          setActive(0);
          setNavigated(false);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => {
          setOpen(false);
          setQuery(null);
          setNavigated(false);
        }}
        onKeyDown={keyDown}
      />
      {expanded && (
        <ul id={id} role="listbox">
          {found.map((item, index) => (
            <li
              key={item.key}
              id={`${id}-${index}`}
              role="option"
              aria-selected={index === highlighted}
              onMouseDown={(event) => {
                event.preventDefault();
                pick(item);
              }}
            >
              <span className={item.colour === undefined ? undefined : `chip ${item.colour}`}>{item.label}</span>
              {item.hint !== undefined ? <span className="small muted">{item.hint}</span> : index === highlighted && <span className="small muted">tab</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
