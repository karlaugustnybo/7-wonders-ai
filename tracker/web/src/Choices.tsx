import { useEffect, useRef, useState, type KeyboardEvent } from "react";

interface Props<T> {
  options: T[];
  /** The option highlighted first. */
  initial: number;
  label: string;
  text: (option: T) => string;
  onPick: (option: T) => void;
  /** Leave the list for another answer. */
  onBack: () => void;
}

/** How a picked card or leader was played: a focused list that takes
 * ↑ ↓ and Enter, or a number. ⇧ Enter, Esc, ← or Backspace go back. */
export function Choices<T>({ options, initial, label, text, onPick, onBack }: Props<T>) {
  const [active, setActive] = useState(Math.min(Math.max(0, initial), options.length - 1));
  const list = useRef<HTMLUListElement>(null);

  useEffect(() => list.current?.focus(), []);

  function onKey(event: KeyboardEvent<HTMLUListElement>) {
    const digit = Number(event.key);
    if (event.key === "ArrowDown") setActive(Math.min(active + 1, options.length - 1));
    else if (event.key === "ArrowUp") setActive(Math.max(active - 1, 0));
    else if (event.key === "Enter" && event.shiftKey) onBack();
    else if (event.key === "Enter" || event.key === "ArrowRight") onPick(options[active]!);
    else if (digit >= 1 && digit <= options.length) onPick(options[digit - 1]!);
    else if (event.key === "Escape" || event.key === "Backspace" || event.key === "ArrowLeft") onBack();
    else return;
    event.preventDefault();
  }

  return (
    <>
      <ul className="choices" role="listbox" tabIndex={0} ref={list} onKeyDown={onKey} aria-label={label}>
        {options.map((option, i) => (
          <li
            key={`${i}-${text(option)}`}
            role="option"
            aria-selected={i === active}
            onMouseDown={(event) => {
              event.preventDefault();
              onPick(option);
            }}
          >
            <kbd>{i + 1}</kbd> {text(option)}
          </li>
        ))}
      </ul>
      <div className="hint">
        <kbd>↑</kbd> <kbd>↓</kbd> <kbd>Enter</kbd> or a number · <kbd>⇧ Enter</kbd> pick again
      </div>
    </>
  );
}
