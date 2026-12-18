import { useId, useRef, useState, type ReactNode } from "react";
import type { CardEffect, CatalogCard } from "./api";

// Card symbols redrawn flat after the printed ones: raw materials on discs,
// goods on octagons, coins, laurels, shields and the three science symbols.
// Each icon is a 32 × 32 viewBox drawn at `size` pixels.

const SIZE = 28;
const TIP_WIDTH_PX = 232;
const RAW = ["wood", "stone", "clay", "ore"];
const MANUFACTURED = ["glass", "loom", "papyrus"];

/** Laurel colour per card colour: points read in the colour of their card. */
const LAUREL: Record<string, string> = {
  blue: "#3d6fb6",
  yellow: "#c99a1e",
  purple: "#7a52a8",
  red: "#b8443a",
  green: "#4f8a4f",
  brown: "#8a5a3b",
  grey: "#8b8b8b",
};

const CARD_FILL: Record<string, string> = {
  brown: "#8a5a3b",
  grey: "#9b9b9b",
  blue: "#3d6fb6",
  yellow: "#d6ae2e",
  red: "#b8443a",
  green: "#4f8a4f",
  purple: "#7a52a8",
  black: "#2b2b2b",
  any: "#c9c9c9",
};

function Svg({ size = SIZE, label, children }: { size?: number; label?: string; children: ReactNode }) {
  return (
    <svg viewBox="0 0 32 32" width={size} height={size} role={label ? "img" : undefined} aria-label={label} aria-hidden={label ? undefined : true}>
      {children}
    </svg>
  );
}

const OCTAGON = Array.from({ length: 8 }, (_, i) => {
  const angle = ((22.5 + 45 * i) * Math.PI) / 180;
  return `${(16 + 15 * Math.cos(angle)).toFixed(2)},${(16 + 15 * Math.sin(angle)).toFixed(2)}`;
}).join(" ");

const GEAR = Array.from({ length: 32 }, (_, i) => {
  // Eight teeth: each a plateau at radius 12 then a valley at 8.5.
  const radius = i % 4 < 2 ? 12 : 8.6;
  const angle = ((i * 360) / 32 + 5.6) * (Math.PI / 180);
  return `${(16 + radius * Math.cos(angle)).toFixed(2)},${(16 + radius * Math.sin(angle)).toFixed(2)}`;
}).join(" ");

const RESOURCE: Record<string, ReactNode> = {
  wood: (
    <>
      <circle cx="16" cy="16" r="14.5" fill="#4f8a3a" stroke="#a9874a" strokeWidth="2" />
      {[
        [11, 20.5],
        [21, 20.5],
        [16, 11.5],
      ].map(([x, y]) => (
        <g key={`${x}-${y}`}>
          <circle cx={x} cy={y} r="5" fill="#e8c890" stroke="#5e3b1e" strokeWidth="1.4" />
          <circle cx={x} cy={y} r="2.2" fill="none" stroke="#b48a52" strokeWidth="1" />
        </g>
      ))}
    </>
  ),
  stone: (
    <>
      <circle cx="16" cy="16" r="14.5" fill="#8f979c" stroke="#a9874a" strokeWidth="2" />
      <g stroke="#4f565a" strokeWidth="1.2" strokeLinejoin="round">
        <polygon points="7,14 11,10 26,10 22,14" fill="#f1f3f4" />
        <polygon points="22,14 26,10 26,19 22,23" fill="#b7bdc1" />
        <rect x="7" y="14" width="15" height="9" fill="#d9dde0" />
      </g>
    </>
  ),
  clay: (
    <>
      <circle cx="16" cy="16" r="14.5" fill="#d2622c" stroke="#a9874a" strokeWidth="2" />
      <g fill="#a3361d" stroke="#f4b48c" strokeWidth="1.2" strokeLinejoin="round">
        <rect x="5.5" y="16" width="10.5" height="6" />
        <rect x="16" y="16" width="10.5" height="6" />
        <rect x="10.75" y="10" width="10.5" height="6" />
      </g>
    </>
  ),
  ore: (
    <>
      <circle cx="16" cy="16" r="14.5" fill="#38383b" stroke="#a9874a" strokeWidth="2" />
      <polygon points="7.5,21 10,13 16,9.5 23.5,12.5 25,20 18,24" fill="#76767c" stroke="#1f1f21" strokeWidth="1.2" strokeLinejoin="round" />
      <polygon points="10,13 16,9.5 16.5,17" fill="#a2a2a8" />
      <polyline points="7.5,21 16.5,17 25,20" fill="none" stroke="#1f1f21" strokeWidth="1" />
      <path d="M23.5 4.5 l0.9 3.1 3.1 0.9 -3.1 0.9 -0.9 3.1 -0.9 -3.1 -3.1 -0.9 3.1 -0.9z" fill="#fff" />
    </>
  ),
  glass: (
    <>
      <polygon points={OCTAGON} fill="#3d9fd0" stroke="#a9874a" strokeWidth="2" />
      <path d="M13.5 7h5v3.2c0 1.2 3.5 3 3.5 8.3 0 4.6-2.6 6.5-6 6.5s-6-1.9-6-6.5c0-5.3 3.5-7.1 3.5-8.3z" fill="#e8f5fc" stroke="#1d5b7c" strokeWidth="1.3" strokeLinejoin="round" />
    </>
  ),
  loom: (
    <>
      <polygon points={OCTAGON} fill="#b03a8c" stroke="#a9874a" strokeWidth="2" />
      <polygon points="9,12 23,12 25,23 7,23" fill="#f8cde6" stroke="#6b1d52" strokeWidth="1.2" strokeLinejoin="round" />
      <rect x="7" y="8.5" width="18" height="4.5" rx="2.25" fill="#e58fc2" stroke="#6b1d52" strokeWidth="1.2" />
      <path d="M10 17h12M9.5 20h13" stroke="#d27fb0" strokeWidth="1" />
    </>
  ),
  papyrus: (
    <>
      <polygon points={OCTAGON} fill="#dcc18f" stroke="#a9874a" strokeWidth="2" />
      <rect x="9.5" y="9" width="13" height="14" fill="#f7ead0" stroke="#7a5a2a" strokeWidth="1.2" />
      <rect x="7.5" y="7" width="17" height="3.4" rx="1.7" fill="#e6cf9f" stroke="#7a5a2a" strokeWidth="1.2" />
      <rect x="7.5" y="21.6" width="17" height="3.4" rx="1.7" fill="#e6cf9f" stroke="#7a5a2a" strokeWidth="1.2" />
      <path d="M12 13.5h8M12 16h6M12 18.5h7" stroke="#9c7a44" strokeWidth="1" />
    </>
  ),
};

export function Resource({ name, size }: { name: string; size?: number }) {
  return (
    <Svg size={size} label={name}>
      {RESOURCE[name] ?? <circle cx="16" cy="16" r="14" fill="#c9c9c9" />}
    </Svg>
  );
}

export function Coin({ n, size }: { n: number; size?: number }) {
  return (
    <Svg size={size} label={`${n} coin${n === 1 ? "" : "s"}`}>
      <circle cx="16" cy="16" r="14.5" fill="#e3b53a" stroke="#a87d16" strokeWidth="2" />
      <circle cx="16" cy="16" r="10.5" fill="none" stroke="#c99a26" strokeWidth="1" />
      <text x="16" y="21.2" textAnchor="middle" fontSize="15" fontWeight="700" fill="#121212" fontFamily="Arial, sans-serif">
        {n}
      </text>
    </Svg>
  );
}

/** Leaf ellipses along one branch, as (x, y, angle): pairs either side of
 * the stem, then one at the tip. The other branch is its mirror image. */
const LEAVES: [number, number, number][] = [
  [10.62, 24.87, -113.7], [9.07, 27.41, -183.7], [8.21, 21.6, -92.1], [5.83, 23.4, -162.1],
  [6.92, 17.53, -72.9], [4.08, 18.45, -142.9], [6.81, 12.88, -55.9], [3.83, 12.92, -125.9],
  [8.02, 7.86, -40.4], [5.13, 7.1, -110.4], [9.21, 2.2, -62.4],
];

export function Laurel({ n, colour, size }: { n: number; colour: string; size?: number }) {
  const fill = LAUREL[colour] ?? LAUREL.blue;
  const branch = (
    <>
      <path d="M14.5 28.5C6 26 2.5 15 8 4.5" fill="none" stroke={fill} strokeWidth="1.2" />
      {LEAVES.map(([x, y, angle]) => (
        <ellipse key={`${x}-${y}`} cx={x} cy={y} rx="3" ry="1.35" transform={`rotate(${angle} ${x} ${y})`} fill={fill} />
      ))}
    </>
  );
  return (
    <Svg size={size} label={`${n} point${n === 1 ? "" : "s"}`}>
      <g transform="translate(16 17) scale(0.92) translate(-16 -16)">
        {branch}
        <g transform="translate(32 0) scale(-1 1)">{branch}</g>
      </g>
      <text x="16" y="21.5" textAnchor="middle" fontSize="13" fontWeight="700" fill="#121212" fontFamily="Arial, sans-serif">
        {n}
      </text>
    </Svg>
  );
}

export function Shield({ size }: { size?: number }) {
  const sword = (
    <g stroke="#ececec" strokeLinecap="round">
      <line x1="9" y1="23" x2="23.5" y2="8.5" strokeWidth="2.4" />
      <line x1="8.5" y1="18.5" x2="13.5" y2="23.5" strokeWidth="2" />
    </g>
  );
  return (
    <Svg size={size} label="shield">
      <circle cx="16" cy="16" r="14.5" fill="#b8443a" stroke="#6e1f18" strokeWidth="2" />
      <circle cx="16" cy="16" r="11.5" fill="none" stroke="#e6a29a" strokeWidth="0.8" strokeDasharray="1.4 1.6" />
      {sword}
      <g transform="translate(32 0) scale(-1 1)">{sword}</g>
    </Svg>
  );
}

const SCIENCE: Record<string, ReactNode> = {
  compass: (
    <g strokeLinecap="round" fill="none">
      <path d="M5 26.5h22M5 26.5 16 6.5 27 26.5" stroke="#b98a2c" strokeWidth="1.6" strokeLinejoin="round" opacity="0.55" />
      <line x1="16" y1="7" x2="9" y2="26" stroke="#8a6418" strokeWidth="2.4" />
      <line x1="16" y1="7" x2="23" y2="26" stroke="#8a6418" strokeWidth="2.4" />
      <circle cx="16" cy="6.5" r="2.4" fill="#d9a93e" stroke="#8a6418" strokeWidth="1.2" />
    </g>
  ),
  gear: (
    <>
      <polygon points={GEAR} fill="#c0622a" stroke="#6e3412" strokeWidth="1.2" strokeLinejoin="round" />
      <circle cx="16" cy="16" r="3.6" fill="#fff" stroke="#6e3412" strokeWidth="1.2" />
    </>
  ),
  tablet: (
    <>
      <rect x="8" y="4.5" width="16" height="23" rx="2.5" fill="#e3a69a" stroke="#86493f" strokeWidth="1.3" transform="rotate(6 16 16)" />
      <g stroke="#86493f" strokeWidth="1.2" strokeLinecap="round" transform="rotate(6 16 16)">
        <path d="M11.5 9.5v3M14.5 9.5v3M18 9.5l2 3M11.5 16h3M17 15v3M20 15.5l-1.5 2.5M12 21.5l2 2M17 21v3M20 21.5v2" />
      </g>
    </>
  ),
};

export function Science({ name, size }: { name: string; size?: number }) {
  return (
    <Svg size={size} label={name}>
      {SCIENCE[name]}
    </Svg>
  );
}

/** A card of a colour, or a wonder stage drawn as a stepped pyramid. */
export function CardGlyph({ category, size }: { category: string; size?: number }) {
  if (category === "wonder") {
    return (
      <Svg size={size} label="wonder stage">
        <g fill="#dcc08a" stroke="#7a5a2a" strokeWidth="1.2" strokeLinejoin="round">
          <polygon points="4,27 28,27 25,20 7,20" />
          <polygon points="8,20 24,20 21.5,13.5 10.5,13.5" />
          <polygon points="11.5,13.5 20.5,13.5 16,5" />
        </g>
      </Svg>
    );
  }
  return (
    <Svg size={size} label={`${category} card`}>
      <rect x="9" y="3.5" width="14" height="25" rx="2" fill={CARD_FILL[category] ?? CARD_FILL.any} stroke="#121212" strokeOpacity="0.25" />
    </Svg>
  );
}

function Arrow({ direction }: { direction: "left" | "right" }) {
  return (
    <svg viewBox="0 0 10 32" width={9} height={SIZE} aria-label={`${direction} neighbour`} role="img">
      <polygon points={direction === "left" ? "9,10 1,16 9,22" : "1,10 9,16 1,22"} fill="#9b9b9b" />
    </svg>
  );
}

const Slash = () => (
  <span className="slash" aria-hidden>
    /
  </span>
);

// ---------------------------------------------------------------------------
// A card's effects, grouped the way the card prints them.

type Group =
  | { kind: "single"; effect: CardEffect; count: number }
  | { kind: "discount"; directions: string[]; category: string }
  | { kind: "per"; target: string; category: string; coins: number; points: number };

/** Merge repeats (Sawmill's two wood), both-way discounts, and the coins-now
 * plus points-later pair the commercial cards print as one symbol. */
function grouped(effects: CardEffect[]): Group[] {
  const groups: Group[] = [];
  for (const effect of effects) {
    const last = groups[groups.length - 1];
    if (effect.kind === "discount") {
      const [direction = "", category = ""] = effect.names;
      if (last?.kind === "discount" && last.category === category) last.directions.push(direction);
      else groups.push({ kind: "discount", directions: [direction], category });
    } else if (effect.kind === "coins_per" || effect.kind === "points_per") {
      const [target = "", category = ""] = effect.names;
      const coins = effect.kind === "coins_per" ? effect.n : 0;
      const points = effect.kind === "points_per" ? effect.n : 0;
      if (last?.kind === "per" && last.target === target && last.category === category) {
        last.coins += coins;
        last.points += points;
      } else {
        groups.push({ kind: "per", target, category, coins, points });
      }
    } else if (last?.kind === "single" && last.effect.kind === effect.kind && sameNames(last.effect, effect)) {
      last.count += 1;
    } else {
      groups.push({ kind: "single", effect, count: 1 });
    }
  }
  return groups;
}

const sameNames = (a: CardEffect, b: CardEffect) => a.n === b.n && a.names.join() === b.names.join();

function GroupSymbols({ group, colour }: { group: Group; colour: string }) {
  if (group.kind === "discount") {
    const goods = group.category === "raw" ? RAW : group.category === "manufactured" ? MANUFACTURED : [...RAW, ...MANUFACTURED];
    return (
      <>
        {group.directions.includes("left") && <Arrow direction="left" />}
        {goods.map((name) => (
          <Resource key={name} name={name} size={22} />
        ))}
        {group.directions.includes("right") && <Arrow direction="right" />}
        <span className="equals">=</span>
        <Coin n={1} size={22} />
      </>
    );
  }
  if (group.kind === "per") {
    const neighbours = group.target !== "self";
    return (
      <>
        {neighbours && group.target !== "right" && <Arrow direction="left" />}
        <CardGlyph category={group.category} />
        {neighbours && group.target !== "left" && <Arrow direction="right" />}
        {group.coins > 0 && <Coin n={group.coins} size={22} />}
        {group.points > 0 && <Laurel n={group.points} colour={colour} size={26} />}
      </>
    );
  }
  return <SingleSymbols effect={group.effect} count={group.count} colour={colour} />;
}

function SingleSymbols({ effect, count, colour }: { effect: CardEffect; count: number; colour: string }) {
  const repeat = (node: (i: number) => ReactNode) => Array.from({ length: count }, (_, i) => node(i));
  switch (effect.kind) {
    case "produce":
      return <>{repeat((i) => <Resource key={i} name={effect.names[0] ?? ""} />)}</>;
    case "choice":
      return (
        <>
          {effect.names.map((name, i) => (
            <span key={name} className="sym-run">
              {i > 0 && <Slash />}
              <Resource name={name} />
            </span>
          ))}
        </>
      );
    case "coins":
      return <Coin n={effect.n * count} />;
    case "points":
      return <Laurel n={effect.n * count} colour={colour} />;
    case "shields":
      return <>{Array.from({ length: effect.n * count }, (_, i) => <Shield key={i} />)}</>;
    case "science":
      return <Science name={effect.names[0] ?? ""} />;
    case "science_any":
      return (
        <>
          <Science name="compass" />
          <Slash />
          <Science name="gear" />
          <Slash />
          <Science name="tablet" />
        </>
      );
    case "points_if_wonder":
      return (
        <>
          <CardGlyph category="wonder" />
          <span className="equals">✓</span>
          <Laurel n={effect.n} colour={colour} />
        </>
      );
    default:
      return <span className="small">{effect.names[0] ?? effect.kind}</span>;
  }
}

const TARGET_TEXT: Record<string, string> = {
  self: "you have",
  left: "your left neighbour has",
  right: "your right neighbour has",
  neighbours: "your neighbours have",
  self_and_neighbours: "you and your neighbours have",
};

/** One plain sentence per group, so the symbols never have to be guessed. */
function groupText(group: Group): string {
  if (group.kind === "discount") {
    const goods = group.category === "raw" ? "raw materials" : group.category === "manufactured" ? "goods" : "resources";
    const from = group.directions.length > 1 ? "either neighbour" : `your ${group.directions[0]} neighbour`;
    return `Buy ${goods} from ${from} for 1 coin each.`;
  }
  if (group.kind === "per") {
    const thing = group.category === "wonder" ? "wonder stage" : `${group.category} card`;
    const gains = [group.coins > 0 && `${group.coins} coin${group.coins === 1 ? "" : "s"} now`, group.points > 0 && `${group.points} point${group.points === 1 ? "" : "s"} at the end`]
      .filter(Boolean)
      .join(" and ");
    return `${capital(gains)} per ${thing} ${TARGET_TEXT[group.target] ?? group.target}.`;
  }
  const { effect, count } = group;
  switch (effect.kind) {
    case "produce":
      return `Makes ${count} ${effect.names[0]} each turn.`;
    case "choice":
      return `Makes one of ${listText(effect.names)} each turn.`;
    case "coins":
      return `${effect.n * count} coins now.`;
    case "points":
      return `${effect.n * count} points at the end.`;
    case "shields":
      return `${effect.n * count} shield${effect.n * count === 1 ? "" : "s"}.`;
    case "science":
      return `Science: ${effect.names[0]}.`;
    case "science_any":
      return "Counts as whichever science symbol scores best.";
    case "points_if_wonder":
      return `${effect.n} points if your wonder is complete.`;
    default:
      // "other", and per-card or discount kinds, which `grouped` never leaves single.
      return effect.names[0] ?? effect.kind;
  }
}

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const listText = (names: string[]) => (names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} or ${names[names.length - 1]}`);

/** What a card does: its symbols, each group with one plain sentence. */
export function CardSymbols({ card }: { card: CatalogCard }) {
  return (
    <>
      {grouped(card.effects).map((group, i) => (
        <span key={i} className="tip-group">
          {/* An effect with no symbol is its sentence alone. */}
          {!(group.kind === "single" && group.effect.kind === "other") && (
            <span className="symbols">
              <GroupSymbols group={group} colour={card.colour} />
            </span>
          )}
          <span className="tip-text">{groupText(group)}</span>
        </span>
      ))}
    </>
  );
}

/** A card's name; hovering or focusing it shows the card's symbols. `note`
 * replaces the age in the tip's corner, e.g. a leader's cost. */
export function CardTip({ card, note }: { card: CatalogCard; note?: string }) {
  const [open, setOpen] = useState(false);
  const [alignRight, setAlignRight] = useState(false);
  const anchor = useRef<HTMLSpanElement>(null);
  const id = useId();
  const show = () => {
    // Keep the tip on screen for seats near the right edge.
    const rect = anchor.current?.getBoundingClientRect();
    setAlignRight(rect !== undefined && rect.left + TIP_WIDTH_PX > window.innerWidth - 8);
    setOpen(true);
  };
  return (
    <span
      ref={anchor}
      className="card-tip"
      tabIndex={0}
      aria-describedby={open ? id : undefined}
      onMouseEnter={show}
      onMouseLeave={() => setOpen(false)}
      onFocus={show}
      onBlur={() => setOpen(false)}
      onKeyDown={(e) => e.key === "Escape" && setOpen(false)}
    >
      {card.name}
      {open && (
        <span role="tooltip" id={id} className={`tip ${alignRight ? "right" : ""}`} style={{ width: TIP_WIDTH_PX }}>
          <span className={`tip-head ${card.colour}`}>
            <b>{card.name}</b>
            <span className="muted">{note ?? `age ${["", "I", "II", "III"][card.age]}`}</span>
          </span>
          <CardSymbols card={card} />
        </span>
      )}
    </span>
  );
}
