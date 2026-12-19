import { useEffect, useRef } from "react";
import type { Settings } from "./api";

/** Versioned: v3 left only `play`; the server now picks the network and the
 * search per player count, so the older keys' choices are dropped. */
const STORAGE_KEY = "seven-wonders-tracker-settings-v3";
export const SETTINGS_DEFAULT: Settings = { play: true };

export function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === null) return SETTINGS_DEFAULT;
    const value: unknown = JSON.parse(raw);
    if (typeof value !== "object" || value === null) return SETTINGS_DEFAULT;
    const { play } = value as Partial<Record<keyof Settings, unknown>>;
    return { play: typeof play === "boolean" ? play : SETTINGS_DEFAULT.play };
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
  onChange: (settings: Settings) => void;
  onClose: () => void;
}

/** Whether the advice is played for you. The rest (which network advises,
 * how the search runs) the server picks per player count. Opens from the
 * nav, closes on Escape or a click outside. */
export function SettingsPanel({ settings, onChange, onClose }: Props) {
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

  return (
    <div className="settings" ref={panel} role="dialog" aria-label="Settings">
      <label className="check">
        <input type="checkbox" checked={settings.play} onChange={(e) => onChange({ ...settings, play: e.target.checked })} />
        play the advice for you
      </label>
      <p className="hint">The network and its search are set for each player count, from what tested best.</p>
    </div>
  );
}
