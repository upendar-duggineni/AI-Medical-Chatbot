import { useEffect, useRef, useState } from "react";

export default function SettingsMenu({ showTrace, onToggleTrace }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e) => {
      if (ref.current && !ref.current.contains(e.target)) setOpen(false);
    };
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className="relative" ref={ref}>
      <button
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Settings"
        title="Settings"
        className="grid h-9 w-9 place-items-center rounded-lg border border-line bg-white/[.025] text-text transition hover:bg-accent/10 hover:border-accent-strong"
      >
        <svg
          xmlns="http://www.w3.org/2000/svg"
          viewBox="0 0 24 24"
          fill="currentColor"
          className="h-5 w-5"
          aria-hidden
        >
          <circle cx="5" cy="12" r="1.8" />
          <circle cx="12" cy="12" r="1.8" />
          <circle cx="19" cy="12" r="1.8" />
        </svg>
      </button>

      {open && (
        <div
          role="menu"
          className="absolute right-0 top-[calc(100%+6px)] z-30 w-60 rounded-xl border border-line bg-surface p-2 shadow-card"
        >
          <label className="flex cursor-pointer items-start gap-2.5 rounded-lg px-2.5 py-2 text-sm text-text hover:bg-accent/10">
            <input
              type="checkbox"
              checked={showTrace}
              onChange={(e) => onToggleTrace(e.target.checked)}
              className="mt-0.5 accent-accent-strong"
            />
            <span>
              <span className="block font-semibold">Show agent steps</span>
              <span className="mt-0.5 block text-xs text-muted">
                Displays the reasoning trace below each answer.
              </span>
            </span>
          </label>
        </div>
      )}
    </div>
  );
}
