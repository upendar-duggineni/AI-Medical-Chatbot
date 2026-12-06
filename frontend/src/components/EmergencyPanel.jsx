import { useEffect, useState } from "react";
import NearbyHospitalsModal from "./NearbyHospitalsModal.jsx";

const BANNER_DISMISS_KEY = "ehc:emergency-banner-dismissed";

export function EmergencyBanner() {
  const [dismissed, setDismissed] = useState(() => {
    try {
      return sessionStorage.getItem(BANNER_DISMISS_KEY) === "1";
    } catch {
      return false;
    }
  });

  if (dismissed) return null;

  const dismiss = () => {
    try {
      sessionStorage.setItem(BANNER_DISMISS_KEY, "1");
    } catch {
      /* ignore */
    }
    setDismissed(true);
  };

  return (
    <div
      role="note"
      aria-label="Emergency contacts"
      className="flex-none flex items-center justify-between gap-3 border-b border-rose-400/20 bg-rose-900/15 px-4 py-1.5 text-[0.78rem] text-rose-100"
    >
      <span className="truncate">
        In an emergency, call{" "}
        <a href="tel:112" className="font-bold text-rose-50 underline-offset-2 hover:underline">
          112
        </a>
        . In distress, call Tele-MANAS{" "}
        <a href="tel:14416" className="font-bold text-rose-50 underline-offset-2 hover:underline">
          14416
        </a>
        .
      </span>
      <button
        onClick={dismiss}
        aria-label="Dismiss emergency banner for this session"
        className="shrink-0 rounded-md px-1.5 py-0.5 text-rose-200/80 hover:bg-rose-500/10 hover:text-rose-50"
      >
        ✕
      </button>
    </div>
  );
}

export default function EmergencyPanel({ triggerClassName = "", triggerLabel = "SOS" }) {
  const [open, setOpen] = useState(false);
  const [showHospitals, setShowHospitals] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <>
      <button
        onClick={() => setOpen(true)}
        title="Emergency help"
        aria-haspopup="dialog"
        aria-expanded={open}
        className={
          triggerClassName ||
          "inline-flex items-center gap-1.5 rounded-lg border border-rose-400/50 bg-rose-500/15 px-3 py-1.5 text-sm font-bold text-rose-100 transition hover:bg-rose-500/25"
        }
      >
        <span aria-hidden>🆘</span>
        {triggerLabel}
      </button>

      {open && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Emergency help"
          className="fixed inset-0 z-40 grid place-items-center bg-black/60 p-4 backdrop-blur-sm"
          onClick={() => setOpen(false)}
        >
          <div
            className="w-full max-w-sm rounded-2xl border border-rose-400/40 bg-surface p-6 shadow-card"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-start justify-between">
              <div>
                <h2 className="font-display text-lg font-extrabold">Emergency help</h2>
                <p className="text-xs text-muted">Pick the one you need. Stay with the person if you can.</p>
              </div>
              <button
                onClick={() => setOpen(false)}
                className="text-muted hover:text-text"
                aria-label="Close"
              >
                ✕
              </button>
            </div>

            <div className="flex flex-col gap-2.5">
              <a
                href="tel:112"
                className="flex items-center justify-between rounded-xl bg-gradient-to-br from-rose-500 to-rose-700 px-4 py-3 text-white"
              >
                <span>
                  <strong className="block">Call 112</strong>
                  <small className="opacity-90">India unified emergency (police / fire / ambulance)</small>
                </span>
                <span className="text-xl">📞</span>
              </a>
              <a
                href="tel:14416"
                className="flex items-center justify-between rounded-xl border border-sky-400/40 bg-sky-500/15 px-4 py-3 text-sky-100"
              >
                <span>
                  <strong className="block">Tele-MANAS 14416</strong>
                  <small className="opacity-90">Mental health crisis support (free, India)</small>
                </span>
                <span className="text-xl">📞</span>
              </a>
              <button
                onClick={() => {
                  setOpen(false);
                  setShowHospitals(true);
                }}
                className="flex items-center justify-between rounded-xl border border-emerald-400/40 bg-emerald-500/10 px-4 py-3 text-emerald-100 hover:bg-emerald-500/20"
              >
                <span>
                  <strong className="block">Find hospitals near me</strong>
                  <small className="opacity-90">Uses your location to open a nearby-hospitals map</small>
                </span>
                <span className="text-xl">🏥</span>
              </button>
            </div>

            <p className="mt-4 text-[0.72rem] leading-relaxed text-muted">
              This chatbot cannot call emergency services for you. If someone is unresponsive,
              call 112 immediately and stay on the line.
            </p>
          </div>
        </div>
      )}

      {showHospitals && <NearbyHospitalsModal onClose={() => setShowHospitals(false)} />}
    </>
  );
}
