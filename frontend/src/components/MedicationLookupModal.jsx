import { useState } from "react";
import { lookupMedication } from "../api.js";

export default function MedicationLookupModal({ onClose }) {
  const [name, setName] = useState("");
  const [state, setState] = useState({ phase: "idle" });

  async function onSubmit(e) {
    e.preventDefault();
    const q = name.trim();
    if (q.length < 2 || state.phase === "loading") return;
    setState({ phase: "loading" });
    try {
      const data = await lookupMedication(q);
      setState({ phase: "ready", data });
    } catch (err) {
      setState({ phase: "error", message: err.message });
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg rounded-2xl border border-line bg-surface p-5 shadow-card"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-start justify-between">
          <div>
            <h2 className="font-display text-lg font-extrabold">Medication info lookup</h2>
            <p className="text-xs text-muted">Educational information from MedlinePlus. No dosing or prescriptions.</p>
          </div>
          <button onClick={onClose} className="text-muted hover:text-text" aria-label="Close">
            ✕
          </button>
        </div>

        <form onSubmit={onSubmit} className="flex gap-2">
          <input
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. metformin, atorvastatin, ibuprofen"
            maxLength={60}
            className="min-w-0 flex-1 rounded-lg border border-line bg-bg px-3 py-2 text-text focus:border-accent-strong focus:outline-none"
          />
          <button
            type="submit"
            disabled={state.phase === "loading" || name.trim().length < 2}
            className="btn-primary px-4 py-2"
          >
            {state.phase === "loading" ? "Looking…" : "Look up"}
          </button>
        </form>

        {state.phase === "error" && (
          <p className="mt-3 rounded-lg border border-rose-400/40 bg-rose-900/20 px-3 py-2 text-sm text-rose-200">
            {state.message}
          </p>
        )}

        {state.phase === "ready" && (
          <div className="mt-4 scrollbar-slim max-h-[60vh] overflow-y-auto">
            {state.data.resolved && state.data.resolved.toLowerCase() !== state.data.query.toLowerCase() && (
              <p className="mb-2 text-xs text-muted">
                Matched to: <strong className="text-text">{state.data.resolved}</strong>
              </p>
            )}

            {state.data.results.length === 0 ? (
              <p className="rounded-lg border border-line bg-card/60 px-3 py-3 text-sm text-muted">
                No MedlinePlus drug entry matched &quot;{state.data.query}&quot;. Check the spelling, or ask a pharmacist.
              </p>
            ) : (
              state.data.results.map((r, i) => (
                <article
                  key={i}
                  className="mb-3 rounded-xl border border-line bg-card/60 p-4"
                >
                  <header className="mb-2 flex items-start justify-between gap-2">
                    <h3 className="font-display text-base font-bold">{r.title}</h3>
                    {r.url && (
                      <a
                        href={r.url}
                        target="_blank"
                        rel="noreferrer"
                        className="shrink-0 text-xs text-accent hover:underline"
                      >
                        Full page →
                      </a>
                    )}
                  </header>

                  {r.uses && (
                    <section className="mb-3">
                      <strong className="block text-xs uppercase tracking-wide text-emerald-200">Uses</strong>
                      <p className="mt-1 text-sm leading-relaxed">{r.uses}</p>
                    </section>
                  )}

                  {r.precautions && (
                    <section className="mb-3">
                      <strong className="block text-xs uppercase tracking-wide text-amber-200">Precautions</strong>
                      <p className="mt-1 text-sm leading-relaxed">{r.precautions}</p>
                    </section>
                  )}

                  {r.side_effects && (
                    <section className="mb-1">
                      <strong className="block text-xs uppercase tracking-wide text-rose-200">Side effects</strong>
                      <p className="mt-1 text-sm leading-relaxed">{r.side_effects}</p>
                    </section>
                  )}

                  {!r.uses && !r.precautions && !r.side_effects && r.summary_excerpt && (
                    <p className="text-sm leading-relaxed">{r.summary_excerpt}</p>
                  )}
                </article>
              ))
            )}

            {state.data.disclaimer && (
              <p className="mt-2 rounded-lg border border-amber-400/40 bg-amber-900/15 px-3 py-2 text-xs leading-relaxed text-amber-100">
                {state.data.disclaimer}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
