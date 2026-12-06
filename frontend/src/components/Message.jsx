import { useState } from "react";
import ReactMarkdown from "react-markdown";
import NearbyHospitalsModal from "./NearbyHospitalsModal.jsx";

const RISK = {
  emergency: {
    label: "Urgent — call 112 now",
    chip: "bg-risk-emergency text-rose-50",
    card: "border-rose-400/60 bg-rose-950/40",
    accent: "text-rose-200",
    icon: "🚨",
  },
  see_doctor_soon: {
    label: "See a doctor today",
    chip: "bg-risk-soon text-amber-50",
    card: "border-amber-400/50 bg-amber-900/30",
    accent: "text-amber-200",
    icon: "⏱️",
  },
  see_doctor: {
    label: "See a doctor in the next few days",
    chip: "bg-risk-doctor text-yellow-50",
    card: "border-yellow-400/40 bg-yellow-900/20",
    accent: "text-yellow-100",
    icon: "🩺",
  },
  self_care: {
    label: "General health information",
    chip: "bg-risk-self text-emerald-100",
    card: "border-emerald-400/30 bg-emerald-900/20",
    accent: "text-emerald-200",
    icon: "ℹ️",
  },
};

function parseAnswer(text = "") {
  const match = text.match(
    /^([\s\S]*?)\n\nSuggested next step: ([\s\S]*?)(?:\nWhy: ([\s\S]*))?$/
  );
  if (!match) return { body: text };

  const why = match[3];
  const reasons = why
    ? why.split(/[;.]\s+/).map((r) => r.trim().replace(/[.;]\s*$/, "")).filter(Boolean)
    : [];
  return { body: match[1], next: match[2], why, reasons };
}

function hostOf(url) {
  try {
    return new URL(url).host.replace(/^www\./, "");
  } catch {
    return "";
  }
}

function SourceChips({ sources }) {
  return (
    <div className="mt-3 border-t border-line/50 pt-2.5">
      <div className="mb-1.5 text-[0.7rem] font-semibold uppercase tracking-wider text-muted">
        Sources
      </div>
      <div className="flex flex-wrap gap-1.5">
        {sources.map((source, index) => (
          <a
            key={source.n ?? index}
            href={source.url}
            target="_blank"
            rel="noreferrer"
            title={source.title}
            className="group inline-flex max-w-[280px] items-center gap-1.5 rounded-full border border-accent/30 bg-accent/5 px-2.5 py-1 text-xs text-accent transition hover:border-accent-strong hover:bg-accent/15"
          >
            <span className="font-bold">[{source.n ?? index + 1}]</span>
            <span className="truncate">{source.title}</span>
            {hostOf(source.url) && (
              <span className="shrink-0 text-[0.65rem] text-muted group-hover:text-accent">
                · {hostOf(source.url)}
              </span>
            )}
          </a>
        ))}
      </div>
    </div>
  );
}

function AssistantBubble({ m, showTrace, onPickFollowup }) {
  const [showHospitals, setShowHospitals] = useState(false);
  const { body, next, reasons } = parseAnswer(m.text);
  const risk = m.risk ? RISK[m.risk] || RISK.self_care : null;
  const showTriageCard = risk && m.mode !== "followup" && (next || m.risk === "emergency");
  const showDisclaimer = m.disclaimer && !["emergency", "followup"].includes(m.mode);
  const isEmergency = m.risk === "emergency" || m.mode === "emergency";
  const needsHospitalCta = ["emergency", "see_doctor_soon", "see_doctor"].includes(m.risk);
  const followupOptions = Array.isArray(m.followup_options) ? m.followup_options : [];

  const modeExtra =
    m.mode === "followup"
      ? "border-sky-400/30 ring-1 ring-sky-400/10"
      : m.mode === "emergency"
      ? "border-danger/60 ring-1 ring-danger/20"
      : m.mode === "warning" || m.mode === "error"
      ? "border-warn/60"
      : "border-line";

  return (
    <div className="flex items-start gap-2.5 self-start max-w-[min(90%,820px)] animate-message-in">
      <div
        aria-hidden
        className="grid h-9 w-9 flex-none place-items-center rounded-full border border-accent/30 bg-accent/15 text-accent"
        title="Assistant"
      >
        <span className="text-[1.05rem]">✳</span>
      </div>
      <div
        className={`min-w-0 flex-1 rounded-2xl rounded-tl-md border ${modeExtra} bg-gradient-to-br from-[#172c39] to-[#11222d] px-5 py-4 leading-relaxed shadow-msg`}
      >
        {showTriageCard && (
          <div className={`${risk.card} mb-3 rounded-xl border p-3`}>
            <div className="flex items-center gap-2">
              <span className="text-lg">{risk.icon}</span>
              <strong className={`text-sm font-bold ${risk.accent}`}>{risk.label}</strong>
            </div>
            {next && (
              <p className="mt-2 text-sm leading-relaxed">
                <span className={`mr-1 font-semibold ${risk.accent}`}>Next step:</span>
                {next}
              </p>
            )}
            {reasons && reasons.length > 0 && (
              <ul className="mt-2 list-disc space-y-0.5 pl-5 text-xs text-muted">
                {reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            )}
            {(isEmergency || needsHospitalCta) && (
              <div className="mt-3 flex flex-wrap gap-2">
                {isEmergency && (
                  <a
                    href="tel:112"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-br from-rose-500 to-rose-700 px-3 py-1.5 text-sm font-bold text-white"
                  >
                    📞 Call 112 now
                  </a>
                )}
                {needsHospitalCta && (
                  <button
                    onClick={() => setShowHospitals(true)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/50 bg-emerald-500/15 px-3 py-1.5 text-sm font-bold text-emerald-100 transition hover:bg-emerald-500/25"
                  >
                    🏥 Find hospitals near me
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {showHospitals && <NearbyHospitalsModal onClose={() => setShowHospitals(false)} />}

        {risk && !showTriageCard && (
          <div
            className={`${risk.chip} mb-2 inline-flex items-center rounded-full px-2.5 py-1 text-[0.72rem] font-bold tracking-tight`}
          >
            {risk.label}
          </div>
        )}

        <div className="break-words">
          <div className="prose-bot">
            <ReactMarkdown
              components={{
                a: ({ children, ...props }) => (
                  <a {...props} target="_blank" rel="noreferrer">
                    {children}
                  </a>
                ),
              }}
            >
              {body || ""}
            </ReactMarkdown>
          </div>
        </div>

        {followupOptions.length > 0 && onPickFollowup && (
          <div
            className="mt-3 flex flex-wrap gap-1.5"
            aria-label="Suggested replies"
          >
            {followupOptions.map((opt, i) => (
              <button
                key={`${opt}-${i}`}
                onClick={() => onPickFollowup(opt)}
                className="rounded-full border border-sky-400/40 bg-sky-500/10 px-3 py-1.5 text-xs font-semibold text-sky-100 transition hover:bg-sky-500/20 hover:border-sky-300"
              >
                {opt}
              </button>
            ))}
          </div>
        )}

        {m.sources?.length > 0 && <SourceChips sources={m.sources} />}

        {showTrace && m.trace?.length > 0 && (
          <ol className="mt-3 list-decimal rounded-lg bg-black/20 pl-7 pr-3 py-2 text-xs text-muted">
            {m.trace.map((step, index) => (
              <li key={index}>{step}</li>
            ))}
          </ol>
        )}

        {showDisclaimer && (
          <div className="mt-2.5 border-t border-line/40 pt-2 text-xs text-muted">
            {m.disclaimer}
          </div>
        )}
      </div>
    </div>
  );
}

function UserBubble({ text }) {
  return (
    <div className="flex items-start justify-end gap-2.5 self-end max-w-[min(90%,720px)] animate-message-in">
      <div className="min-w-0 rounded-2xl rounded-tr-md border border-emerald-400/30 bg-gradient-to-br from-emerald-600 to-emerald-700 px-4 py-3 text-white shadow-[0_8px_24px_rgba(10,111,99,.18)]">
        <div className="whitespace-pre-wrap break-words">{text}</div>
      </div>
    </div>
  );
}

export default function Message({ m, showTrace, onPickFollowup }) {
  if (m.role !== "bot") return <UserBubble text={m.text} />;
  return <AssistantBubble m={m} showTrace={showTrace} onPickFollowup={onPickFollowup} />;
}
