import { useCallback, useEffect, useRef, useState } from "react";
import SettingsMenu from "../components/SettingsMenu.jsx";
import EmergencyPanel, { EmergencyBanner } from "../components/EmergencyPanel.jsx";
import MedicationLookupModal from "../components/MedicationLookupModal.jsx";
import Message from "../components/Message.jsx";
import Sidebar from "../components/Sidebar.jsx";
import {
  deleteConversation,
  getConversation,
  getStatus,
  listConversations,
  sendMessage,
} from "../api.js";

const WELCOME = {
  role: "bot",
  mode: "grounded",
  text:
    "Hi! Ask a general health question or describe your symptoms. I use MedlinePlus sources, " +
    "and I may ask a couple of follow-up questions. I can't diagnose or give medicine doses.",
  sources: [],
};

const EXAMPLES = [
  { icon: "🤕", text: "I have a headache", hint: "Common causes & self-care" },
  { icon: "🌬️", text: "What are the symptoms of asthma?", hint: "MedlinePlus overview" },
  { icon: "🤧", text: "How do I treat a cold at home?", hint: "Self-care & when to see a doctor" },
  { icon: "🌡️", text: "My baby has a fever", hint: "When to call a doctor" },
];

function mapServerMessage(m) {
  if (m.role === "user") return { role: "user", text: m.content };
  const meta = m.metadata || {};
  return {
    role: "bot",
    mode: meta.mode || "grounded",
    text: m.content,
    sources: meta.sources || [],
    risk: meta.risk,
    followup_options: meta.followup_options || [],
  };
}

export default function Chat() {
  const [messages, setMessages] = useState([WELCOME]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [showTrace, setShowTrace] = useState(false);
  const [status, setStatus] = useState(null);

  const [conversations, setConversations] = useState([]);
  const [conversationsLoading, setConversationsLoading] = useState(true);
  const [currentConversationId, setCurrentConversationId] = useState(null);
  const [showMedication, setShowMedication] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
    try {
      return localStorage.getItem("ehc:sidebar-collapsed") === "1";
    } catch {
      return false;
    }
  });
  const [sidebarMobileOpen, setSidebarMobileOpen] = useState(false);

  const toggleSidebarCollapsed = useCallback(() => {
    setSidebarCollapsed((v) => {
      const next = !v;
      try {
        localStorage.setItem("ehc:sidebar-collapsed", next ? "1" : "0");
      } catch {
        /* ignore */
      }
      return next;
    });
  }, []);

  const endRef = useRef(null);
  const inputRef = useRef(null);

  const refreshStatus = useCallback(async () => {
    setStatus(null);
    try {
      const s = await getStatus();
      setStatus(
        s.ready
          ? { online: true, topics: s.topics }
          : { online: false, note: "Knowledge base not found" }
      );
    } catch {
      setStatus({ online: false });
    }
  }, []);

  const refreshConversations = useCallback(async () => {
    setConversationsLoading(true);
    try {
      const list = await listConversations();
      setConversations(list);
    } catch {
      setConversations([]);
    } finally {
      setConversationsLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    refreshConversations();
  }, [refreshStatus, refreshConversations]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  function newChat() {
    setCurrentConversationId(null);
    setMessages([WELCOME]);
    setInput("");
    inputRef.current?.focus();
  }

  async function openConversation(id) {
    if (id === currentConversationId) return;
    setLoading(true);
    try {
      const data = await getConversation(id);
      const mapped = (data.messages || []).map(mapServerMessage);
      setMessages(mapped.length ? mapped : [WELCOME]);
      setCurrentConversationId(id);
    } catch {
      setMessages([
        { role: "bot", mode: "error", text: "Could not load that conversation.", sources: [] },
      ]);
    } finally {
      setLoading(false);
    }
  }

  async function removeConversation(id) {
    try {
      await deleteConversation(id);
      if (id === currentConversationId) newChat();
      await refreshConversations();
    } catch {
      /* ignore */
    }
  }

  async function send(text) {
    const question = (text ?? input).trim();
    if (question.length < 2 || loading) return;

    setMessages((m) => [...m, { role: "user", text: question }]);
    setInput("");
    setLoading(true);

    try {
      const data = await sendMessage(question, currentConversationId);
      if (data.conversation_id && data.conversation_id !== currentConversationId) {
        setCurrentConversationId(data.conversation_id);
      }
      refreshConversations();

      const flags = (data.red_flags || []).filter(Boolean);
      setMessages((m) => [
        ...m,
        ...(flags.length
          ? [
              {
                role: "bot",
                mode: "warning",
                text: "Warning signs to know about\n\n" + flags.join("\n\n"),
                sources: [],
              },
            ]
          : []),
        {
          role: "bot",
          mode: data.mode,
          text: data.answer,
          sources: data.sources || [],
          risk: data.risk,
          trace: data.trace || [],
          disclaimer: data.disclaimer,
          followup_options: data.followup_options || [],
        },
      ]);
      if (status && !status.online) refreshStatus();
    } catch (err) {
      setMessages((m) => [
        ...m,
        { role: "bot", mode: "error", text: err.message, sources: [] },
      ]);
      if (err.offline) setStatus({ online: false });
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  const pill =
    status === null
      ? { cls: "pill", label: "Checking…" }
      : status.online
      ? { cls: "pill-ok", label: `Online · ${status.topics} topics` }
      : { cls: "pill-bad", label: status.note || "Backend offline" };

  const gridCols = sidebarCollapsed ? "lg:grid-cols-[64px_1fr]" : "lg:grid-cols-[280px_1fr]";

  return (
    <div className={`grid h-[100dvh] w-full ${gridCols}`}>
      <Sidebar
        conversations={conversations}
        currentId={currentConversationId}
        onSelect={(id) => { openConversation(id); setSidebarMobileOpen(false); }}
        onNew={() => { newChat(); setSidebarMobileOpen(false); }}
        onDelete={removeConversation}
        loading={conversationsLoading}
        collapsed={sidebarCollapsed}
        onToggleCollapse={toggleSidebarCollapsed}
        mobileOpen={sidebarMobileOpen}
        onCloseMobile={() => setSidebarMobileOpen(false)}
      />

      <div className="mx-auto flex h-full w-full max-w-[1050px] min-w-0 flex-col px-5 pb-3 pt-0 sm:px-6">
        <EmergencyBanner />

        <header className="flex flex-col gap-3 border-b border-line/30 pb-4 pt-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-2.5">
            <button
              onClick={() => setSidebarMobileOpen(true)}
              aria-label="Open menu"
              className="lg:hidden mt-1 grid h-9 w-9 flex-none place-items-center rounded-lg border border-line bg-white/[.02] text-text"
            >
              <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" className="h-5 w-5" aria-hidden>
                <path d="M4 6h16M4 12h16M4 18h16" />
              </svg>
            </button>
            <div className="min-w-0">
              <h1 className="flex items-center gap-2.5 font-display text-xl font-extrabold tracking-tight sm:text-[1.6rem]">
                <span
                  aria-hidden
                  className="inline-grid h-8 w-8 place-items-center rounded-lg border border-accent/30 bg-accent/15 text-accent"
                >
                  ✳
                </span>
                AI Health Assistant
              </h1>
              <p className="mt-1.5 text-[0.9rem] text-muted/90">
                General health information from MedlinePlus. Not medical advice.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2 text-xs text-muted">
            <span className={pill.cls}>{pill.label}</span>
            {status && !status.online && (
              <button className="btn-ghost" onClick={refreshStatus}>
                Retry
              </button>
            )}
            <button
              onClick={() => setShowMedication(true)}
              className="btn-ghost"
              title="Look up medication info"
            >
              💊 Meds
            </button>
            <EmergencyPanel />
            <SettingsMenu showTrace={showTrace} onToggleTrace={setShowTrace} />
          </div>
        </header>

        <main
          role="log"
          aria-live="polite"
          aria-label="Conversation"
          className="scrollbar-slim flex min-h-0 flex-1 flex-col gap-3.5 overflow-y-auto px-1.5 py-5"
        >
          {messages.map((m, i) => {
            // Hide the default welcome bubble when the empty-state block is
            // already shown (fresh chat, no conversation loaded).
            if (
              i === 0 &&
              messages.length === 1 &&
              !currentConversationId &&
              m === WELCOME
            ) {
              return null;
            }
            return <Message key={i} m={m} showTrace={showTrace} onPickFollowup={send} />;
          })}
          {loading && (
            <div className="flex items-start gap-2.5 self-start max-w-[min(90%,760px)] animate-message-in">
              <div
                aria-hidden
                className="grid h-9 w-9 flex-none place-items-center rounded-full border border-accent/30 bg-accent/15 text-accent"
              >
                <span className="text-[1.05rem]">✳</span>
              </div>
              <div
                aria-live="polite"
                aria-label="Assistant is typing"
                className="rounded-2xl rounded-tl-md border border-line bg-gradient-to-br from-[#172c39] to-[#11222d] px-5 py-4 text-sm text-muted"
              >
                <span className="sr-only">Thinking…</span>
                <span className="flex items-center gap-1.5" aria-hidden>
                  <span className="inline-block h-1.5 w-1.5 rounded-full bg-accent animate-typing-pulse" />
                  <span className="inline-block h-1.5 w-1.5 rounded-full bg-accent animate-typing-pulse [animation-delay:150ms]" />
                  <span className="inline-block h-1.5 w-1.5 rounded-full bg-accent animate-typing-pulse [animation-delay:300ms]" />
                </span>
                {showTrace && (
                  <div className="mt-2 text-xs italic text-muted/80">Working through steps…</div>
                )}
              </div>
            </div>
          )}

          {messages.length === 1 && !currentConversationId && (
            <div className="mt-4 flex flex-col items-center text-center">
              <div
                aria-hidden
                className="grid h-14 w-14 place-items-center rounded-2xl border border-accent/30 bg-accent/15 text-accent text-2xl"
              >
                ✳
              </div>
              <h2 className="mt-3 font-display text-2xl font-extrabold text-text sm:text-3xl">
                How can I help?
              </h2>
              <p className="mt-1.5 max-w-md text-sm text-muted">
                Ask a general health question or describe your symptoms. I'll cite MedlinePlus
                sources and may ask a follow-up.
              </p>

              <div
                className="mt-6 grid w-full max-w-2xl grid-cols-1 gap-3 sm:grid-cols-2"
                aria-label="Example questions"
              >
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex.text}
                    onClick={() => send(ex.text)}
                    className="flex items-start gap-3 rounded-xl border border-line bg-surface/70 p-4 text-left transition hover:-translate-y-0.5 hover:border-accent-strong hover:bg-emerald-800/10"
                  >
                    <span
                      aria-hidden
                      className="grid h-9 w-9 flex-none place-items-center rounded-lg bg-accent/15 text-lg"
                    >
                      {ex.icon}
                    </span>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-semibold text-text">
                        {ex.text}
                      </span>
                      <span className="mt-0.5 block text-xs text-muted">{ex.hint}</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
          <div ref={endRef} />
        </main>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
          className="mt-1 flex items-end gap-2.5 rounded-2xl border border-line bg-surface/95 p-2.5 shadow-card focus-within:border-accent/60"
        >
          <textarea
            ref={inputRef}
            value={input}
            maxLength={500}
            autoFocus
            rows={1}
            aria-label="Your message"
            placeholder="Describe your symptoms or ask a health question"
            onChange={(e) => {
              setInput(e.target.value);
              const el = e.currentTarget;
              el.style.height = "auto";
              el.style.height = Math.min(el.scrollHeight, 200) + "px";
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
                e.preventDefault();
                send();
              }
            }}
            className="min-w-0 flex-1 resize-none rounded-xl border border-transparent bg-bg px-3.5 py-3 text-base text-text placeholder:text-muted/80 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || input.trim().length < 2}
            aria-label="Send message"
            title="Send (Enter) · Shift+Enter for new line"
            className="grid h-11 w-11 flex-none place-items-center rounded-xl bg-gradient-to-br from-accent to-accent-strong text-accent-ink shadow-[0_4px_12px_rgba(52,201,173,.25)] transition hover:brightness-110 active:translate-y-px disabled:opacity-40 disabled:cursor-not-allowed disabled:shadow-none"
          >
            <svg
              xmlns="http://www.w3.org/2000/svg"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.4"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="h-5 w-5"
              aria-hidden
            >
              <path d="M5 12h14" />
              <path d="M13 5l7 7-7 7" />
            </svg>
          </button>
        </form>

        <div className="flex items-center justify-between gap-2 pb-1 pt-1.5">
          <small className="text-[0.72rem] text-muted">
            Enter to send · Shift+Enter for a new line
          </small>
          <small className="text-[0.72rem] text-muted">
            Information from MedlinePlus.gov · Not medical advice.
          </small>
        </div>
      </div>

      {showMedication && <MedicationLookupModal onClose={() => setShowMedication(false)} />}
    </div>
  );
}
