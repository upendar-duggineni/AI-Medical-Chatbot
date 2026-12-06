import { useMemo, useState } from "react";
import { useAuth } from "../context/AuthContext.jsx";

function groupLabelFor(iso) {
  if (!iso) return "Earlier";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "Earlier";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const t = d.getTime();
  const day = 24 * 60 * 60 * 1000;
  if (t >= startOfToday) return "Today";
  if (t >= startOfToday - day) return "Yesterday";
  if (t >= startOfToday - 7 * day) return "Previous 7 days";
  if (t >= startOfToday - 30 * day) return "Previous 30 days";
  return "Older";
}

const GROUP_ORDER = ["Today", "Yesterday", "Previous 7 days", "Previous 30 days", "Older", "Earlier"];

export default function Sidebar({
  conversations,
  currentId,
  onSelect,
  onNew,
  onDelete,
  loading,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}) {
  const { user, logout } = useAuth();
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return conversations;
    return conversations.filter((c) => (c.title || "").toLowerCase().includes(q));
  }, [conversations, query]);

  const grouped = useMemo(() => {
    const buckets = new Map();
    for (const c of filtered) {
      const label = groupLabelFor(c.updated_at || c.created_at);
      if (!buckets.has(label)) buckets.set(label, []);
      buckets.get(label).push(c);
    }
    return GROUP_ORDER.filter((g) => buckets.has(g)).map((g) => [g, buckets.get(g)]);
  }, [filtered]);

  // Collapsed rail (desktop): narrow strip with just New chat + sign-out, no list.
  if (collapsed) {
    return (
      <aside className="hidden lg:flex w-[64px] flex-col items-center gap-3 border-r border-line bg-surface/90 py-3">
        <button
          onClick={onToggleCollapse}
          title="Expand sidebar"
          aria-label="Expand sidebar"
          className="grid h-9 w-9 place-items-center rounded-lg border border-line bg-white/[.02] text-text hover:bg-accent/10"
        >
          »
        </button>
        <button
          onClick={onNew}
          title="New chat"
          aria-label="New chat"
          className="grid h-9 w-9 place-items-center rounded-lg bg-gradient-to-br from-accent to-accent-strong text-accent-ink font-bold"
        >
          +
        </button>
        <div className="mt-auto flex flex-col items-center gap-2 pb-1">
          <div
            aria-hidden
            title={user?.name || user?.email || ""}
            className="grid h-8 w-8 place-items-center rounded-full bg-card-raised text-xs font-bold text-text"
          >
            {(user?.name || user?.email || "?").slice(0, 1).toUpperCase()}
          </div>
          <button
            onClick={logout}
            title="Sign out"
            aria-label="Sign out"
            className="grid h-8 w-8 place-items-center rounded-lg border border-line text-muted hover:border-danger hover:text-rose-300"
          >
            ⎋
          </button>
        </div>
      </aside>
    );
  }

  const containerClass = [
    "flex flex-col overflow-hidden border-r border-line bg-surface/90 min-w-0",
    // Desktop: visible by default.
    "hidden lg:flex",
    // Mobile: slide-over when mobileOpen is true.
    mobileOpen ? "!flex fixed inset-y-0 left-0 z-40 w-[85%] max-w-[320px] shadow-[0_0_40px_rgba(0,0,0,.5)]" : "",
  ].join(" ");

  return (
    <>
      {mobileOpen && (
        <div
          aria-hidden
          onClick={onCloseMobile}
          className="fixed inset-0 z-30 bg-black/50 backdrop-blur-sm lg:hidden"
        />
      )}
      <aside className={containerClass} aria-label="Conversations">
        <div className="flex items-center gap-2 border-b border-line p-3.5">
          <button className="btn-primary flex-1 py-2.5 text-sm" onClick={onNew}>
            + New chat
          </button>
          {onToggleCollapse && (
            <button
              onClick={onToggleCollapse}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
              className="hidden lg:grid h-9 w-9 place-items-center rounded-lg border border-line bg-white/[.02] text-text hover:bg-accent/10"
            >
              «
            </button>
          )}
          {mobileOpen && (
            <button
              onClick={onCloseMobile}
              aria-label="Close menu"
              className="lg:hidden grid h-9 w-9 place-items-center rounded-lg border border-line bg-white/[.02] text-text"
            >
              ✕
            </button>
          )}
        </div>

        <div className="border-b border-line/60 p-2.5">
          <label className="relative block">
            <span className="sr-only">Search conversations</span>
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search conversations"
              className="w-full rounded-lg border border-line bg-bg px-3 py-2 pr-8 text-sm text-text placeholder:text-muted/80 focus:border-accent/60 focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                aria-label="Clear search"
                className="absolute right-2 top-1/2 -translate-y-1/2 text-muted hover:text-text"
              >
                ✕
              </button>
            )}
          </label>
        </div>

        <div
          className="scrollbar-slim flex-1 overflow-y-auto px-1.5 py-2"
          aria-label="Chat history"
        >
          {loading && <div className="px-3 py-2 text-xs text-muted">Loading…</div>}
          {!loading && conversations.length === 0 && (
            <div className="px-3 py-2 text-xs text-muted">No conversations yet</div>
          )}
          {!loading && conversations.length > 0 && filtered.length === 0 && (
            <div className="px-3 py-2 text-xs text-muted">No matches for "{query}"</div>
          )}
          {grouped.map(([label, items]) => (
            <div key={label} className="mb-2">
              <div className="px-2.5 pb-1 pt-2 text-[0.65rem] font-semibold uppercase tracking-wider text-muted/80">
                {label}
              </div>
              {items.map((c) => {
                const active = c.id === currentId;
                return (
                  <div
                    key={c.id}
                    className={`group mb-0.5 flex items-stretch rounded-lg transition ${
                      active ? "bg-accent/15" : "hover:bg-accent/5"
                    }`}
                  >
                    <button
                      onClick={() => onSelect(c.id)}
                      className="flex-1 overflow-hidden text-ellipsis whitespace-nowrap px-2.5 py-2 text-left text-sm text-text"
                      title={c.title}
                    >
                      {c.title}
                    </button>
                    <button
                      onClick={() => onDelete(c.id)}
                      title="Delete conversation"
                      aria-label={`Delete ${c.title}`}
                      className="px-2.5 text-lg text-muted opacity-0 transition hover:text-danger group-hover:opacity-100 focus:opacity-100"
                    >
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          ))}
        </div>

        <div className="flex flex-col gap-2.5 border-t border-line p-3.5">
          <div className="flex items-center gap-2.5">
            <div
              aria-hidden
              className="grid h-9 w-9 flex-none place-items-center rounded-full bg-card-raised text-sm font-bold text-text"
            >
              {(user?.name || user?.email || "?").slice(0, 1).toUpperCase()}
            </div>
            <div className="min-w-0 flex-1 text-xs">
              <strong className="block truncate text-text">{user?.name}</strong>
              <small className="block truncate text-muted">{user?.email}</small>
            </div>
          </div>
          <button
            onClick={logout}
            className="rounded-lg border border-line bg-transparent px-2.5 py-1.5 text-xs font-semibold text-text transition hover:border-danger hover:bg-rose-500/10 hover:text-rose-300"
          >
            Sign out
          </button>
        </div>
      </aside>
    </>
  );
}
