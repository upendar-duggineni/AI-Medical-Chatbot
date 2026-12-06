import { useEffect, useState } from "react";
import { findNearbyHospitals } from "../api.js";

function distanceLabel(m) {
  if (m == null) return "";
  if (m < 1000) return `${m} m`;
  return `${(m / 1000).toFixed(1)} km`;
}

function hostOf(url) {
  try {
    return new URL(url).host.replace(/^www\./, "");
  } catch {
    return "";
  }
}

export default function NearbyHospitalsModal({ onClose }) {
  const [state, setState] = useState({ phase: "locating" });
  const [coords, setCoords] = useState(null);

  useEffect(() => {
    if (!navigator.geolocation) {
      setState({ phase: "error", message: "Your browser doesn't support geolocation." });
      return;
    }
    navigator.geolocation.getCurrentPosition(
      async ({ coords }) => {
        setCoords(coords);
        setState({ phase: "loading" });
        try {
          const data = await findNearbyHospitals(coords.latitude, coords.longitude);
          setState({
            phase: "ready",
            results: data.results || [],
            radiusMeters: data.radius_m,
            withWebsite: data.with_website || 0,
            overpassAvailable: data.overpass_available !== false,
            mapsUrl: data.google_maps_url,
          });
        } catch (err) {
          setState({
            phase: "ready",
            results: [],
            backendError: err.message || "Hospital lookup service unavailable.",
          });
        }
      },
      (err) => {
        const messages = {
          1: "Location permission was denied. You can still open Google Maps directly.",
          2: "Could not determine your location. Try again outdoors or on Wi-Fi.",
          3: "Location request timed out.",
        };
        setState({ phase: "error", message: messages[err.code] || "Could not get your location." });
      },
      { enableHighAccuracy: false, timeout: 10000, maximumAge: 60000 },
    );
  }, []);

  const mapsFallback =
    state.mapsUrl ||
    (coords
      ? `https://www.google.com/maps/search/hospitals/@${coords.latitude},${coords.longitude},14z`
      : null);

  return (
    <div
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-2xl border border-line bg-surface p-5 shadow-card"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-start justify-between">
          <div>
            <h2 className="font-display text-lg font-extrabold">Hospitals near you</h2>
            {state.phase === "ready" && state.results.length > 0 && (
              <p className="text-xs text-muted">
                {state.results.length} within {distanceLabel(state.radiusMeters)}
                {state.withWebsite > 0 && ` · ${state.withWebsite} with websites`}
              </p>
            )}
          </div>
          <button onClick={onClose} className="text-muted hover:text-text" aria-label="Close">
            ✕
          </button>
        </div>

        {state.phase === "locating" && (
          <p className="text-sm text-muted">Getting your location…</p>
        )}

        {state.phase === "loading" && (
          <p className="text-sm text-muted">Finding nearby hospitals and clinics…</p>
        )}

        {state.phase === "error" && (
          <>
            <p className="rounded-lg border border-rose-400/40 bg-rose-900/20 px-3 py-2 text-sm text-rose-200">
              {state.message}
            </p>
            <a
              href="https://www.google.com/maps/search/hospitals"
              target="_blank"
              rel="noreferrer"
              className="mt-3 inline-flex rounded-lg bg-gradient-to-br from-accent to-accent-strong px-4 py-2 font-bold text-accent-ink"
            >
              Open hospitals search in Google Maps
            </a>
          </>
        )}

        {state.phase === "ready" && (
          <>
            {state.backendError && (
              <p className="mb-3 rounded-lg border border-warn/40 bg-amber-900/20 px-3 py-2 text-xs text-amber-200">
                Enriched lookup is temporarily unavailable. You can still open the map directly:
              </p>
            )}

            {state.results.length === 0 && mapsFallback && (
              <a
                href={mapsFallback}
                target="_blank"
                rel="noreferrer"
                className="mb-4 inline-flex w-full items-center justify-center rounded-xl bg-gradient-to-br from-accent to-accent-strong px-4 py-2.5 font-bold text-accent-ink"
              >
                Open hospitals search in Google Maps →
              </a>
            )}

            {state.results.length > 0 && (
              <ol className="scrollbar-slim flex max-h-[60vh] flex-col gap-2 overflow-y-auto">
                {state.results.map((h, i) => {
                  const primary = h.primary_url || h.website || h.google_maps_url;
                  const hasWebsite = !!h.website;
                  return (
                    <li
                      key={`${h.name}-${i}`}
                      className="rounded-lg border border-line bg-card/70 p-3 transition hover:border-accent-strong"
                    >
                      <a
                        href={primary}
                        target="_blank"
                        rel="noreferrer"
                        className="group flex items-start justify-between gap-3"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <strong className="truncate text-sm text-text group-hover:text-accent">
                              {h.name}
                            </strong>
                            {h.emergency && (
                              <span className="shrink-0 rounded-md bg-rose-500/20 px-1.5 py-0.5 text-[0.65rem] font-bold text-rose-200">
                                ER
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-xs text-muted">
                            <span className="capitalize">{(h.kind || "facility").replace(/_/g, " ")}</span>
                            <span>·</span>
                            <span>{distanceLabel(h.distance_m)}</span>
                            {hasWebsite && (
                              <>
                                <span>·</span>
                                <span className="truncate text-accent">{hostOf(h.website)}</span>
                              </>
                            )}
                          </div>
                          {h.operator && h.operator !== h.name && (
                            <div className="mt-0.5 truncate text-xs text-muted">
                              Operator: {h.operator}
                            </div>
                          )}
                          {h.address && (
                            <div className="mt-0.5 truncate text-xs text-muted">{h.address}</div>
                          )}
                        </div>
                        <span
                          className={`shrink-0 rounded-md px-2 py-1 text-xs font-semibold ${
                            hasWebsite
                              ? "border border-accent/40 bg-accent/10 text-accent"
                              : "border border-line bg-card text-text"
                          }`}
                        >
                          {hasWebsite ? "Visit site" : "Open map"}
                        </span>
                      </a>

                      <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-line/40 pt-2 text-xs">
                        {h.phone && (
                          <a
                            href={`tel:${h.phone.replace(/\s+/g, "")}`}
                            className="rounded-md border border-emerald-400/40 bg-emerald-500/10 px-2 py-1 text-emerald-100"
                          >
                            Call
                          </a>
                        )}
                        <a
                          href={`https://www.google.com/search?q=${encodeURIComponent(
                            `${h.name}${h.address ? " " + h.address : ""} appointment online`,
                          )}`}
                          target="_blank"
                          rel="noreferrer"
                          title="Opens a Google search for this hospital's booking page"
                          className="rounded-md border border-sky-400/40 bg-sky-500/10 px-2 py-1 text-sky-100 hover:text-white"
                        >
                          Book appointment
                        </a>
                        {hasWebsite && (
                          <a
                            href={h.google_maps_url}
                            target="_blank"
                            rel="noreferrer"
                            className="rounded-md border border-line bg-card px-2 py-1 text-muted hover:text-text"
                          >
                            Also open in Maps
                          </a>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            )}

            {mapsFallback && state.results.length > 0 && (
              <a
                href={mapsFallback}
                target="_blank"
                rel="noreferrer"
                className="mt-3 inline-flex w-full items-center justify-center rounded-lg border border-line bg-card px-3 py-2 text-xs text-muted hover:text-text"
              >
                See all on Google Maps
              </a>
            )}
          </>
        )}

        <p className="mt-4 text-[0.7rem] leading-relaxed text-muted">
          In an emergency, call 112 first. Hospital data from OpenStreetMap contributors.
        </p>
      </div>
    </div>
  );
}
