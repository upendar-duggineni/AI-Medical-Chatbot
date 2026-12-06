import {
  clearTokens,
  getAccessToken,
  getRefreshToken,
  setTokens,
} from "./lib/tokens.js";

const BASE = import.meta.env.VITE_API_BASE || "";

let refreshingPromise = null;

async function doRefresh() {
  const refresh_token = getRefreshToken();
  if (!refresh_token) throw new Error("No refresh token");

  const res = await fetch(`${BASE}/api/auth/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token }),
  });
  if (!res.ok) throw new Error("Refresh failed");
  const data = await res.json();
  setTokens(data);
  return data.access_token;
}

async function request(path, { method = "GET", body, auth = true } = {}) {
  const headers = { "Content-Type": "application/json" };
  const token = auth ? getAccessToken() : null;
  if (token) headers.Authorization = `Bearer ${token}`;

  const init = { method, headers };
  if (body !== undefined) init.body = JSON.stringify(body);

  let res;
  try {
    res = await fetch(`${BASE}${path}`, init);
  } catch {
    const err = new Error("Can't reach the server. Is the backend running?");
    err.offline = true;
    throw err;
  }

  // Auto-refresh once on 401 for authenticated requests.
  if (res.status === 401 && auth && token) {
    try {
      refreshingPromise = refreshingPromise || doRefresh();
      const newToken = await refreshingPromise;
      refreshingPromise = null;
      headers.Authorization = `Bearer ${newToken}`;
      res = await fetch(`${BASE}${path}`, { ...init, headers });
    } catch {
      refreshingPromise = null;
      clearTokens();
      const err = new Error("Session expired. Please sign in again.");
      err.unauthorized = true;
      throw err;
    }
  }

  if (res.status === 204) return null;

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    let detail = "Something went wrong. Please try again.";
    if (typeof data.detail === "string") detail = data.detail;
    else if (res.status === 422) detail = "Please check your input.";
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return data;
}

// Auth
export const signup = (email, password, name) =>
  request("/api/auth/signup", { method: "POST", body: { email, password, name }, auth: false });

export const login = (email, password) =>
  request("/api/auth/login", { method: "POST", body: { email, password }, auth: false });

export const fetchMe = () => request("/api/auth/me");

// Chat
export const sendMessage = (message, conversationId) =>
  request("/api/agent/chat", {
    method: "POST",
    body: { message, conversation_id: conversationId || null },
  });

export const getStatus = () => request("/api/ask/status", { auth: false });

// History
export const listConversations = () => request("/api/conversations");
export const getConversation = (id) => request(`/api/conversations/${id}`);
export const deleteConversation = (id) =>
  request(`/api/conversations/${id}`, { method: "DELETE" });

// Nearby hospitals
export const findNearbyHospitals = (lat, lon, { radius = 5000, limit = 20, minResults = 10 } = {}) =>
  request(
    `/api/nearby/hospitals?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}` +
      `&radius=${radius}&limit=${limit}&min_results=${minResults}`,
    { auth: false },
  );

// Medication info
export const lookupMedication = (name) =>
  request(`/api/medication?name=${encodeURIComponent(name)}`, { auth: false });
