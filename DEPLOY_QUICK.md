# Quick Deploy — Vercel (frontend) + Render (backend)

## 1. Backend to Render

1. Push this repo to GitHub.
2. Render → **New +** → **Blueprint** → connect the repo.
3. Render reads `render.yaml` and creates the service `ai-medical-chatbot-api`.
4. First deploy will fail/503 — that's expected. Open **Environment** and set the three secrets marked `sync: false`:
   - `MONGO_URL` — your Atlas SRV string (`mongodb+srv://...`).
   - `GEMINI_API_KEY` — your Google AI Studio key.
   - `PINECONE_API_KEY` — your Pinecone key.
   - `FRONTEND_URL` — fill AFTER step 2 below with your Vercel URL.
5. `JWT_SECRET` is auto-generated. Leave it.
6. Redeploy. The service should come up at `https://ai-medical-chatbot-api.onrender.com`.
7. In MongoDB Atlas → **Network Access** add `0.0.0.0/0` (open; your Atlas password protects you) or Render's egress IPs.

## 2. Frontend to Vercel

1. Vercel → **Add New** → **Project** → import the same repo.
2. **Root Directory**: `frontend`. Framework preset: **Vite**.
3. Vercel reads `frontend/vercel.json` for build + rewrites. No env vars needed — the config proxies `/api/*` to Render, so CORS is a non-issue.
4. Deploy. You get a URL like `https://your-project.vercel.app`.

## 3. Wire the two together

1. Copy the Vercel URL. Go back to Render → **Environment** → set `FRONTEND_URL` to that Vercel URL. Redeploy backend.
2. If your Render service name is not `ai-medical-chatbot-api`, edit `frontend/vercel.json` → `rewrites[0].destination` to match your real Render URL, commit, Vercel redeploys.

## 4. Before you share the URL

- [ ] Rotated the three leaked keys (Atlas password, Gemini, Pinecone).
- [ ] `backend/.env.example` has only placeholders, no real values.
- [ ] `JWT_SECRET` in Render is the auto-generated one, not the `.env` test value.
- [ ] Atlas Network Access allows Render.
- [ ] Hit `https://your-project.vercel.app` and run through signup → chat → nearby hospitals.

## Rough free-tier limits to know about

- Render free: service sleeps after 15 min of no traffic; first request takes ~30 s to wake. Health check (`/api/ask/status`) keeps it warmer.
- Vercel hobby: 100 GB bandwidth/month, plenty for a demo.
- Atlas M0: 512 MB storage, shared cluster.
- Pinecone serverless: 1 free index.
- Gemini free tier: see Google AI Studio for current limits.
