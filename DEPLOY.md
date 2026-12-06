# Deployment Guide

Three ways to ship this project, in increasing complexity:

1. **Local Docker Compose** — one machine, one command
2. **Managed Mongo (Atlas) + hosted backend** — Railway, Render, or Fly.io
3. **Separate backend + frontend hosts** — backend on a PaaS, frontend on Vercel/Netlify

Pick based on who needs to reach it.

---

## 1. Local Docker Compose (recommended for demos)

Spins up MongoDB, FastAPI backend and the built frontend behind nginx.

```bash
cp backend/.env.example backend/.env
# Fill in: GEMINI_API_KEY, JWT_SECRET (>= 32 chars), optionally PINECONE_API_KEY
docker compose up --build
```

| Service   | URL                        |
|-----------|----------------------------|
| Frontend  | http://localhost:5173      |
| Backend   | http://localhost:8000      |
| MongoDB   | mongodb://localhost:27017  |

First boot creates the `medchat` database and indexes automatically.

To seed Pinecone (one-off, after setting `PINECONE_API_KEY`):

```bash
docker compose exec backend python -m scripts.ingest_medlineplus
```

---

## 2. Backend on Railway/Render + MongoDB Atlas (recommended for sharing)

### a. MongoDB Atlas (free M0 tier)

1. Create a free M0 cluster at <https://cloud.mongodb.com/>.
2. Under **Network Access**, add `0.0.0.0/0` (or your host's egress IP).
3. Under **Database Access**, create a user.
4. Copy the SRV connection string (`mongodb+srv://user:pass@cluster0.xxx.mongodb.net/?retryWrites=true&w=majority`).

### b. Backend

**Railway**

1. `railway init` in the repo root, select the `backend/` folder.
2. Add env vars in the dashboard:
   - `MONGO_URL` = the Atlas SRV string
   - `MONGO_DB` = `medchat`
   - `GEMINI_API_KEY`
   - `JWT_SECRET` (long random string)
   - `FRONTEND_URL` = your deployed frontend URL
   - optional: `PINECONE_API_KEY`, `EMBEDDING_DIM=768`
3. Deploy. Railway reads `backend/Dockerfile`.

**Render**

Same idea: new **Web Service**, pick `backend/` as the root, Docker build, set the same env vars. Set the health-check path to `/api/health`.

### c. Frontend

Any static host works. The frontend reads `VITE_API_BASE` at build time.

**Vercel / Netlify**

1. New project, point at the `frontend/` directory.
2. Build command: `npm run build`
3. Output dir: `dist`
4. Env var: `VITE_API_BASE=https://your-backend.example.com`

### d. Pinecone (optional)

If you want hosted vector retrieval instead of the local MiniLM fallback:

```bash
# Locally, with .env pointing at Atlas and PINECONE_API_KEY set
python -m scripts.ingest_medlineplus
```

The index is created serverless on first run (AWS `us-east-1` by default; change via `PINECONE_CLOUD` + `PINECONE_REGION`).

---

## Required environment variables

| Variable             | Who needs it                | Notes                                                                 |
|----------------------|-----------------------------|-----------------------------------------------------------------------|
| `GEMINI_API_KEY`     | backend                     | Get at <https://aistudio.google.com/apikey>                           |
| `GEMINI_MODEL`       | backend                     | Defaults to `gemini-2.0-flash`                                        |
| `JWT_SECRET`         | backend                     | **32+ random chars.** Rotate = invalidates all sessions.              |
| `MONGO_URL`          | backend                     | `mongodb://host:27017` or Atlas SRV                                   |
| `MONGO_DB`           | backend                     | Defaults to `medchat`                                                 |
| `FRONTEND_URL`       | backend                     | Added to CORS allow-list                                              |
| `PINECONE_API_KEY`   | backend (optional)          | Enables hosted vector retrieval                                       |
| `PINECONE_INDEX`     | backend (optional)          | Default `medchat-medlineplus`                                         |
| `EMBEDDING_DIM`      | backend (optional)          | `768` for Gemini `text-embedding-004`                                 |
| `VITE_API_BASE`      | frontend (build-time)       | Omit for local dev (Vite proxies `/api`); set for separate-host prod. |

---

## Smoke test after deploy

```bash
# 1. health
curl https://<backend>/api/health
# -> {"status":"ok"}

# 2. public RAG status
curl https://<backend>/api/ask/status
# -> {"ready":true,"chunks":2666,"topics":1016,"llm_configured":true}

# 3. signup + chat
curl -X POST https://<backend>/api/auth/signup \
  -H "Content-Type: application/json" \
  -d '{"email":"you@example.com","password":"hunter22!","name":"You"}'
```

---

## Operational notes

- **Agent session TTL** is 2 hours in memory. Full chat history still lives in Mongo; the in-memory state only governs symptom tracking inside an active case.
- **Semantic cache** (`backend/data/semantic_cache/`) is rebuilt on first query if missing. In a container this means ~30s of CPU embedding on first boot without Pinecone.
- **Secrets** — never commit `.env`. The repo's `.gitignore` already excludes it; double-check before pushing.
- **CORS** — only origins in `FRONTEND_URL` (plus localhost:5173) are allowed. Set it before frontend deployment.
