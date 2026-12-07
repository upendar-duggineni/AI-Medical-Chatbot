# AI Medical Chatbot

A hybrid RAG-based medical question-answering system that grounds every answer in trusted MedlinePlus sources, runs deterministic safety rules before any model call, and presents a clean conversational UI with risk badges and cited sources.

🚀 **Live Demo:** [AI Medical Chatbot](https://ai-medical-chatbot-ojwx.vercel.app)

> General health information only. Not medical advice or a diagnosis.

---

## Architecture

```
+------------------+          +--------------------------+          +-------------------+
|   React + Vite   |  HTTP    |   FastAPI backend        |  calls   |   Gemini (LLM)    |
|   frontend       | -------> |   app/api  +  app/rag    | -------> |                   |
|   (chat UI)      |          |   safety -> retrieve ->  |          +-------------------+
|                  |          |   ground -> generate     |                  |
+------------------+          +--------------------------+                  |
                                       |                                    |
                                       |  (Phase 2+)                        |
                                       v                                    v
                               +---------------+                 +-------------------+
                               |   MongoDB     |                 |     Pinecone      |
                               | users / chats |                 |  vector store     |
                               +---------------+                 +-------------------+
```

Turn pipeline (every message):

```
GUARD (regex safety)  ->  UNDERSTAND (intent + profile)  ->
DECIDE (scope chip | follow-up | retrieve | assess)  ->
ANSWER (grounded + cited, scoped to the user's intent, length-budgeted)
```

Safety is deterministic and runs **before** the LLM, so emergency and crisis responses never depend on model behavior.

Info questions pass through a rules-based intent classifier
(`backend/app/rag/intent.py`). A bare topic ("diabetes") triggers one short
scoping question with six tappable chips; a scoped question ("symptoms of
dengue") skips the chips and answers directly. Each intent carries its own
word budget and format — see `INTENT_BUDGETS` in
`backend/app/core/system_prompt.py`.

---

## Project layout

```
AI-Medical-Chatbot/
├── backend/
│   ├── app/
│   │   ├── main.py             # FastAPI entrypoint (lifespan, routers, CORS)
│   │   ├── core/               # config (pydantic-settings) + security (JWT + bcrypt)
│   │   ├── db/                 # Motor client + repositories (users/conversations/messages)
│   │   ├── models/             # Pydantic request/response schemas
│   │   ├── api/
│   │   │   ├── auth.py         # signup / login / refresh / me
│   │   │   ├── history.py      # list / get / delete conversations
│   │   │   └── deps.py         # get_current_user dependency
│   │   ├── services/
│   │   │   └── llm.py          # Gemini wrapper + safety
│   │   └── rag/                # retrieval, safety, agent, tools (+ chat endpoint)
│   ├── data/processed/         # MedlinePlus corpus (JSONL)
│   ├── scripts/                # ingest / seed scripts
│   ├── tests/
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx             # BrowserRouter + AuthProvider
│   │   ├── main.jsx
│   │   ├── api.js              # fetch client with JWT + auto-refresh
│   │   ├── lib/tokens.js       # access + refresh token storage
│   │   ├── context/AuthContext.jsx
│   │   ├── components/         # Message, Sidebar, ProtectedRoute
│   │   └── pages/              # Login, Signup, Chat
│   ├── index.html
│   ├── vite.config.js
│   ├── package.json
│   ├── Dockerfile
│   ├── nginx.conf
│   └── .env.example
├── docker-compose.yml
└── README.md
```

---

## Local development (without Docker)

### 1. Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env         # then fill in GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000
```

API is live at http://127.0.0.1:8000. Interactive docs at http://127.0.0.1:8000/docs.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev server proxies `/api` to the FastAPI backend.

---

## Running with Docker Compose

```bash
cp backend/.env.example backend/.env       # fill in GEMINI_API_KEY
docker compose up --build
```

Services:

| Service   | URL                      |
|-----------|--------------------------|
| Frontend  | http://localhost:5173    |
| Backend   | http://localhost:8000    |
| MongoDB   | mongodb://localhost:27017 |

---

## Environment variables

See [`backend/.env.example`](backend/.env.example) for the full list. Key ones:

| Variable            | Purpose                                 |
|---------------------|-----------------------------------------|
| `GEMINI_API_KEY`    | Gemini LLM + embeddings                 |
| `GEMINI_MODEL`      | Primary model (default `gemini-3.8-flash`) |
| `ENABLE_RAG`        | Enable the `/api/agent/chat` RAG routes |
| `AGENT_POLICY`      | `rules` (default) or `llm`              |
| `RAG_LLM_INTENT`    | `true` (default) runs a Gemini fallback classifier only when the rules intent classifier returns `ambiguous`. Set to `false` to stay strictly rules-based. |
| `MONGO_URL`         | MongoDB connection string (Phase 2+)    |
| `JWT_SECRET`        | Access/refresh token signing (Phase 2+) |
| `PINECONE_API_KEY`  | Vector store (Phase 3+)                 |

---

## Roadmap

- [x] **Phase 1** — restructure into `backend/` + `frontend/`, Docker Compose, README
- [x] **Phase 2** — MongoDB-backed users + persistent chat history + JWT auth
- [x] **Phase 3** — Pinecone + Gemini embeddings (local MiniLM kept as fallback)
- [x] **Phase 4** — Tailwind UI refresh
- [x] **Phase 5** — Pytest coverage, GitHub Actions CI, deployment guide
- [x] **Phase 6** — Emergency panel, nearby hospitals, medication info lookup, triage card, query rewriting
- [x] **Phase 7a** — Drug knowledge sources: RxNorm, openFDA, Orange Book, query router, 4 new API endpoints
- [x] **Phase 7b** — Drug vectors upserted to Pinecone (77 MedlinePlus + 78 DailyMed), 48,990 Orange Book rows, namespace-aware retrieval
- [x] **Phase 8** — India knowledge: WHO fact sheets (244 vectors), curated CDSCO banned-drug list, UIP vaccination schedule, 12 Indian emergency numbers, India-context query routing
- [x] **Phase 9** — Intent-scoped answers: rules-based intent classifier, one-tap scoping chips (symptoms / causes / treatment / prevention / when-to-worry / self-care / summary), per-intent length budgets with a "want more on..." closer, and a tiny optional Gemini fallback for ambiguous phrasings

### India knowledge sources

Added for Indian users. Static data files under `backend/data/india/`, scraped
content under `who-factsheets` namespace in Pinecone.

| Source | License | What we use it for | How to refresh |
|---|---|---|---|
| **WHO fact sheets** (244 pages) | CC BY-NC-SA 3.0 IGO | Covers tropical diseases prevalent in India (dengue, chikungunya, kala-azar, TB, snake-bite). Routed in when India context is detected. | `python -m scripts.ingest_who_factsheets` then `python -m scripts.upsert_drug_vectors --source who` |
| **CDSCO banned-drug list** (curated subset) | Public domain | Flag Section 26A-prohibited drugs + Schedule H1 entries in chat replies. | Edit `backend/data/india/banned_drugs.json` |
| **UIP vaccination schedule** | Public domain (MoHFW) | Answer "when should my child get X vaccine" questions deterministically. | Edit `backend/data/india/vaccination_schedule.json` |
| **Indian emergency numbers** | Public domain | Surface 112 / 108 / 14416 / 1098 / 181 contextually. Shown by the frontend SOS panel. | Edit `backend/data/india/emergency_numbers.json` |

#### New endpoints

```
GET /api/india/emergency              → curated emergency numbers (112, 108, Tele-MANAS, etc.)
GET /api/india/banned?name=<q>        → CDSCO banned/Schedule H1 check for a drug
GET /api/india/banned/list            → full curated banned-drug + Schedule H1 list
GET /api/india/vaccination            → full UIP vaccination schedule
```

#### Chat response side-channels

`POST /api/agent/chat` now returns additional metadata on every reply:

- **`drug_route`** — how the query was classified (drug / disease / mixed), the Pinecone namespaces hit, and which drugs RxNorm resolved
- **`fda_recalls`** — active openFDA recalls for any drug mentioned
- **`india_banned`** — warnings when a mentioned drug is on the CDSCO banned list or Schedule H1
- **`india_emergency`** — top three Indian helplines surfaced when the query has India context

### Drug knowledge sources

Five free, government/public-domain data sources power medication questions.
None require an API key beyond what's already in `.env`.

| Source | License | What we use it for | How to refresh |
|---|---|---|---|
| **RxNorm** (NLM) | Public domain | Drug name normalization (brand ↔ generic ↔ ingredient). Cached on disk, 30-day TTL. | Automatic at query time; delete `backend/data/drug_cache/rxnorm/` to force refresh. |
| **MedlinePlus Drug Information** | Public domain | Patient-friendly drug summaries (uses, side effects, precautions). | `python -m scripts.ingest_medlineplus_drugs` |
| **DailyMed** (NLM/FDA) | Public domain | FDA structured product labels for the top-N most-prescribed drugs. | `python -m scripts.ingest_dailymed` (seed list: `data/top_drugs.txt`) |
| **openFDA** | Public domain | Real-time adverse-event reports and drug recalls. Used as a side-channel on chat replies. | Live API — no ingest. |
| **FDA Orange Book** | Public domain | Therapeutic-equivalence lookups (generic substitutes with matching strength). | `python -m scripts.load_orange_book` (downloads products.txt → SQLite) |

**Why these and not DrugBank / Micromedex / Lexicomp?** Licensing. The five above are
the Tier-1 free sources recommended by NLM. All ingests are idempotent and resumable
(checkpoints under `backend/data/drug_cache/`).

### New endpoints

```
GET /api/drugs/lookup?name=<q>              → RxNorm normalization (brand→generic)
GET /api/drugs/equivalents?ingredient=<q>   → Orange Book therapeutic equivalents
GET /api/drugs/recalls?name=<q>             → openFDA recalls
GET /api/drugs/adverse-events?name=<q>      → FAERS adverse-event reports
```

`/api/agent/chat` responses now include a `drug_route` field (how the query was
classified) and a `fda_recalls` side-channel the frontend can use to show a recall
banner when the user asks about a medication with active recalls.

### Ingesting MedlinePlus into Pinecone

```bash
cd backend
# Fill GEMINI_API_KEY + PINECONE_API_KEY in .env first.
python -m scripts.ingest_medlineplus --dry-run       # plan only
python -m scripts.ingest_medlineplus                 # full ingest (one-off)
```

Without `PINECONE_API_KEY`, `semantic_search` falls back to the local MiniLM
numpy index cached under `backend/data/semantic_cache/`.

---

## Testing

```bash
cd backend
pip install -r requirements-dev.txt
pytest -v
```

Coverage includes: safety rules, JWT + bcrypt, profile extraction, risk assessment, BM25 retrieval, and the auth + history REST APIs (Mongo mocked via `mongomock-motor`).

CI runs lint + tests on every push. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Deployment

See [DEPLOY.md](DEPLOY.md) for Docker Compose, Railway/Render + MongoDB Atlas, and separate-host setups.

## Attribution

Health information from [MedlinePlus.gov](https://medlineplus.gov/), U.S. National Library of Medicine.
