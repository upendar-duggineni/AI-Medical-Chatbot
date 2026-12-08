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

Phase 11 info-mode turns run through a compiled LangGraph:

```
         START
           |
        [safety]  --emergency/dose--> END
           |
         [scope]  --out_of_scope/howto--> END
           |
        [classify]            (intent + topic)
           |
     [tool_selector]          (drugs | who | medlineplus)
           |
        [retrieve]
           |
       [filter_hits]
         /       \
   hits/          \empty
       v           v
   [ground]   [web_fallback]
      |             |
     END           END
```

The tool_selector reads the drug router + India context, the web_fallback
is a last-resort trusted-domain search, and the ground node sees the recent
transcript so follow-ups keep context. Every non-error reply carries a
`reference_source` label alongside the citation list.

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
| `ENABLE_WEB_SEARCH` | Enable the Phase 10 web-search fallback (default `true`) |
| `WEB_SEARCH_PROVIDER` | `auto` (default), `tavily`, or `duckduckgo` |
| `TAVILY_API_KEY`    | Tavily search API key (optional; falls back to DuckDuckGo) |
| `WEB_SEARCH_TRUSTED_DOMAINS` | Comma-separated allow-list override. Empty = built-in medical list. |
| `AGENT_ORCHESTRATOR` | `graph` (Phase 11 default) or `legacy` (previous if/else loop) |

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
- [x] **Phase 10** — Agentic web-search fallback: when every local RAG source misses, the bot reaches for a trusted-domain web search (Tavily when `TAVILY_API_KEY` is set; keyless DuckDuckGo otherwise) restricted to a curated medical allow-list (MedlinePlus, WHO, CDC, NHS, FDA + Indian authorities NHP, MoHFW, ICMR, CDSCO, AIIMS). Hits are grounded by Gemini and cited the same way as RAG answers. Toggle with `ENABLE_WEB_SEARCH`.
- [x] **Phase 11** — **LangGraph orchestration.** One compiled graph drives every info-mode turn with named nodes: `safety → scope → classify → tool_selector → retrieve → filter_hits → {ground | web_fallback}`. The graph gives three guarantees: (a) it **selects the appropriate external tool** per query (MedlinePlus / MedlinePlus Drugs + DailyMed / WHO fact sheets / trusted web); (b) every answer carries a `reference_source` label and a citation list — **reliable references**; (c) the rolling transcript (`session.recent_turns`) is threaded into the grounding prompt so follow-ups like "and causes?" or "how about prevention?" resolve against the prior topic — **conversation context**. Toggle with `AGENT_ORCHESTRATOR=graph` (default) / `legacy`.
- [x] **Phase 12** — **NHP India + ICMR knowledge sources.** When the drug router detects India context, the graph's `retrieve` node additionally searches two curated Government of India catalogs and merges their hits ahead of WHO + MedlinePlus so the LLM grounds on India-specific guidance first: **NHP India** (18 common Indian conditions: dengue, chikungunya, malaria, TB, typhoid, dehydration/ORS, snake bite, rabies/PEP, pneumonia, diabetes, hypertension, anemia, depression, COVID-19, heat stroke, COPD, hep A, hep B) and **ICMR** (10 national guidelines: ICMR-INDIAB diabetes thresholds, NPCDCS hypertension, AMR stewardship, NTEP TB, rabies PEP, snake-bite protocol, Anaemia Mukt Bharat, Mental Healthcare Act, cancer screening, ICMR-NIN dietary guidelines 2024). Two new lookup endpoints: `GET /api/india/nhp?name=<q>` and `GET /api/india/icmr?name=<q>`.

### India knowledge sources

Added for Indian users. Static data files under `backend/data/india/`, scraped
content under `who-factsheets` namespace in Pinecone.

| Source | License | What we use it for | How to refresh |
|---|---|---|---|
| **WHO fact sheets** (244 pages) | CC BY-NC-SA 3.0 IGO | Covers tropical diseases prevalent in India (dengue, chikungunya, kala-azar, TB, snake-bite). Routed in when India context is detected. | `python -m scripts.ingest_who_factsheets` then `python -m scripts.upsert_drug_vectors --source who` |
| **NHP India condition catalog** (18 topics, Phase 12) | GoI open data | Curated patient-facing summaries from `nhp.gov.in` for conditions common in India (dengue, TB, diabetes, hypertension, snake bite, rabies, dehydration/ORS, COVID-19, heat stroke, anemia, …). Routed in and merged ahead of WHO/MedlinePlus when India context is detected. | Edit `backend/data/india/nhp_conditions.json` |
| **ICMR guidelines catalog** (10 guidelines, Phase 12) | GoI open data | Curated summaries of ICMR / NCDC / MoHFW national guidelines (ICMR-INDIAB diabetes, NPCDCS hypertension, AMR stewardship, NTEP TB, snakebite protocol, Anaemia Mukt Bharat, Mental Healthcare Act 2017, population cancer screening, ICMR-NIN Dietary Guidelines 2024, National Rabies Control Programme). | Edit `backend/data/india/icmr_guidelines.json` |
| **CDSCO banned-drug list** (curated subset) | Public domain | Flag Section 26A-prohibited drugs + Schedule H1 entries in chat replies. | Edit `backend/data/india/banned_drugs.json` |
| **UIP vaccination schedule** | Public domain (MoHFW) | Answer "when should my child get X vaccine" questions deterministically. | Edit `backend/data/india/vaccination_schedule.json` |
| **Indian emergency numbers** | Public domain | Surface 112 / 108 / 14416 / 1098 / 181 contextually. Shown by the frontend SOS panel. | Edit `backend/data/india/emergency_numbers.json` |

#### New endpoints

```
GET /api/india/emergency              → curated emergency numbers (112, 108, Tele-MANAS, etc.)
GET /api/india/banned?name=<q>        → CDSCO banned/Schedule H1 check for a drug
GET /api/india/banned/list            → full curated banned-drug + Schedule H1 list
GET /api/india/vaccination            → full UIP vaccination schedule
GET /api/india/nhp?name=<q>           → search curated NHP India condition summaries   (Phase 12)
GET /api/india/nhp/list               → full NHP India condition catalog                (Phase 12)
GET /api/india/icmr?name=<q>          → search curated ICMR / NCDC guidelines           (Phase 12)
GET /api/india/icmr/list              → full ICMR guideline catalog                     (Phase 12)
```

#### Chat response side-channels

`POST /api/agent/chat` now returns additional metadata on every reply:

- **`drug_route`** — how the query was classified (drug / disease / mixed), the Pinecone namespaces hit, and which drugs RxNorm resolved
- **`fda_recalls`** — active openFDA recalls for any drug mentioned
- **`india_banned`** — warnings when a mentioned drug is on the CDSCO banned list or Schedule H1
- **`india_emergency`** — top three Indian helplines surfaced when the query has India context
- **`tools_tried`** — list of retrieval tools the LangGraph pipeline attempted this turn (e.g. `["medlineplus"]`, `["who", "web"]`)
- **`reference_source`** — human-readable label of the knowledge base that produced the answer (e.g. `"MedlinePlus (U.S. NLM)"`, `"WHO fact sheets"`, `"Trusted web (allow-listed medical sites)"`)
- **`orchestrator`** — `"graph"` on Phase 11 paths, legacy value otherwise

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
