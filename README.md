# AI Q&A Backend – FastAPI + Google Gemini

An AI-powered question-answering application pairing a modern React **AI Q&A Assistant** frontend with a Python **FastAPI** backend connected to the **Google Gemini API**.

---

## 1. Project Architecture

```
┌────────────────────────────────────────┐
│ React Frontend (/qa-assistant)         │
│ - Large question composer              │
│ - Session conversation history (RAM)   │
│ - Formatted Markdown & code rendering  │
│ - Copy answer & Clear session controls │
└──────────────────┬─────────────────────┘
                   │ HTTPS / JSON (no API keys in browser)
                   ▼
┌────────────────────────────────────────┐
│ Backend API Layer                      │
│  • Local / VS Code: FastAPI (Python)   │
│  • AI Studio Preview: Express proxy    │
│                                        │
│  GET  /api/health   -> liveness check  │
│  GET  /api/models   -> safe metadata   │
│  POST /api/ask      -> validated Q&A   │
│                                        │
│  Safeguards:                           │
│  - Pydantic / strict input validation  │
│  - Sliding-window IP rate throttling   │
│  - Configurable request timeouts       │
│  - Structured JSON response validation │
└──────────────────┬─────────────────────┘
                   │ Server-side GEMINI_API_KEY only
                   ▼
┌────────────────────────────────────────┐
│ Google Gemini API                      │
│  Primary:  gemini-3.5-flash-lite       │
│  Fallback: gemini-3.1-flash-lite       │
└────────────────────────────────────────┘
```

### AI Studio Runtime Note

Google AI Studio's managed container runs **Node.js + Express + Vite** on port `3000` (with minimal `python3` stdlib only and without `pip`/`fastapi`/`uvicorn` installed).  
To ensure a cleanly separated backend and a live preview without altering the existing AI Career Advisor app or its Firebase database:

1. **`ai-qa-backend/`** contains the complete, standalone Python **FastAPI + `google-genai`** backend and `pytest` suite for local execution and VS Code development.
2. **The live Express server (`server.ts`)** exposes the matching `GET /api/health`, `GET /api/models`, and `POST /api/ask` endpoints so **`/qa-assistant`** works end-to-end against the real Gemini API inside AI Studio immediately.

---

## 2. Folder Structure

```text
ai-qa-backend/
├── app/
│   ├── __init__.py
│   ├── config.py             # Env-based settings (GEMINI_API_KEY, model, timeout, limits)
│   ├── gemini_service.py     # Official google-genai SDK integration & error mapping
│   ├── main.py               # FastAPI app, routes, CORS, security headers, handlers
│   ├── rate_limiter.py       # Sliding-window IP request throttling
│   └── schemas.py            # Pydantic v2 request, response, and Gemini JSON schemas
├── tests/
│   ├── test_api.py           # Pytest suite with mocked Gemini SDK responses
│   └── test_rate_limiter_stdlib.py
├── .env.example              # Server-side environment variable template
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

Frontend & live preview integration files in the workspace root:
- `src/pages/AIQaAssistantPage.tsx` — Standalone **AI Q&A Assistant** UI mounted at `/qa-assistant`
- `src/utils/qaBackend.ts` — Shared TypeScript request/response validation, error classifier, and rate limiter
- `tests/qaAssistantApi.test.ts` — Automated tests for `/api/health`, `/api/models`, and `/api/ask`

---

## 3. Installation Instructions (VS Code / Local Python)

```bash
cd ai-qa-backend
python3 -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## 4. Environment Variable Setup

Copy `.env.example` to `.env` inside `ai-qa-backend/`:

```bash
cp .env.example .env
```

Set your server-side variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key read strictly on the server |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.1-flash-lite` | Fallback model when primary fails transiently |
| `REQUEST_TIMEOUT_SECONDS` | `28.0` | Upstream Gemini request timeout in seconds |
| `MAX_QUESTION_LENGTH` | `2000` | Maximum allowed question character length |
| `RATE_LIMIT_MAX_REQUESTS` | `15` | Requests allowed per window per client |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding-window duration in seconds |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Comma-separated allowed browser origins |

> Never commit `.env` or place `GEMINI_API_KEY` in frontend code, `localStorage`, or Firestore.

---

## 5. How to Run the Backend

From `ai-qa-backend/` (with virtual environment activated and `GEMINI_API_KEY` exported or in `.env`):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs will be available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## 6. How to Run the Frontend

From the workspace root:

```bash
npm install
npm run dev
```

Open **`http://localhost:3000/qa-assistant`** in your browser.  
If running the standalone Python backend on port `8000` separately in VS Code with a standalone Vite dev server, configure Vite's `/api` proxy to forward to `http://127.0.0.1:8000`.

---

## 7. API Endpoint Documentation

### `GET /api/health`
Returns backend health status.

**Response (`200 OK`)**:
```json
{
  "ok": true,
  "status": "healthy",
  "service": "ai-qa-backend",
  "version": "1.0.0",
  "timestamp": "2026-12-17T15:00:00+00:00"
}
```

### `GET /api/models`
Returns configured Gemini provider metadata without exposing API keys or secrets.

**Response (`200 OK`)**:
```json
{
  "provider": "Google Gemini",
  "configured": true,
  "primaryModel": "gemini-3.5-flash-lite",
  "fallbackModels": ["gemini-3.1-flash-lite"],
  "timeoutSeconds": 28.0,
  "maxQuestionLength": 2000,
  "rateLimit": {
    "maxRequests": 15,
    "windowSeconds": 60
  }
}
```

### `POST /api/ask`
Accepts a validated question (and optional recent session turns) and returns a structured, validated Gemini answer.

**Request Body (`application/json`)**:
```json
{
  "question": "How does FastAPI validate incoming JSON payloads?",
  "history": [
    { "role": "user", "text": "What is Pydantic?" },
    { "role": "assistant", "text": "Pydantic is a Python data validation library." }
  ]
}
```

**Response (`200 OK`)**:
```json
{
  "requestId": "qa-8f3c21b04a12",
  "question": "How does FastAPI validate incoming JSON payloads?",
  "answer": "FastAPI uses Pydantic v2 models declared in endpoint signatures...",
  "summary": "FastAPI automatically validates request bodies via Pydantic type annotations.",
  "keyPoints": [
    "Validates types and constraints before handler execution",
    "Returns structured HTTP 422 responses on validation errors"
  ],
  "followUpQuestions": [
    "How do custom Pydantic field validators work?"
  ],
  "modelUsed": "gemini-3.5-flash-lite",
  "latencyMs": 740,
  "tokenUsage": {
    "inputTokens": 42,
    "outputTokens": 118,
    "totalTokens": 160
  }
}
```

**Error Status Codes**:
- `400` / `422` — Empty, whitespace-only, oversized (`> 2000` chars), or malformed JSON input
- `429` — Client rate limit exceeded or upstream Gemini quota exceeded (includes `Retry-After`)
- `502` — Upstream Gemini response was empty or failed schema validation
- `503` — Missing server `GEMINI_API_KEY` or temporary upstream service unavailability
- `504` — Upstream Gemini request exceeded configured timeout

---

## 8. Testing Instructions

### Python FastAPI Tests (Local / VS Code)

```bash
cd ai-qa-backend
pytest -v
```

`tests/test_api.py` uses mocked `google-genai` responses (no live API quota consumed) to verify:
1. Health endpoint (`GET /api/health`)
2. Model info endpoint secret safety (`GET /api/models`)
3. Valid question requests & Gemini success
4. Empty / whitespace-only questions
5. Invalid / oversized / unexpected input fields
6. Gemini API timeout (`504`)
7. Gemini quota exceeded (`429`)
8. Malformed Gemini JSON responses (`502`)
9. Missing `GEMINI_API_KEY` (`503`)
10. Request throttling (`429`)

### Stdlib Rate Limiter Check (Runs anywhere Python 3.11+ is installed)

```bash
cd ai-qa-backend
python3 -m unittest tests/test_rate_limiter_stdlib.py -v
```

### Live Preview API & Validation Tests (Node.js / Express)

```bash
npx tsx --test tests/*.test.ts
```

---

## 9. Deployment Instructions

### Option A: Container / Cloud Run (FastAPI Backend)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
```

Configure secrets (`GEMINI_API_KEY`, `CORS_ORIGINS`, `GEMINI_MODEL`) via your cloud platform's Secret Manager / environment configuration—never bake `.env` into the container image.

### Option B: AI Studio / Express + Vite Build

```bash
npm run build
npm start
```
