# Customer Support AI Agent — Setup & Run

## Prerequisites

- Python 3.10 or higher
- A free Groq API key → [console.groq.com](https://console.groq.com) (no credit card)

---

## Project Structure

```
project/
├── frontend/
│   └── index.html        ← open this in your browser
└── backend/
    ├── .env              ← put your API key here
    ├── requirements.txt
    ├── main.py           ← run this
    ├── config.py
    ├── agent/
    │   ├── __init__.py
    │   ├── graph.py
    │   ├── nodes.py
    │   └── runner.py
    ├── models/
    │   ├── __init__.py
    │   └── schemas.py
    └── utils/
        ├── __init__.py
        ├── llm_factory.py
        └── logger.py
```

---

## Step 1 — Get a Free Groq API Key

1. Go to [console.groq.com](https://console.groq.com)
2. Sign up (free, no credit card)
3. Navigate to **API Keys** → **Create API Key**
4. Copy the key (starts with `gsk_...`)

---

## Step 2 — Configure `.env`

Open `backend/.env` and set your key:

```env
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama-3.3-70b-versatile
LLM_PROVIDER=groq
```

> ⚠️ Do not use `llama3-70b-8192` — it has been decommissioned by Groq.

---

## Step 3 — Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

---

## Step 4 — Start the Backend

```bash
# from inside the backend/ folder
python main.py
```

You should see:
```
==================================================
  Customer Support AI Agent
  http://localhost:8000/docs
==================================================
INFO  | main | Starting up — pre-compiling LangGraph...
INFO  | main | Ready.
```

---

## Step 5 — Open the Frontend

Open `frontend/index.html` directly in your browser (double-click or `File → Open`).

- Make sure the **API URL** field at the top right shows `http://localhost:8000`
- The status indicator should turn **green** when the backend is reachable

---

## Step 6 — Test

Use the quick-test buttons in the sidebar, or type your own message. Example:

```
My order #1234 hasn't arrived in 10 days and I'm very frustrated!
```

---

## API Testing (optional)

```bash
# Health check
curl http://localhost:8000/health

# Send a message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "I want a refund for my broken laptop stand."}'
```

Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'utils'` | Make sure you're running `python main.py` from **inside** the `backend/` folder |
| `model_decommissioned` | Change `GROQ_MODEL` in `.env` to `llama-3.3-70b-versatile` |
| `No API key found` | Set `GROQ_API_KEY` in `backend/.env` |
| Frontend shows "Backend offline" | Backend is not running, or the API URL is wrong |
| `ModuleNotFoundError: No module named 'langgraph'` | Run `pip install -r requirements.txt` again |