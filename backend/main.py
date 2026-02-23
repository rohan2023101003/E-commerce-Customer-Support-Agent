"""
main.py  —  FastAPI entry point.
Run from the backend/ folder:  python main.py
"""
import sys
import os

# ── Make sure backend/ is always on sys.path ──────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
# ─────────────────────────────────────────────────────────────────────────

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from utils.logger import setup_logger
from utils.llm_factory import get_provider_info
from models.schemas import ChatRequest, ChatResponse, HealthResponse
from agent.runner import run_agent
from agent.graph import get_graph

logger   = setup_logger("main")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — pre-compiling LangGraph...")
    get_graph()
    logger.info("Ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title       = "Customer Support AI Agent",
    description = "LangGraph + Groq LLM powered support agent",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


@app.get("/")
async def root():
    return {"status": "running", "docs": "/docs", "chat": "POST /chat"}


@app.get("/health", response_model=HealthResponse)
async def health():
    info = get_provider_info()
    return HealthResponse(status="healthy", llm_provider=info["provider"], model=info["model"])


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(400, "Message cannot be empty")
    return await run_agent(req.message, req.conversation_id)


@app.get("/categories")
async def categories():
    from models.schemas import IssueCategory, Priority, SentimentLabel
    return {
        "categories": [c.value for c in IssueCategory],
        "priorities":  [p.value for p in Priority],
        "sentiments":  [s.value for s in SentimentLabel],
    }


if __name__ == "__main__":
    import uvicorn
    print(f"\n{'='*50}")
    print(f"  Customer Support AI Agent")
    print(f"  http://localhost:{settings.app_port}/docs")
    print(f"{'='*50}\n")
    uvicorn.run("main:app", host=settings.app_host, port=settings.app_port,
                reload=settings.app_debug, log_level="info")
