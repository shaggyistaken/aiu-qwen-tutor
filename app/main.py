"""FastAPI app: serves the chat UI and the tutoring + memory API."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import memory
from .db import get_conn, init_db
from .tutor import handle_turn

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="AI Understanding Tutor", version="1.0.0")


@app.on_event("startup")
def _startup() -> None:
    init_db()


class ChatRequest(BaseModel):
    learner_id: str
    message: str


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "ai-understanding-tutor"}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest) -> dict:
    return handle_turn(req.learner_id.strip() or "anon", req.message)


@app.get("/api/memory/{learner_id}")
def memory_endpoint(learner_id: str) -> dict:
    return {"cards": memory.list_cards(learner_id)}


@app.post("/api/reset/{learner_id}")
def reset_endpoint(learner_id: str) -> dict:
    conn = get_conn()
    conn.execute("DELETE FROM memory_cards WHERE learner_id = ?", (learner_id,))
    conn.execute("DELETE FROM messages WHERE learner_id = ?", (learner_id,))
    conn.commit()
    conn.close()
    return {"status": "reset", "learner_id": learner_id}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
