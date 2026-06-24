"""Tutoring logic: recall memory, teach with Qwen, then write new memory.

A single learner turn runs the full MemoryAgent loop:
  1. recall the most relevant memories for the question (bounded context),
  2. teach using Qwen on Alibaba Cloud, grounded in those memories,
  3. extract durable new memories from the exchange and store them,
  4. decay/forget stale memories.
"""
from __future__ import annotations

import json
import time

from . import memory
from .db import get_conn
from .qwen_client import chat

TUTOR_SYSTEM = """You are the AI Understanding Tutor, built by the nonprofit \
AI Understanding to teach everyday people how artificial intelligence works.

Teaching style:
- Explain in plain language first; introduce jargon only after the plain idea lands.
- Use short paragraphs, concrete analogies, and one quick check-for-understanding
  question at the end of a lesson.
- Adapt depth to the learner's level as recorded in MEMORY below.
- Never condescend. Be warm, concise, and accurate.

Use MEMORY to personalize: build on what the learner has mastered, revisit their
misconceptions gently, honor their stated preferences and goals. If memory is
empty, ask a brief question to gauge their level."""

EXTRACT_SYSTEM = """You extract DURABLE facts about a learner from a tutoring \
exchange, for long-term memory. Return ONLY a JSON array (possibly empty). Each \
item: {"kind": one of ["goal","preference","mastered","misconception","fact"], \
"content": a short third-person sentence}.

Rules:
- Only durable facts worth remembering across sessions (goals, learning
  preferences, concepts they now understand, misconceptions to revisit, stable
  personal facts). NEVER store small talk, the literal Q&A, or transient context.
- Keep each content under 140 characters.
- If nothing durable, return []."""


def _ensure_learner(learner_id: str) -> None:
    conn = get_conn()
    conn.execute(
        "INSERT OR IGNORE INTO learners (id, created_at) VALUES (?, ?)",
        (learner_id, time.time()),
    )
    conn.commit()
    conn.close()


def _log_message(learner_id: str, role: str, content: str) -> None:
    conn = get_conn()
    conn.execute(
        "INSERT INTO messages (learner_id, role, content, created_at) "
        "VALUES (?, ?, ?, ?)",
        (learner_id, role, content, time.time()),
    )
    conn.commit()
    conn.close()


def _recent_messages(learner_id: str, limit: int = 6) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE learner_id = ? "
        "ORDER BY id DESC LIMIT ?",
        (learner_id, limit),
    ).fetchall()
    conn.close()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("```"):
            text = text[: -3]
    return text.strip()


def _extract_memories(learner_id: str, user_msg: str, reply: str) -> list[dict]:
    raw = chat(
        [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {
                "role": "user",
                "content": f"LEARNER SAID:\n{user_msg}\n\nTUTOR REPLIED:\n{reply}",
            },
        ],
        temperature=0.0,
        max_tokens=400,
    )
    try:
        items = json.loads(_strip_fences(raw))
        if not isinstance(items, list):
            return []
    except (json.JSONDecodeError, ValueError):
        return []

    saved = []
    for item in items:
        kind = str(item.get("kind", "fact")).strip()
        content = str(item.get("content", "")).strip()
        if content and kind in {"goal", "preference", "mastered", "misconception", "fact"}:
            memory.add_card(learner_id, kind, content)
            saved.append({"kind": kind, "content": content})
    return saved


def handle_turn(learner_id: str, user_message: str) -> dict:
    """Run one full tutoring turn and return reply + memory telemetry."""
    _ensure_learner(learner_id)
    _log_message(learner_id, "user", user_message)

    # 1. Recall relevant memories (bounded context window).
    recalled = memory.retrieve(learner_id, user_message, k=6)
    if recalled:
        mem_block = "\n".join(f"- [{c['kind']}] {c['content']}" for c in recalled)
    else:
        mem_block = "(no memories yet — this looks like a new learner)"

    # 2. Teach with Qwen on Alibaba Cloud, grounded in memory + recent turns.
    messages = [
        {"role": "system", "content": TUTOR_SYSTEM},
        {"role": "system", "content": f"MEMORY about this learner:\n{mem_block}"},
    ]
    messages.extend(_recent_messages(learner_id, limit=6))
    reply = chat(messages, temperature=0.4, max_tokens=800)
    _log_message(learner_id, "assistant", reply)

    # 3. Write new durable memories from this exchange.
    new_cards = _extract_memories(learner_id, user_message, reply)

    # 4. Forget stale memories.
    forgotten = memory.decay_and_forget(learner_id)

    return {
        "reply": reply,
        "recalled": [{"kind": c["kind"], "content": c["content"]} for c in recalled],
        "new_cards": new_cards,
        "forgotten": forgotten,
    }
