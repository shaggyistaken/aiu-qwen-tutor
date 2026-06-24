"""Persistent memory layer — the core of the MemoryAgent track.

Design goals from the track brief:
  * efficient memory storage and retrieval,
  * timely forgetting of outdated information,
  * recalling critical memories within limited context windows.

How it works
------------
Each durable fact about a learner is stored as a *memory card* with an embedding
and a `strength` value. Retrieval scores cards by semantic relevance to the
current question, boosted by their time-decayed strength, and returns only the
top-k — so the prompt stays small no matter how long the learner's history is.

Forgetting is explicit: strength decays on an exponential half-life and is
boosted whenever a card is actually recalled. Cards whose effective strength
falls below a threshold are pruned, and newer preferences supersede contradicting
older ones. The agent therefore remembers what matters and lets stale notes fade.
"""
from __future__ import annotations

import json
import math
import os
import time

from .db import get_conn
from .qwen_client import embed

# --- Forgetting / decay parameters -----------------------------------------
HALF_LIFE_SECONDS = float(os.getenv("MEMORY_HALF_LIFE", 60 * 60 * 24 * 30))  # 30 days
FORGET_THRESHOLD = float(os.getenv("MEMORY_FORGET_THRESHOLD", 0.12))
RECALL_BOOST = 0.30
RECENCY_WEIGHT = 0.25


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _effective_strength(strength: float, last_used_at: float, now: float) -> float:
    """Time-decayed strength using an exponential half-life."""
    age = max(0.0, now - last_used_at)
    return strength * (0.5 ** (age / HALF_LIFE_SECONDS))


def add_card(learner_id: str, kind: str, content: str) -> None:
    """Store a new durable memory, skipping near-duplicates."""
    now = time.time()
    vector = embed(content)

    conn = get_conn()
    # Supersede an existing card of the same kind that is highly similar
    # (e.g. an updated preference replaces the old one).
    rows = conn.execute(
        "SELECT id, embedding FROM memory_cards "
        "WHERE learner_id = ? AND kind = ? AND superseded = 0",
        (learner_id, kind),
    ).fetchall()
    for row in rows:
        if _cosine(vector, json.loads(row["embedding"])) > 0.92:
            conn.execute(
                "UPDATE memory_cards SET superseded = 1 WHERE id = ?", (row["id"],)
            )

    conn.execute(
        "INSERT INTO memory_cards "
        "(learner_id, kind, content, embedding, strength, created_at, last_used_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (learner_id, kind, content, json.dumps(vector), 1.0, now, now),
    )
    conn.commit()
    conn.close()


def retrieve(learner_id: str, query: str, k: int = 6) -> list[dict]:
    """Return the top-k most relevant, still-remembered cards for `query`.

    Recalled cards are boosted (strengthened), which is how the agent keeps the
    memories it keeps using and forgets the ones it never needs.
    """
    now = time.time()
    qvec = embed(query)

    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM memory_cards WHERE learner_id = ? AND superseded = 0",
        (learner_id,),
    ).fetchall()

    scored = []
    for row in rows:
        eff = _effective_strength(row["strength"], row["last_used_at"], now)
        if eff < FORGET_THRESHOLD:
            continue  # effectively forgotten; pruned below
        relevance = _cosine(qvec, json.loads(row["embedding"]))
        score = relevance * (1.0 + RECENCY_WEIGHT * eff)
        scored.append((score, dict(row)))

    scored.sort(key=lambda t: t[0], reverse=True)
    top = [c for _, c in scored[:k]]

    # Boost the cards we actually recalled.
    for card in top:
        new_strength = min(1.0, card["strength"] + RECALL_BOOST)
        conn.execute(
            "UPDATE memory_cards SET strength = ?, last_used_at = ? WHERE id = ?",
            (new_strength, now, card["id"]),
        )
    conn.commit()
    conn.close()
    return top


def decay_and_forget(learner_id: str) -> int:
    """Permanently drop cards whose effective strength has decayed below the
    forget threshold. Returns the number of cards forgotten."""
    now = time.time()
    conn = get_conn()
    rows = conn.execute(
        "SELECT id, strength, last_used_at FROM memory_cards "
        "WHERE learner_id = ? AND superseded = 0",
        (learner_id,),
    ).fetchall()
    forgotten = 0
    for row in rows:
        if _effective_strength(row["strength"], row["last_used_at"], now) < FORGET_THRESHOLD:
            conn.execute("DELETE FROM memory_cards WHERE id = ?", (row["id"],))
            forgotten += 1
    conn.commit()
    conn.close()
    return forgotten


def list_cards(learner_id: str) -> list[dict]:
    """All live memories for a learner, newest first (for the UI sidebar)."""
    now = time.time()
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM memory_cards WHERE learner_id = ? AND superseded = 0 "
        "ORDER BY last_used_at DESC",
        (learner_id,),
    ).fetchall()
    conn.close()
    out = []
    for row in rows:
        out.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "content": row["content"],
                "strength": round(
                    _effective_strength(row["strength"], row["last_used_at"], now), 3
                ),
            }
        )
    return out
