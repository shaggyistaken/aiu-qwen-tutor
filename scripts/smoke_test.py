"""End-to-end smoke test that proves persistent memory across 'sessions'.

Run after setting DASHSCOPE_API_KEY:  python scripts/smoke_test.py

It teaches the tutor a fact in turn 1, then starts a *fresh* turn and checks the
tutor recalled it from the database — demonstrating the MemoryAgent behavior.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import init_db
from app.tutor import handle_turn

LEARNER = "smoke-test-learner"


def main() -> None:
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("Set DASHSCOPE_API_KEY first (see .env.example).")
        sys.exit(1)

    init_db()
    print("Turn 1 — telling the tutor about ourselves...")
    r1 = handle_turn(LEARNER, "I'm a complete beginner and I prefer simple analogies. My goal is to understand how ChatGPT works.")
    print("Tutor:", r1["reply"][:200], "...\n")
    print("Learned:", r1["new_cards"], "\n")

    print("Turn 2 (new question) — does it remember?")
    r2 = handle_turn(LEARNER, "Okay, explain it to me.")
    print("Recalled:", r2["recalled"])
    assert r2["recalled"], "Expected the tutor to recall memories from turn 1!"
    print("\n✅ Memory persisted and was recalled across turns.")


if __name__ == "__main__":
    main()
