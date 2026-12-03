"""Tool: save a fact to the permanent memory (ChromaDB / RAG)."""
from __future__ import annotations

from tools.memory import memory_db


def remember_fact(fact: str, category: str = "general") -> str:
    """Save an important fact, preference, IP, pinout or technical note."""
    return memory_db.add_memory(fact, category=category, source="explicit")
