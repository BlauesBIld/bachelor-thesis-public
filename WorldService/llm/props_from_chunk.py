# llm/props_from_chunk.py
from __future__ import annotations


def default_props_from_chunk_string(s: str) -> list[str]:
    base = s.strip()
    suffixes = ["tree", "bush", "tower", "house", "dog"]
    return [f"{base} {x}" for x in suffixes]
