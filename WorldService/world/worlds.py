# world/worlds.py
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


def _slug(s: str) -> str:
    return "".join(c.lower() if c.isalnum() else "-" for c in s).strip("-")[:80]


def asset_cache_dir() -> Path:
    # Use your centralized storage if available; fallback to ./asset_cache
    try:
        from storage import paths as P  # optional project helper
        for name in ("ASSET_CACHE", "ASSET_CACHE_DIR", "asset_cache_dir"):
            if hasattr(P, name):
                d = getattr(P, name)
                return Path(d) if isinstance(d, str) else Path(d)
    except Exception:
        pass
    return Path("asset_cache")


def worlds_meta_dir() -> Path:
    d = Path("storage") / "worlds"
    d.mkdir(parents=True, exist_ok=True)
    return d


def world_root(name: str) -> Path:
    """Where all .glb assets for this world are stored."""
    return asset_cache_dir() / "worlds" / _slug(name)


def world_manifest_path(name: str) -> Path:
    return worlds_meta_dir() / f"{_slug(name)}.json"


def static_url_for(p: Path) -> str:
    """Map a file under asset_cache/ to /static/..."""
    ac = asset_cache_dir().resolve()
    p = p.resolve()
    rel = p.relative_to(ac)
    return f"/static/{rel.as_posix()}"


@dataclass
class ChunkRecord:
    row: int
    col: int
    string: str
    prompts: list[str]
    files: list[str]  # absolute paths (str)
    urls: list[str]  # /static/...


@dataclass
class WorldManifest:
    name: str
    grid: list[list[str]]  # 5x5 strings
    chunks: list[ChunkRecord]  # flat list of 25
    version: int = 1

    def save(self) -> None:
        mp = world_manifest_path(self.name)
        mp.parent.mkdir(parents=True, exist_ok=True)
        with mp.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(name: str) -> "WorldManifest | None":
        mp = world_manifest_path(name)
        if not mp.exists():
            return None
        with mp.open("r", encoding="utf-8") as f:
            data = json.load(f)
        # de/serialize ChunkRecord
        chunks = [ChunkRecord(**c) for c in data["chunks"]]
        return WorldManifest(name=data["name"], grid=data["grid"], chunks=chunks, version=data.get("version", 1))
