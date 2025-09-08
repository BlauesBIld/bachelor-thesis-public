import pickle
from pathlib import Path

CACHE_BASE = Path("cache")
CACHE_BASE.mkdir(exist_ok=True)


def _cache_path(*keys) -> Path:
    name = "__".join(str(key) for key in keys)
    safe = name.replace("/", "_").replace("\\", "_")
    return CACHE_BASE / f"{safe}.pkl"


def save(obj, *keys):
    with open(_cache_path(*keys), "wb") as f:
        pickle.dump(obj, f)


def load(*keys):
    path = _cache_path(*keys)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
