#!/usr/bin/env python3
import argparse, json, os, re, sys
from pathlib import Path
from typing import Dict, Optional, Tuple, List


# --- helpers ---------------------------------------------------------------

def _slug(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]", "", s)
    return s


def _strip_version_suffix(s: str) -> str:
    """
    Remove trailing version suffixes like _v1, -v2, _V10, etc.,
    and also drop the leftover dash/underscore if present.
    """
    return re.sub(r"(__)v\d+$", "", s, flags=re.IGNORECASE)


def _norm_id(s: str) -> str:
    """Strip version suffix, then slug."""
    return _slug(_strip_version_suffix(s))


def _load_json(p: Path) -> Optional[dict]:
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return None


def _save_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _find_chunk_profile_path(chunk_dir: Path) -> Optional[Path]:
    # Expect: chunk_X_Y_profile.json
    for cand in chunk_dir.glob("chunk_*_*.json"):
        return cand
    return None


def _collect_chunk_dirs(world_dir: Path) -> List[Path]:
    # world_dir may either be a world root containing /chunks or the parent of it.
    chunks_root = world_dir / "chunks"
    if not chunks_root.exists():
        # Maybe they passed .../player already; still expect /chunks under it
        chunks_root = world_dir
    if not (chunks_root.exists() and chunks_root.is_dir()):
        return []
    # chunk dirs look like: X_Y__label
    return [p for p in chunks_root.iterdir() if p.is_dir()]


# --- core ------------------------------------------------------------------

def update_chunk(chunk_dir: Path, fill_others: bool) -> Tuple[int, int, int]:
    """
    Returns tuple: (updated_placements, updated_resources, updated_landmarks)
    """
    prof_path = _find_chunk_profile_path(chunk_dir)
    if prof_path is None:
        print(f"  ⚠ No chunk profile in {chunk_dir}")
        return (0, 0, 0)

    prof = _load_json(prof_path)
    if not prof:
        print(f"  ⚠ Failed to read profile: {prof_path}")
        return (0, 0, 0)

    # Build placement id -> category map (slugged key)
    placement_items = (prof.get("chunk_profile", {}) or prof).get("placement") \
        if "chunk_profile" in prof else prof.get("placement")

    id_to_cat: Dict[str, str] = {}
    if isinstance(placement_items, list):
        for obj in placement_items:
            if not isinstance(obj, dict):
                continue
            raw_id = obj.get("id")
            cat = obj.get("category")
            if not raw_id or not cat:
                continue
            # normalize here
            id_to_cat[_norm_id(str(raw_id))] = str(cat).strip().lower()

    updated_placements = 0
    updated_resources = 0
    updated_landmarks = 0

    # --- placements: set subcategory from profile
    # --- placements: set subcategory from profile
    pdir = chunk_dir / "placements"
    if pdir.exists():
        for prop in pdir.glob("*.properties.json"):
            data = _load_json(prop) or {}
            asset_id = data.get("asset_id")

            # normalize file stem or asset_id (removes _v1/_v2/... first)
            raw_key = asset_id if asset_id else prop.stem
            key = _norm_id(str(raw_key))

            subcat = id_to_cat.get(key)
            if subcat:
                if data.get("subcategory") != subcat:
                    data["subcategory"] = subcat
                    print(f"    [+] placements: {prop.name}  -> subcategory='{subcat}' (key='{key}')")
                    _save_json(prop, data)
                    updated_placements += 1
            else:
                print(f"    [·] placements: {prop.name}  (no matching id in profile; key='{key}')")

    # --- resources / landmarks: optionally set null
    if fill_others:
        for folder, counter_name in (("resources", "resources"), ("landmarks", "landmarks")):
            fdir = chunk_dir / folder
            if not fdir.exists():
                continue
            for prop in fdir.glob("*.properties.json"):
                data = _load_json(prop) or {}
                if "subcategory" not in data:
                    data["subcategory"] = None
                    print(f"    [+] {folder}: {prop.name}  -> subcategory=null")
                    _save_json(prop, data)
                    if folder == "resources":
                        updated_resources += 1
                    else:
                        updated_landmarks += 1

    return (updated_placements, updated_resources, updated_landmarks)


def main():
    world_dir = Path("C:/Users/dejo1/Documents/GameDevelopment/BachelorThesis/Dejan")

    world_dir = Path(world_dir).resolve()
    print(f"World dir: {world_dir}")

    chunk_dirs = _collect_chunk_dirs(world_dir)
    if not chunk_dirs:
        print("No chunk directories found (expected a 'chunks' folder with subfolders).")
        sys.exit(1)

    total_p = total_r = total_l = 0
    for chunk in sorted(chunk_dirs):
        print(f"\n⊳ Chunk: {chunk.name}")
        p, r, l = update_chunk(chunk, fill_others=True)
        total_p += p
        total_r += r
        total_l += l

    print("\nDone.")
    print(f"Updated placements: {total_p}")
    print(f"Updated resources:  {total_r}")
    print(f"Updated landmarks:  {total_l}")


if __name__ == "__main__":
    main()
