#!/usr/bin/env python3
"""
clean_meta_variants.py
Remove image_meta_v2 and image_meta_v3 from landmarks and resources in all chunk_*.json files.

Usage:
  python clean_meta_variants.py --root "C:/Users/you/Documents/GameDevelopment/BachelorThesis/Dejan"
Options:
  --dry-run            Show what would change, but don't write files
  --also-placements    (Optional) Also strip image_meta_v2/v3 from placements
  --delete-images      (Optional) Also delete *_v2.png and *_v3.png files next to the JSONs
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Any, List

TARGET_LISTS_DEFAULT = ["landmarks", "resources"]


def strip_variants_from_list(items: List[Dict[str, Any]]) -> int:
    """Remove image_meta_v2/image_meta_v3 keys from each dict in items. Returns number of removals."""
    removed = 0
    if not isinstance(items, list):
        return 0
    for obj in items:
        if isinstance(obj, dict):
            for key in ("image_meta_v2", "image_meta_v3"):
                if key in obj:
                    print(f"Removing {key}: {obj[key]} from object {obj.get('id', '<no id>')}")
                    del obj[key]
                    removed += 1
    return removed


def process_file(
        path: Path,
        *,
        dry_run: bool
) -> Dict[str, int]:
    changed = {"removed": 0, "images_deleted": 0, "written": 0}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"⚠️  Skip (bad JSON): {path} ({e})", file=sys.stderr)
        return changed

    profile = data.get("chunk_profile")
    if not isinstance(profile, dict):
        return changed

    target_lists = list(TARGET_LISTS_DEFAULT)

    total_removed = 0
    for list_key in target_lists:
        if list_key in profile:
            print(f"Checking file {path.name}, list {list_key}")
            total_removed += strip_variants_from_list(profile[list_key])

    if total_removed > 0 and not dry_run:
        # Backup once
        bak = path.with_suffix(path.suffix + ".bak")
        try:
            shutil.copy2(path, bak)
        except Exception as e:
            print(f"⚠️  Could not write backup for {path}: {e}", file=sys.stderr)

        try:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            changed["written"] = 1
        except Exception as e:
            print(f"❌  Failed writing {path}: {e}", file=sys.stderr)

    changed["removed"] = total_removed
    return changed


def main():
    root_path = "C:/Users/dejo1/Documents/GameDevelopment/BachelorThesis/Dejan"
    dry_run = True

    root = Path(root_path)
    if not root.exists():
        print(f"Root does not exist: {root}", file=sys.stderr)
        sys.exit(2)

    files = list(root.rglob("chunk_*.json"))
    if not files:
        print("No chunk_*.json files found under root.", file=sys.stderr)
        sys.exit(1)

    total_files = 0
    total_removed = 0
    total_deleted_imgs = 0
    total_written = 0

    for f in files:
        stats = process_file(
            f,
            dry_run=dry_run
        )
        total_files += 1
        total_removed += stats["removed"]
        total_deleted_imgs += stats["images_deleted"]
        total_written += stats["written"]

    print("\nSummary")
    print(f"  Files scanned:        {total_files}")
    print(f"  Meta entries removed: {total_removed}")


if __name__ == "__main__":
    main()
