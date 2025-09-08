#!/usr/bin/env python3
"""
Fix top-level 'asset_id' in *.properties.json by replacing a double underscore
immediately before a version suffix (v1, v2, v3, ...) with a single underscore.

Example in file banana_statue_v1.properties.json:
  "asset_id": "banana_statue__v1"  ->  "asset_id": "banana_statue_v1"
"""

from pathlib import Path
import json
import re
import shutil

# ----------------------- Hardcoded settings -----------------------
WORLD_DIR = Path(r"C:\Users\dejo1\Documents\GameDevelopment\BachelorThesis\Dejan")  # <-- set this to your world folder
GLOB_PATTERN = "*.properties.json"  # match e.g. banana_statue_v1.properties.json
MAKE_BACKUP = True  # create file.bak next to each modified file
DRY_RUN = False  # True = preview only
VERBOSE = True  # print per-file status
# ------------------------------------------------------------------

# Replace exactly TWO underscores right before 'v' + digits at a word boundary
# e.g., "banana__v1" -> "banana_v1"
RE_BAD = re.compile(r"__(?=v\d+\b)")


def fix_asset_id(value: str) -> tuple[str, bool]:
    """Return (new_value, changed_flag) for a single string."""
    if not isinstance(value, str):
        return value, False
    new_val = RE_BAD.sub("_", value, count=1)  # change only the first such occurrence
    return new_val, (new_val != value)


def process_file(path: Path) -> tuple[bool, str]:
    """Fix top-level 'asset_id' if present."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"ERROR reading JSON: {e}"

    if not isinstance(data, dict) or "asset_id" not in data:
        return False, "No top-level 'asset_id' found."

    fixed, changed = fix_asset_id(data["asset_id"])
    if not changed:
        return False, "No changes needed."

    if DRY_RUN:
        return False, f"[DRY RUN] Would change '{data['asset_id']}' -> '{fixed}'."

    try:
        if MAKE_BACKUP:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        data["asset_id"] = fixed
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return True, f"Applied change: '{fixed}'."
    except Exception as e:
        return False, f"ERROR writing JSON: {e}"


def main():
    total = 0
    modified = 0
    for props in WORLD_DIR.rglob(GLOB_PATTERN):
        total += 1
        did_modify, msg = process_file(props)
        if did_modify:
            modified += 1
        if VERBOSE:
            print(f"{props}: {msg}")

    print("\n--- Summary ---")
    print(f"Scanned files:  {total}")
    print(f"Files modified: {modified}")
    print(f"Backups: {'ON' if MAKE_BACKUP and not DRY_RUN else 'OFF or N/A (DRY RUN)'}")


if __name__ == "__main__":
    main()
