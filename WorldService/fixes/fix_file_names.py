import os
from pathlib import Path

WORLD_DIR = Path("C:/Users/dejo1/Documents/GameDevelopment/BachelorThesis/Dejan")  # change if needed


def fix_world_dir(world_dir: Path):
    for root, _, files in os.walk(world_dir):
        for fname in files:
            fpath = Path(root) / fname

            for i in range(1, 4):
                if f"__v{i}" in fname:
                    fixed_name = fname.replace("__v", "_v")
                    fixed_path = Path(root) / fixed_name

                    if fpath.suffix.lower() == ".png":
                        # for PNGs: keep the single-underscore version if it exists
                        if fixed_path.exists():
                            print(f"🗑️ Removing duplicate PNG: {fpath}")
                            fpath.unlink()
                        else:
                            print(f"ℹ️ PNG has no single-underscore counterpart: {fpath}")
                            fpath.rename(fixed_path)
                    else:
                        # for .glb and .properties.json: rename
                        if not fixed_path.exists():
                            print(f"🔄 Renaming: {fpath} → {fixed_path}")
                            fpath.rename(fixed_path)
                        else:
                            print(f"⚠️ Skipping rename (target already exists): {fpath}")


if __name__ == "__main__":
    fix_world_dir(WORLD_DIR)
