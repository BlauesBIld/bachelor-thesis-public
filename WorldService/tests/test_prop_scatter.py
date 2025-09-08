import json, os
from pathlib import Path
import numpy as np
from alg.prop_scatter import scatter_chunk_for_profile

# keep these simple, no CLI args
placements = 50  # match main.py (PLACEMENTS_COUNT)
landmarks = 2
resources = 20
chunk_size = 300

HEIGHT_SEED = 13061
MOISTURE_SEED = 27110


def _load_package_json(chunk_dir: Path) -> dict:
    cands = sorted(p for p in chunk_dir.glob("chunk_*_*.json") if "_profile" not in p.stem)
    if not cands:
        raise FileNotFoundError(f"No chunk_*_*.json found in {chunk_dir}")
    with open(cands[0], "r", encoding="utf-8") as f:
        return json.load(f)


def _load_profile_coords_and_height(chunk_dir: Path, user_dir: Path) -> tuple[dict, tuple[int, int], np.ndarray | None]:
    """
    Returns (profile_dict, (chunk_x, chunk_y), heightmap or None)
    Falls back to chunk_*_*_profile.json if embedded profile missing.
    Resolves heightmap_path (which may be stored as an absolute-like path with a leading separator).
    """
    package = _load_package_json(chunk_dir)

    # coords
    cx = cy = 0
    if isinstance(package.get("chunk"), (list, tuple)) and len(package["chunk"]) == 2:
        cx, cy = int(package["chunk"][0]), int(package["chunk"][1])

    # profile
    profile = package.get("chunk_profile")
    if not isinstance(profile, dict):
        prof_cands = sorted(chunk_dir.glob("chunk_*_*_profile.json"))
        if not prof_cands:
            raise FileNotFoundError(f"No profile found in {chunk_dir}")
        with open(prof_cands[0], "r", encoding="utf-8") as f:
            profile = json.load(f)

    # heightmap
    heightmap = None
    hrel = package.get("heightmap_path")
    if isinstance(hrel, str) and hrel:
        # stored like "\chunks\...\chunk_x_y_height.npy" relative to user_dir
        hpath = (user_dir / hrel.lstrip(os.sep)).resolve()
        if hpath.exists():
            heightmap = np.load(hpath).astype(np.float32)

    return profile, (cx, cy), heightmap


def main():
    user_dir = Path("C:/Users/dejo1/Documents/GameDevelopment/BachelorThesis/Dejan")  # parent of /chunks
    world_dir = user_dir / "chunks"
    chunk_dirs = [d for d in world_dir.iterdir() if d.is_dir()]

    for chunk_dir in chunk_dirs:
        out_path = chunk_dir / "prop_scatter_data.json"

        counts = {
            "placement": placements,
            "landmarks": landmarks,
            "resources": resources,
        }

        profile, (chunk_x, chunk_y), height_map = _load_profile_coords_and_height(chunk_dir, user_dir)

        data = scatter_chunk_for_profile(
            profile=profile,
            chunk_xy=(chunk_x, chunk_y),
            counts=counts,
            chunk_size_units=chunk_size,
            seed=None,  # RNG derived from biome_id+(x,y), same as main.py
            height_seed=HEIGHT_SEED,
            moisture_seed=MOISTURE_SEED,
            pretty=True,
            # critical bits to match main.py:
            height_override=height_map,
            count_scale=5.0,
        )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        total = sum(len(v) for v in data.values())
        print(f"✓ Wrote {out_path}")
        print(f"  Objects: {len(data)} | Instances: {total}")
        for k, v in list(data.items())[:6]:
            print(f"   - {k}: {len(v)}")


if __name__ == "__main__":
    main()
