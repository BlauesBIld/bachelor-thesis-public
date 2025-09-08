#!/usr/bin/env python3
"""
regenerate_heights_seamsafe_edgecap.py

Seam-safe per-chunk heightmaps (no global mosaic):
  - Borders are locked to a canonical FBM so neighbors match exactly.
  - Interior blends into each chunk's own FBM.
  - Biome shaping (bias/scale) + remap with *narrow* mid band (less flat).
  - Final **edge cap** compresses extremes near chunk borders to kill tall rims.

Edit only the constants and world_dir_path below.
"""

import json
import os
from pathlib import Path
from typing import Dict, Tuple, Any
import numpy as np

from alg.noise_gen import (
    fractal_brownian_motion_tile,
    apply_elevation_bias_curve,
    apply_elevation_scale_bands,
    remap_flat_mid_boost_extremes,
    feather_mask,  # 0 at edge → 1 interior
)

# ------------ TUNABLES ------------
HEIGHT_SEED = 13061
PRETTY = True
DRY_RUN = False

# Feather (how wide the seam lock & shaping fade are)
FEATHER_PX = 12  # try 8–16
FEATHER_POWER = 2.0

# Remap (make mids *less* flat by narrowing the band and easing gain)
USE_REMAP = True
MID_LO = 0.45  # was 0.30 → narrower mid band = more interior shape
MID_HI = 0.55  # was 0.70
MID_GAIN = 0.50  # was 0.20 (lower = flatter; 0.5 preserves more hills)
GAMMA_LO = 0.75  # was 0.60 (higher = less extreme boost near 0)
GAMMA_HI = 0.80  # was 0.60 (higher = less extreme boost near 1)

# Edge-cap (kills tall rims even if seam values are extreme)
EDGE_CAP_PX = 10  # width of the “de-boost” near borders (0 to disable)
EDGE_CAP_POWER = 2.0
EDGE_CAP_STRENGTH = 0.75  # 0..1; 1 = fully compress to EDGE_MID at the border
EDGE_MID = 0.50  # where edges are compressed toward (neutral sea-level-ish)


# ----------------------------------


def _resolve_rel_path(world_root: Path, maybe_rel: str) -> Path:
    p = (maybe_rel or "").replace("\\", os.path.sep).replace("/", os.path.sep)
    if p.startswith(os.path.sep):
        p = p[len(os.path.sep):]
    return world_root / p


def _load_chunks(chunks_dir: Path, pretty: bool = False):
    world_root = chunks_dir.parent
    index: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for json_file in sorted(chunks_dir.rglob("chunk_*_*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        if not isinstance(data, dict) or "chunk_profile" not in data or "chunk" not in data:
            continue

        try:
            cx, cy = int(data["chunk"][0]), int(data["chunk"][1])
        except Exception:
            continue

        profile = data["chunk_profile"]
        out_rel = data.get("heightmap_path")
        height_out = _resolve_rel_path(world_root, out_rel) if out_rel else (json_file.parent / f"chunk_{cx}_{cy}_height.npy")

        entry = {
            "profile": profile,
            "json_path": json_file,
            "dir": json_file.parent,
            "height_out": height_out,
        }
        index[(cx, cy)] = entry
        if pretty:
            print(f"• found chunk ({cx},{cy}) → {json_file.name}")

    if not index:
        raise SystemExit(f"No chunk_{{x}}_{{y}}.json files found under: {chunks_dir}")
    return index


def _fbm(cfg: dict, cx: int, cy: int) -> np.ndarray:
    return fractal_brownian_motion_tile(
        chunk_y=cy, chunk_x=cx,
        octaves=cfg["octaves"],
        frequency=cfg["frequency"],
        lacunarity=cfg["lacunarity"],
        persistence=cfg["persistence"],
        ridged=cfg.get("ridged", False),
        base_seed=HEIGHT_SEED,
    ).astype(np.float32)


def regenerate_world_seamsafe(world_dir: Path):
    chunks_dir = world_dir / "chunks"
    if not chunks_dir.is_dir():
        raise SystemExit(f"'chunks' directory not found under: {world_dir}")

    if PRETTY:
        print(f"Scanning chunks in: {chunks_dir}")

    index = _load_chunks(chunks_dir, pretty=PRETTY)

    # Canonical seam config: use the first chunk’s height settings (or hardcode your own)
    first_profile = next(iter(index.values()))["profile"]
    CANONICAL_CFG = dict(first_profile["maps"]["height"])
    if PRETTY:
        print("Canonical seam height cfg:",
              {k: CANONICAL_CFG[k] for k in ["frequency", "octaves", "lacunarity", "persistence", "ridged"]})

    for (cx, cy), node in sorted(index.items()):
        profile = node["profile"]
        terrain_cfg = profile.get("terrain", {})
        local_cfg = profile["maps"]["height"]

        # Base fields
        h_seam = _fbm(CANONICAL_CFG, cx, cy)  # shared across all chunks at the border
        h_local = _fbm(local_cfg, cx, cy)  # the chunk’s own interior look

        # Seam feather (0 at edge → 1 interior)
        core = feather_mask(h_local.shape[0], h_local.shape[1], pixels=FEATHER_PX, power=FEATHER_POWER)

        # Blend to local inside, lock seam to canonical outside
        h_base = (h_seam + core * (h_local - h_seam)).astype(np.float32)

        # Biome shaping on a copy
        h_shaped = h_base
        bias_pts = terrain_cfg.get("elevation_bias_curve")
        scale_bands = terrain_cfg.get("elevation_scale_bands")
        if bias_pts:
            h_shaped = apply_elevation_bias_curve(h_shaped, bias_pts)
        if scale_bands:
            h_shaped = apply_elevation_scale_bands(h_shaped, scale_bands)
        if USE_REMAP:
            h_shaped = remap_flat_mid_boost_extremes(
                h_shaped,
                mid_lo=MID_LO, mid_hi=MID_HI,
                mid_gain=MID_GAIN,
                gamma_lo=GAMMA_LO, gamma_hi=GAMMA_HI,
            )

        # Apply shaping only in the interior (preserve exact seam)
        h_out = (h_base + core * (h_shaped - h_base)).astype(np.float32)

        # --- Edge-cap: compress extremes near borders to kill tall rims ---
        if EDGE_CAP_PX > 0 and EDGE_CAP_STRENGTH > 0.0:
            cap_core = feather_mask(h_out.shape[0], h_out.shape[1], pixels=EDGE_CAP_PX, power=EDGE_CAP_POWER)
            edge = 1.0 - cap_core  # 1 at border → 0 interior
            # compress toward EDGE_MID as we approach the edge
            # h_edge = EDGE_MID + (h_out - EDGE_MID) * (1 - edge * EDGE_CAP_STRENGTH)
            h_out = (EDGE_MID + (h_out - EDGE_MID) * (1.0 - edge * EDGE_CAP_STRENGTH)).astype(np.float32)

        # Debug: check borders didn’t move (they’ll still match neighbors)
        if PRETTY:
            top = float(np.max(np.abs(h_out[0, :] - h_base[0, :])))
            bot = float(np.max(np.abs(h_out[-1, :] - h_base[-1, :])))
            lef = float(np.max(np.abs(h_out[:, 0] - h_base[:, 0])))
            rig = float(np.max(np.abs(h_out[:, -1] - h_base[:, -1])))
            print(f"Edge Δ max_abs (chunk {cx},{cy}) top={top:.2e} bot={bot:.2e} left={lef:.2e} right={rig:.2e}")

        # Save / dry-run
        out_path: Path = node["height_out"]
        if DRY_RUN:
            print(f"DRY RUN → would write {out_path} (min={float(h_out.min()):.4f}, max={float(h_out.max()):.4f})")
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, h_out)
            if PRETTY:
                print(f"✓ Wrote {out_path} (min={float(h_out.min()):.4f}, max={float(h_out.max()):.4f})")


if __name__ == "__main__":
    # ---- EDIT THIS PATH ----
    world_dir_path = Path("C:/Users/dejo1/Documents/GameDevelopment/BachelorThesis/Dejan")
    regenerate_world_seamsafe(world_dir_path)
