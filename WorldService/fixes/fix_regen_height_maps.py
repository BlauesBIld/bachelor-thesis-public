"""
regenerate_heights.py
Recomputes heightmaps (.npy) for all chunks in a world directory,
using the same pipeline as main.py:
 - global mosaic (tileable FBM by chunk indices)
 - single Gaussian blur over the mosaic
 - per-chunk shaping: elevation bias/scale + flat-mid/boosted-extremes remap
 - seam-safe delta (raised-cosine) so seams stay flat
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np

from alg.noise_gen import (
    fractal_brownian_motion_tile,
    gaussian_blur,
    apply_elevation_bias_curve,
    apply_elevation_scale_bands,
    remap_flat_mid_boost_extremes,  # moved into alg/noise_gen as discussed
    feather_mask, suppress_mosaic_grid_ridges,  # moved into alg/noise_gen as discussed
)

# Match main.py constants
HEIGHT_SEED = 13061
GAUSS_RADIUS = 2
GAUSS_SIGMA = 1.25

# High-frequency detail knobs (hybrid approach)
DETAIL_FREQ_MULT = 2.0  # push detail toward smaller scales
DETAIL_OCTAVE_DELTA = 1  # use (octaves - this) for detail
DETAIL_GAIN_DEFAULT = 0.25  # strength of per-chunk detail inside tile
DETAIL_HP_RADIUS = 2  # high-pass blur radius
DETAIL_HP_SIGMA = 1.25  # high-pass blur sigma


def neutralize_seam_corridor(m: np.ndarray, step_h: int, step_w: int, nx: int, ny: int,
                             half: int = 6, side_gap: int = 2, strength: float = 1.0) -> np.ndarray:
    """
    For each vertical seam at x=k*step_w and horizontal seam at y=k*step_h,
    overwrite a corridor of width 2*half+1 centered on the seam with a *linear ramp*
    between interior samples 'side_gap' away from the corridor edges.
    strength=1 → full replacement; <1 → blend with original.
    """
    H, W = m.shape
    out = m.copy()

    # vertical seams
    for k in range(1, nx):
        x = k * step_w
        xl = max(0, x - half - side_gap - 1)
        xr = min(W - 1, x + half + side_gap + 1)
        for i, xr_idx in enumerate(range(x - half, x + half + 1)):
            xr_idx = np.clip(xr_idx, 0, W - 1)
            t = i / max(1, 2 * half)
            # targets sampled just *outside* the corridor to avoid smearing the seam back into itself
            left_col = out[:, np.clip(x - half - side_gap, 0, W - 1)]
            right_col = out[:, np.clip(x + half + side_gap, 0, W - 1)]
            target = (1.0 - t) * left_col + t * right_col
            out[:, xr_idx] = (1.0 - strength) * out[:, xr_idx] + strength * target

    # horizontal seams
    for k in range(1, ny):
        y = k * step_h
        yu = max(0, y - half - side_gap - 1)
        yd = min(H - 1, y + half + side_gap + 1)
        for i, yr_idx in enumerate(range(y - half, y + half + 1)):
            yr_idx = np.clip(yr_idx, 0, H - 1)
            t = i / max(1, 2 * half)
            top_row = out[np.clip(y - half - side_gap, 0, H - 1), :]
            bot_row = out[np.clip(y + half + side_gap, 0, H - 1), :]
            target = (1.0 - t) * top_row + t * bot_row
            out[yr_idx, :] = (1.0 - strength) * out[yr_idx, :] + strength * target

    return out.astype(np.float32)


def seam_stats(m: np.ndarray, step_h: int, step_w: int, nx: int, ny: int, ring: int = 0) -> dict:
    """
    Collect values along vertical seams x=k*step_w and horizontal seams y=k*step_h.
    ring=0 -> exactly the seam line; ring=1..3 -> include a small band around seams.
    """
    H, W = m.shape
    cols = []
    rows = []
    for k in range(1, nx):
        x = k * step_w
        xs = slice(max(0, x - ring), min(W, x + ring + 1))
        cols.append(m[:, xs].ravel())
    for k in range(1, ny):
        y = k * step_h
        ys = slice(max(0, y - ring), min(H, y + ring + 1))
        rows.append(m[ys, :].ravel())
    if not cols and not rows:
        return {}
    arr = np.concatenate(cols + rows)
    return {
        "min": float(arr.min()), "max": float(arr.max()),
        "mean": float(arr.mean()), "std": float(arr.std())
    }


def edge_delta_stats(base_slice: np.ndarray, out_slice: np.ndarray) -> dict:
    """
    Compare borders of the shaped chunk vs. the base slice we cut from the mosaic.
    If your masking is correct, deltas on the outer ring should be ~0.
    """
    top = out_slice[0, :] - base_slice[0, :]
    bottom = out_slice[-1, :] - base_slice[-1, :]
    left = out_slice[:, 0] - base_slice[:, 0]
    right = out_slice[:, -1] - base_slice[:, -1]
    e = np.concatenate([top, bottom, left, right])
    return {
        "mean": float(e.mean()),
        "std": float(e.std()),
        "max_abs": float(np.max(np.abs(e))),
    }


def _resolve_rel_path(world_root: Path, maybe_rel: str) -> Path:
    """
    Your chunk JSON uses paths like '\\chunks\\0_1__grass\\chunk_0_1_height.npy' (leading sep).
    Resolve that against the world root.
    """
    # Normalize slashes
    p = (maybe_rel or "").replace("\\", os.path.sep).replace("/", os.path.sep)
    # Remove a single leading separator if present
    if p.startswith(os.path.sep):
        p = p[len(os.path.sep):]
    return world_root / p


def _load_chunks(chunks_dir: Path, pretty: bool = False):
    """
    Find all chunk_{x}_{y}.json files and load:
      - coords (from 'chunk': [x,y])
      - profile (from 'chunk_profile')
      - target heightmap_path (absolute Path resolved from the world root)
      - folder path (for reference)
    Returns: dict[(x,y)] = { 'profile':..., 'json_path': Path, 'dir': Path, 'height_out': Path }
    """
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


def _build_mosaic(index: Dict[Tuple[int, int], Dict[str, Any]], pretty: bool = False):
    """
    Re-create the world mosaic from FBM using each chunk's height settings,
    then apply one global blur. We return (mosaic_blurred, tile_h, tile_w, min_x, min_y).
    """
    xs = sorted({x for (x, _) in index.keys()})
    ys = sorted({y for (_, y) in index.keys()})
    min_x, max_x = xs[0], xs[-1]
    min_y, max_y = ys[0], ys[-1]
    nx = max_x - min_x + 1
    ny = max_y - min_y + 1

    # Probe one tile to get dimensions
    any_profile = next(iter(index.values()))["profile"]
    height_cfg = any_profile["maps"]["height"]
    probe = fractal_brownian_motion_tile(
        chunk_y=0, chunk_x=0,
        octaves=height_cfg["octaves"],
        frequency=height_cfg["frequency"],
        lacunarity=height_cfg["lacunarity"],
        persistence=height_cfg["persistence"],
        ridged=height_cfg.get("ridged", False),
        base_seed=HEIGHT_SEED,
    ).astype(np.float32)
    tile_h, tile_w = probe.shape
    step_h = tile_h - 1
    step_w = tile_w - 1

    mosaic_h = ny * step_h + 1
    mosaic_w = nx * step_w + 1
    mosaic = np.zeros((mosaic_h, mosaic_w), dtype=np.float32)

    # Paste each raw tile using global indices (tileable)
    for gx in xs:
        for gy in ys:
            height_cfg = index[(gx, gy)]["profile"]["maps"]["height"]
            tile = fractal_brownian_motion_tile(
                chunk_y=gy, chunk_x=gx,
                octaves=height_cfg["octaves"],
                frequency=height_cfg["frequency"],
                lacunarity=height_cfg["lacunarity"],
                persistence=height_cfg["persistence"],
                ridged=height_cfg.get("ridged", False),
                base_seed=HEIGHT_SEED,
            ).astype(np.float32)

            y0 = (gy - min_y) * step_h
            x0 = (gx - min_x) * step_w
            mosaic[y0:y0 + tile_h, x0:x0 + tile_w] = tile

    if pretty:
        s_raw = seam_stats(mosaic, step_h, step_w, nx, ny, ring=0)
        print(f"Seam RAW (ring=0): min={s_raw['min']:.4f} max={s_raw['max']:.4f} mean={s_raw['mean']:.4f} std={s_raw['std']:.4f}")

    mosaic_blurred = gaussian_blur(mosaic, radius=GAUSS_RADIUS, sigma=GAUSS_SIGMA).astype(np.float32)

    if pretty:
        s_blur = seam_stats(mosaic_blurred, step_h, step_w, nx, ny, ring=0)
        print(f"Seam BLUR (ring=0): min={s_blur['min']:.4f} max={s_blur['max']:.4f} mean={s_blur['mean']:.4f} std={s_blur['std']:.4f}")

    xs = sorted({x for (x, _) in index.keys()})
    ys = sorted({y for (_, y) in index.keys()})
    nx = xs[-1] - xs[0] + 1
    ny = ys[-1] - ys[0] + 1

    mosaic_blurred = neutralize_seam_corridor(
        mosaic_blurred, step_h=step_h, step_w=step_w, nx=nx, ny=ny,
        half=6,  # corridor half-width (try 6–10)
        side_gap=2,  # sample neighbors just outside corridor
        strength=1.0  # full overwrite; drop to 0.7 if you want gentler
    )

    if pretty:
        s_sup0 = seam_stats(mosaic_blurred, step_h, step_w, nx, ny, ring=0)
        s_sup2 = seam_stats(mosaic_blurred, step_h, step_w, nx, ny, ring=2)
        print(f"Seam SUPPRESSED (ring=0): min={s_sup0['min']:.4f} max={s_sup0['max']:.4f} mean={s_sup0['mean']:.4f} std={s_sup0['std']:.4f}")
        print(f"Seam SUPPRESSED (ring=2): min={s_sup2['min']:.4f} max={s_sup2['max']:.4f} mean={s_sup2['mean']:.4f} std={s_sup2['std']:.4f}")

    return mosaic_blurred, tile_h, tile_w, min_x, min_y


def regenerate_world(world_dir: Path, pretty: bool = True, dry_run: bool = False):
    chunks_dir = world_dir / "chunks"
    if not chunks_dir.is_dir():
        raise SystemExit(f"'chunks' directory not found under: {world_dir}")

    if pretty:
        print(f"Scanning chunks in: {chunks_dir}")

    index = _load_chunks(chunks_dir, pretty=pretty)
    mosaic_blurred, tile_h, tile_w, min_x, min_y = _build_mosaic(index, pretty=pretty)
    step_h = tile_h - 1
    step_w = tile_w - 1

    # Process each chunk: slice → shape → save
    for (cx, cy), node in sorted(index.items()):
        profile = node["profile"]
        terrain_cfg = profile.get("terrain", {})
        bias_pts = terrain_cfg.get("elevation_bias_curve")
        scale_bands = terrain_cfg.get("elevation_scale_bands")

        # Slice this chunk
        y0 = (cy - min_y) * step_h
        x0 = (cx - min_x) * step_w
        height_map = mosaic_blurred[y0:y0 + tile_h, x0:x0 + tile_w].astype(np.float32)

        # --- HYBRID TERRAIN: global low-freq base + per-chunk high-freq detail, seam-safe ---

        # seam mask
        mask = feather_mask(height_map.shape[0], height_map.shape[1], pixels=10, power=2.0)

        # 1) Base from global blurred mosaic (already seam-safe)
        h_base = height_map

        # 2) Per-chunk high-frequency detail (tile-local), faded out at edges
        height_cfg = profile["maps"]["height"]
        detail_octaves = max(1, int(height_cfg["octaves"]) - DETAIL_OCTAVE_DELTA)

        detail = fractal_brownian_motion_tile(
            chunk_y=cy, chunk_x=cx,
            octaves=detail_octaves,
            frequency=float(height_cfg["frequency"]) * DETAIL_FREQ_MULT,
            lacunarity=height_cfg["lacunarity"],
            persistence=height_cfg["persistence"],
            ridged=height_cfg.get("ridged", False),
            base_seed=HEIGHT_SEED + 999,  # decorrelate from base
        ).astype(np.float32)

        # high-pass (keep only fine structure)
        detail_blur = gaussian_blur(detail, radius=DETAIL_HP_RADIUS, sigma=DETAIL_HP_SIGMA).astype(np.float32)
        h_detail = detail - detail_blur

        # biome override for detail gain if present
        detail_gain = float(terrain_cfg.get("detail_gain", DETAIL_GAIN_DEFAULT))

        # add detail only inside the tile; zero at seams
        h_with_detail = (h_base + mask * (detail_gain * h_detail)).astype(np.float32)

        # 3) Per-chunk shaping (bias/scale + remap) as masked delta (seams remain base)
        h_shaped = h_with_detail
        if bias_pts:
            h_shaped = apply_elevation_bias_curve(h_shaped, bias_pts)
        if scale_bands:
            h_shaped = apply_elevation_scale_bands(h_shaped, scale_bands)

        h_shaped = remap_flat_mid_boost_extremes(h_shaped)

        height_out = (h_with_detail + mask * (h_shaped - h_with_detail)).astype(np.float32)

        # 'base_slice' is the same as 'h_base' (your sliced mosaic before shaping)
        base_slice = h_base

        stats = edge_delta_stats(base_slice, height_out)
        if pretty:
            print(f"Edge Δ vs base (chunk {cx},{cy}): mean={stats['mean']:.6e} std={stats['std']:.6e} max_abs={stats['max_abs']:.6e}")

        # Write (or dry-run)
        out_path: Path = node["height_out"]
        if dry_run:
            print(f"DRY RUN → would write {out_path} (min={height_out.min():.4f}, max={height_out.max():.4f})")
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, height_out)
            if pretty:
                print(f"✓ Wrote {out_path} (min={height_out.min():.4f}, max={height_out.max():.4f})")


if __name__ == "__main__":
    world_dir_path = Path("C:/Users/dejo1/Documents/GameDevelopment/BachelorThesis/Dejan")
    b_dry_run = False

    regenerate_world(world_dir_path, dry_run=b_dry_run)
