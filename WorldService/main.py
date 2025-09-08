#!/usr/bin/env python3

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass
from dotenv import load_dotenv
import numpy as np

from alg.noise_gen import (
    fractal_brownian_motion_tile,
    apply_elevation_bias_curve,
    apply_elevation_scale_bands,
    remap_flat_mid_boost_extremes,
    feather_mask,
)
from alg.prop_scatter import scatter_chunk_for_profile
from assets.trellis_worker import generate_prop_glb_from_image
from data.datasets import load_dataset
from world.grid_assign import assign_3x3_concepts
from llm.chunk_profile import label_to_chunk_profile
from llm.gen_images import generate_image_throuple, generate_single_image
from metrics.openai_costs_probe import get_cost_usd

load_dotenv()

HEIGHT_SEED = 13061
MOISTURE_SEED = 27110

MAX_TRELLIS_RETRIES = 5
TRELLIS_TIMEOUT_S = 900

PLACEMENTS_COUNT = 50
LANDMARKS_COUNT = 2
RESOURCES_COUNT = 20
CHUNK_SIZE = 300

FEATHER_PX = 12
FEATHER_POWER = 2.0
USE_REMAP = True
MID_LO = 0.45
MID_HI = 0.55
MID_GAIN = 0.50
GAMMA_LO = 0.75
GAMMA_HI = 0.80
EDGE_CAP_PX = 10
EDGE_CAP_POWER = 2.0
EDGE_CAP_STRENGTH = 0.75
EDGE_MID = 0.50


def _slug(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]", "", s)
    return s


def _rel_to_user(path: str | os.PathLike, user_dir: str) -> str:
    try:
        abs_user = os.path.abspath(user_dir)
        abs_path = os.path.abspath(str(path))
        rel = os.path.relpath(abs_path, start=abs_user)
        rel = rel.replace("/", os.path.sep).replace("\\", os.path.sep)
        if not rel.startswith(os.path.sep):
            rel = os.path.sep + rel
        return rel
    except Exception:
        return str(path)


def _append_error_log(error_log_path: str, *, asset_id: str, category: str, chunk_x: int, chunk_y: int,
                      label: str, image_path: str | None, attempt: int, err: Exception | str):
    os.makedirs(os.path.dirname(error_log_path), exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    line = (
        f"[{ts}] asset_id={asset_id} category={category} chunk=({chunk_x},{chunk_y}) "
        f"label={label!r} attempt={attempt}/{MAX_TRELLIS_RETRIES} "
        f"error={repr(err)} image={(image_path or '')}\n"
    )
    with open(error_log_path, "a", encoding="utf-8") as f:
        f.write(line)


def _write_asset_properties(
        *,
        out_dir: Path,
        asset_id: str,
        image_meta: Any,
        glb_path: str,
        duration_s: float,
        seed: int,
        category: str,
        subcategory: str | None = None,
        chunk_x: int,
        chunk_y: int,
        label: str,
        source_image_copied_to: Path | None,
        user_dir: str,
):
    base = _slug(asset_id)
    prop_path = out_dir / f"{base}.properties.json"
    display_name = re.sub(r"[_\-]+", " ", asset_id).strip().title()
    try:
        size_bytes = os.path.getsize(glb_path)
    except OSError:
        size_bytes = None

    meta_dict = asdict(image_meta) if is_dataclass(image_meta) else (image_meta if isinstance(image_meta, dict) else {})
    img_rel = _rel_to_user(meta_dict.get("file_path"), user_dir)
    glb_rel = _rel_to_user(glb_path, user_dir)

    payload = {
        "asset_id": asset_id,
        "display_name": display_name,
        "category": category,
        "subcategory": subcategory,
        "chunk": {"row": chunk_y, "col": chunk_x},
        "chunk_label": label,
        "seed": seed,
        "generated": {
            "duration_seconds": round(duration_s, 3),
            "tool": "trellis",
            "tool_version": None
        },
        "files": {
            "glb": {"path": glb_rel, "size_bytes": size_bytes},
            "image": img_rel
        },
        "image_meta": meta_dict,
        "notes": "Shown to players on hover."
    }

    with open(prop_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


async def _generate_chunk_assets_async(jobs, *, pretty: bool = False, error_log_path: str | None = None, user_dir: str):
    results = []
    total = len(jobs)

    for idx, job in enumerate(jobs, start=1):
        asset_id = job.get("asset_id", f"asset_{idx}")
        category = job.get("category", "unknown")
        subcategory = job.get("subcategory", "other")
        chunk_x = job.get("chunk_x", -1)
        chunk_y = job.get("chunk_y", -1)
        label = job.get("label", "")
        image_path = job.get("image_path")
        image_meta = job.get("image_meta")
        seed = job.get("seed", 1)

        if pretty:
            print(f"    [{idx}/{total}] Generating GLB for {asset_id} (retries {MAX_TRELLIS_RETRIES}, timeout {TRELLIS_TIMEOUT_S // 60}m)…")

        glb_path_str = None
        last_err: Exception | None = None
        copied_ref: Path | None = None

        for attempt in range(1, MAX_TRELLIS_RETRIES + 1):
            try:
                t0 = time.perf_counter()
                glb_path = await asyncio.wait_for(
                    generate_prop_glb_from_image(
                        image_path=image_path,
                        out_dir=job["out_dir"],
                        seed=seed,
                        name_hint=asset_id,
                    ),
                    timeout=TRELLIS_TIMEOUT_S
                )
                dt = time.perf_counter() - t0

                if pretty:
                    print(f"        ✅ {asset_id} done in {dt:.2f}s (attempt {attempt})")

                _write_asset_properties(
                    out_dir=job["out_dir"],
                    asset_id=asset_id,
                    image_meta=image_meta,
                    glb_path=str(glb_path),
                    duration_s=dt,
                    seed=seed,
                    category=category,
                    subcategory=subcategory,
                    chunk_x=chunk_x,
                    chunk_y=chunk_y,
                    label=label,
                    source_image_copied_to=copied_ref,
                    user_dir=user_dir,
                )

                glb_path_str = str(glb_path)
                break

            except asyncio.TimeoutError as e:
                last_err = e
                if pretty:
                    print(f"        ⚠️  Timeout after {TRELLIS_TIMEOUT_S // 60}m (attempt {attempt}/{MAX_TRELLIS_RETRIES})")
                if error_log_path:
                    _append_error_log(
                        error_log_path,
                        asset_id=asset_id, category=category, chunk_x=chunk_x, chunk_y=chunk_y,
                        label=label, image_path=image_path, attempt=attempt, err="TimeoutError"
                    )
                if attempt < MAX_TRELLIS_RETRIES:
                    await asyncio.sleep(2.0)

            except Exception as e:
                last_err = e
                if pretty:
                    print(f"        ❌ Error on attempt {attempt}/{MAX_TRELLIS_RETRIES}: {e}")
                if error_log_path:
                    _append_error_log(
                        error_log_path,
                        asset_id=asset_id, category=category, chunk_x=chunk_x, chunk_y=chunk_y,
                        label=label, image_path=image_path, attempt=attempt, err=e
                    )
                if attempt < MAX_TRELLIS_RETRIES:
                    await asyncio.sleep(2.0)

        if glb_path_str is None:
            if pretty:
                print(f"        ⛔ Failed to generate {asset_id} after {MAX_TRELLIS_RETRIES} attempts.")
            if error_log_path and last_err is not None:
                _append_error_log(
                    error_log_path,
                    asset_id=asset_id, category=category, chunk_x=chunk_x, chunk_y=chunk_y,
                    label=label, image_path=image_path, attempt=MAX_TRELLIS_RETRIES, err=f"FinalFailure: {repr(last_err)}"
                )

        results.append((idx - 1, glb_path_str))

    return results


def save_chunk_package(
        out_dir: str,
        chunk_x: int,
        chunk_y: int,
        chunk_profile: Dict[str, Any],
        heightmap: np.ndarray,
        user_dir: str,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    hpath = os.path.join(out_dir, f"chunk_{chunk_x}_{chunk_y}_height.npy")
    np.save(hpath, heightmap.astype(np.float32))
    hpath_rel = _rel_to_user(hpath, user_dir)
    package = {
        "chunk": [chunk_x, chunk_y],
        "chunk_profile": chunk_profile,
        "heightmap_path": hpath_rel,
        "notes": "Import in Unreal: place props/landmarks/resources from chunk_profile; mesh from heightmap_path."
    }
    jpath = os.path.join(out_dir, f"chunk_{chunk_x}_{chunk_y}.json")
    with open(jpath, "w", encoding="utf-8") as json_file:
        json.dump(package, json_file, ensure_ascii=False, indent=2)
    return jpath


def main():
    ap = argparse.ArgumentParser(description="Wire: labels → biomes → height → trellis(image) → unreal packets")
    ap.add_argument("--seed_labels", required=True, help="Exactly three labels (top-left, top-right, bottom-left), e.g. 'mountain,river,forest'")
    ap.add_argument("--user", default="player", help="User handle for biome_id composition")
    ap.add_argument("--pretty", action="store_true", help="Print progress")
    args = ap.parse_args()

    t_start = int(time.time())

    if args.pretty:
        print(f"Starting world build for user: {args.user} at {datetime.now().isoformat()}")

    world_dir = os.environ["WORLD_DIR"]
    user_dir = os.path.join(world_dir, args.user)
    chunks_dir = os.path.join(user_dir, "chunks")
    os.makedirs(user_dir, exist_ok=True)
    os.makedirs(chunks_dir, exist_ok=True)

    if args.pretty:
        print(f"Created directories if not exist.")
        print(f"World dir: {user_dir}")
        print(f"Chunks dir: {chunks_dir}")

    error_log_path = os.path.join(user_dir, "trellis_errors.log")

    if args.pretty:
        print(f"Assigning 3x3 concepts from seed labels: {args.seed_labels}")

    terms = load_dataset(target_size=15000, min_zipf=3.8)
    chunk_labels = [x.strip() for x in args.seed_labels.split(",")]
    if len(chunk_labels) != 3:
        raise SystemExit("Provide exactly three seed labels: top-left, top-right, bottom-left")

    labels_grid = assign_3x3_concepts(
        chunk_labels[0],
        chunk_labels[1],
        chunk_labels[2],
        dataset_terms=terms,
    )

    if args.pretty:
        print("Labels 3x3:")
        for row in labels_grid.strings:
            print(row)

    manifest_chunks: List[Dict[str, Any]] = []

    height_cfg_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
    first_height_cfg = None
    for cx in range(3):
        for cy in range(3):
            label = labels_grid.strings[cx][cy]
            chunk_profile = label_to_chunk_profile(label)
            hcfg = dict(chunk_profile["maps"]["height"])
            height_cfg_map[(cx, cy)] = hcfg
            if first_height_cfg is None:
                first_height_cfg = hcfg
    CANONICAL_CFG = dict(first_height_cfg)

    for chunk_x in range(3):
        for chunk_y in range(3):
            label = labels_grid.strings[chunk_x][chunk_y]
            chunk_label_dir = os.path.join(chunks_dir, f"{chunk_x}_{chunk_y}__{_slug(label)}")
            os.makedirs(chunk_label_dir, exist_ok=True)

            if args.pretty:
                print(f"\n=== Chunk [{chunk_x},{chunk_y}] • {label} ===")
                print(f"→ Output dir: {chunk_label_dir}")

            chunk_profile = label_to_chunk_profile(label)
            local_hcfg = height_cfg_map[(chunk_x, chunk_y)]
            terrain_cfg = chunk_profile.get("terrain", {})

            def _fbm(hcfg: dict, cx: int, cy: int) -> np.ndarray:
                return fractal_brownian_motion_tile(
                    chunk_y=cy, chunk_x=cx,
                    octaves=hcfg["octaves"],
                    frequency=hcfg["frequency"],
                    lacunarity=hcfg["lacunarity"],
                    persistence=hcfg["persistence"],
                    ridged=hcfg.get("ridged", False),
                    base_seed=HEIGHT_SEED,
                ).astype(np.float32)

            h_seam = _fbm(CANONICAL_CFG, chunk_x, chunk_y)
            h_local = _fbm(local_hcfg, chunk_x, chunk_y)

            core = feather_mask(h_local.shape[0], h_local.shape[1], pixels=FEATHER_PX, power=FEATHER_POWER)
            h_base = (h_seam + core * (h_local - h_seam)).astype(np.float32)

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

            height_map = (h_base + core * (h_shaped - h_base)).astype(np.float32)

            if EDGE_CAP_PX > 0 and EDGE_CAP_STRENGTH > 0.0:
                cap_core = feather_mask(height_map.shape[0], height_map.shape[1], pixels=EDGE_CAP_PX, power=EDGE_CAP_POWER)
                edge = 1.0 - cap_core
                height_map = (EDGE_MID + (height_map - EDGE_MID) * (1.0 - edge * EDGE_CAP_STRENGTH)).astype(np.float32)

            if args.pretty:
                print(f"Height map (seam-locked) for chunk [{chunk_x},{chunk_y}] (label: {label}): "
                      f"min={height_map.min():.3f}, max={height_map.max():.3f}")

            placements_dir = Path(os.path.join(chunk_label_dir, "placements"));
            placements_dir.mkdir(parents=True, exist_ok=True)
            landmarks_dir = Path(os.path.join(chunk_label_dir, "landmarks"));
            landmarks_dir.mkdir(parents=True, exist_ok=True)
            resources_dir = Path(os.path.join(chunk_label_dir, "resources"));
            resources_dir.mkdir(parents=True, exist_ok=True)

            trellis_jobs = []

            def _enqueue(items, category, out_dir: Path):
                if not items:
                    return
                for obj in items:
                    asset_id = obj.get("id", f"{category}_obj")
                    subcategory = obj.get("category", "other")
                    prompt = obj["image_prompt"]
                    try:
                        if args.pretty:
                            print(f"  [imggen] Creating image(s) for {category}:{asset_id}…")

                        if category == "placements":
                            metas = generate_image_throuple(
                                object_prompt=prompt,
                                desired_file_name=asset_id,
                                output_root=out_dir,
                                user_dir=user_dir,
                            )
                            for i, meta in enumerate(metas, start=1):
                                obj[f"image_meta_v{i}"] = asdict(meta)
                                image_path = os.path.join(out_dir, os.path.basename(meta.file_path.strip(os.path.sep)))
                                trellis_jobs.append({
                                    "image_meta": meta,
                                    "image_path": image_path,
                                    "out_dir": out_dir,
                                    "asset_id": f"{asset_id}_v{i}",
                                    "category": category,
                                    "subcategory": subcategory,
                                    "chunk_x": chunk_x,
                                    "chunk_y": chunk_y,
                                    "label": label,
                                    "seed": 1,
                                })
                                if args.pretty:
                                    print(f"  Added Trellis job: {category}:{asset_id}_v{i} ← {image_path}")
                        else:
                            meta = generate_single_image(
                                object_prompt=prompt,
                                desired_file_name=f"{asset_id}_v1",
                                output_root=out_dir,
                                user_dir=user_dir,
                            )
                            obj["image_meta_v1"] = asdict(meta)
                            image_path = os.path.join(out_dir, os.path.basename(meta.file_path.strip(os.path.sep)))
                            trellis_jobs.append({
                                "image_meta": meta,
                                "image_path": image_path,
                                "out_dir": out_dir,
                                "asset_id": f"{asset_id}_v1",
                                "category": category,
                                "subcategory": subcategory,
                                "chunk_x": chunk_x,
                                "chunk_y": chunk_y,
                                "label": label,
                                "seed": 1,
                            })
                            if args.pretty:
                                print(f"  Added Trellis job: {category}:{asset_id}_v1 ← {image_path}")
                    except Exception as e:
                        if args.pretty:
                            print(f"  [IMAGE-GEN] [ERROR]  !! failed for {asset_id}: {e}")

            _enqueue(chunk_profile.get("placement"), "placements", placements_dir)
            _enqueue(chunk_profile.get("landmarks"), "landmarks", landmarks_dir)
            _enqueue(chunk_profile.get("resources"), "resources", resources_dir)

            if args.pretty:
                print(f"→ Generating {len(trellis_jobs)} asset(s) with Trellis...")

            gen_results = asyncio.run(_generate_chunk_assets_async(
                trellis_jobs,
                pretty=args.pretty,
                error_log_path=error_log_path,
                user_dir=user_dir
            ))

            def _assign_assets(items, results_iteratable):
                if not items:
                    return
                for obj in items:
                    _, glb = next(results_iteratable)
                    if glb:
                        obj["asset"] = glb

            results_iter = iter(gen_results)
            _assign_assets(chunk_profile.get("placement"), results_iter)
            _assign_assets(chunk_profile.get("landmarks"), results_iter)
            _assign_assets(chunk_profile.get("resources"), results_iter)

            try:
                scatter_data = scatter_chunk_for_profile(
                    profile=chunk_profile,
                    chunk_xy=(chunk_x, chunk_y),
                    counts={"placement": PLACEMENTS_COUNT, "landmarks": LANDMARKS_COUNT, "resources": RESOURCES_COUNT},
                    chunk_size_units=CHUNK_SIZE,
                    seed=None,
                    height_seed=HEIGHT_SEED,
                    moisture_seed=MOISTURE_SEED,
                    pretty=args.pretty,
                    height_override=height_map,
                    count_scale=5.0,
                )
                scatter_out = Path(chunk_label_dir) / "prop_scatter_data.json"
                with open(scatter_out, "w", encoding="utf-8") as f:
                    json.dump(scatter_data, f, ensure_ascii=False, indent=2)

                if args.pretty:
                    total_instances = sum(len(v) for v in scatter_data.values())
                    print(f"✓ Scatter wrote {scatter_out}")
                    print(f"  Objects: {len(scatter_data)} | Instances: {total_instances}")
                    for k, v in list(scatter_data.items())[:6]:
                        print(f"   - {k}: {len(v)}")
            except Exception as e:
                if args.pretty:
                    print(f"⚠️  Scatter failed for chunk [{chunk_x},{chunk_y}]: {e}")

            jpath = save_chunk_package(chunk_label_dir, chunk_x, chunk_y, chunk_profile, height_map, user_dir)
            if args.pretty:
                print(f"Saved chunk [{chunk_x},{chunk_y}] → {jpath}")

            manifest_chunks.append({
                "row": chunk_x, "col": chunk_y,
                "label": label,
                "biome_id": chunk_profile["biome_id"],
                "json_path": _rel_to_user(jpath, user_dir)
            })

            if args.pretty:
                print(f"✓ Completed chunk [{chunk_x},{chunk_y}] → {jpath}")

    t_end = int(time.time())
    duration_seconds = t_end - t_start

    openai_cost_usd = None
    cost_window = t_start - 2
    try:
        time.sleep(10)
        openai_cost_usd = float(get_cost_usd(cost_window))
        if args.pretty:
            print(f"💰 OpenAI cost since {cost_window}: ${openai_cost_usd:.4f}")
    except Exception as e:
        if args.pretty:
            print(f"⚠️  Cost probe failed: {e}")

    manifest = {
        "grid_size": [3, 3],
        "seed_labels": args.seed_labels,
        "user": args.user,
        "chunks_dir": _rel_to_user(chunks_dir, user_dir),
        "generation": {
            "started_at": datetime.fromtimestamp(t_start, tz=timezone.utc).isoformat(),
            "ended_at": datetime.fromtimestamp(t_end, tz=timezone.utc).isoformat(),
            "duration_seconds": duration_seconds,
            "openai_cost_usd": openai_cost_usd,
        }
    }

    manifest_path = os.path.join(user_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if args.pretty:
        print(f"\n World build complete.")
        print(f"✓ Manifest: {manifest_path}")
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
