# prop_scatter.py
# Scatter props guided by suitability from moisture, slope, elevation — with per-object densities & filters.

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional, Callable

import numpy as np

# Optional: same generator used in main.py
try:
    from alg.noise_gen import fractal_brownian_motion_tile
except Exception:
    fractal_brownian_motion_tile = None  # regen disabled if import fails

# ------------------- Defaults & knobs -------------------
DEFAULT_ALIGN_TO_NORMAL = {
    "placement": True,
    "landmarks": False,
    "resources": False,
}

DEFAULT_CHUNK_SIZE_UNITS = 512.0  # meters

# Seeds (keep in sync with main.py)
DEFAULT_HEIGHT_SEED = 13061
DEFAULT_MOISTURE_SEED = 27110


@dataclass
class SuitabilityParams:
    moisture_exp: float = 1.35
    slope_weight: float = 0.55
    elev_drop_height: float = 0.65
    elev_drop_steepness: float = 10.0
    noise_weight: float = 0.10
    gauss_smooth_sigma: float = 0.75


# -------------------------------------------------------
# Small utilities
# -------------------------------------------------------

def _slug(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]", "", s)
    return s


def _resize_bilinear(src: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = int(target_hw[0]), int(target_hw[1])
    sh, sw = src.shape
    if (sh, sw) == (th, tw):
        return src.astype(np.float32, copy=False)

    ys = np.linspace(0.0, 1.0, th, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, tw, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    sx = xx * (sw - 1)
    sy = yy * (sh - 1)
    x0 = np.floor(sx).astype(np.int32);
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, sw - 1);
    y1 = np.clip(y0 + 1, 0, sh - 1)
    tx = (sx - x0).astype(np.float32);
    ty = (sy - y0).astype(np.float32)

    Ia = src[y0, x0]
    Ib = src[y0, x1]
    Ic = src[y1, x0]
    Id = src[y1, x1]
    top = Ia * (1 - tx) + Ib * tx
    bot = Ic * (1 - tx) + Id * tx
    out = top * (1 - ty) + bot * ty
    return out.astype(np.float32)


def _extract_scale_range(obj: Dict[str, Any]) -> Tuple[float, float, bool]:
    min_s, max_s = 1.0, 1.0
    if "scale_range" in obj and isinstance(obj["scale_range"], (list, tuple)) and len(obj["scale_range"]) == 2:
        min_s, max_s = float(obj["scale_range"][0]), float(obj["scale_range"][1])
    elif "scale" in obj:
        v = obj["scale"]
        if isinstance(v, dict) and "min" in v and "max" in v:
            min_s, max_s = float(v["min"]), float(v["max"])
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            min_s, max_s = float(v[0]), float(v[1])
    if max_s < min_s:
        min_s, max_s = max_s, min_s
    allow_non_uniform = bool(obj.get("non_uniform_scale", False))
    return (min_s, max_s, allow_non_uniform)


def _gauss_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr
    radius = max(1, int(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma * sigma))
    k /= k.sum()

    def convolve1d(a: np.ndarray, k_: np.ndarray, axis: int) -> np.ndarray:
        pad = len(k_) // 2
        a_pad = np.pad(a, [(pad, pad), (pad, pad)], mode="reflect")
        if axis == 0:
            out = np.apply_along_axis(lambda r: np.convolve(r, k_, mode="valid"), 0, a_pad)
        else:
            out = np.apply_along_axis(lambda r: np.convolve(r, k_, mode="valid"), 1, a_pad)
        return out

    tmp = convolve1d(arr, k, axis=0)
    out = convolve1d(tmp, k, axis=1)
    return out


def _sobel_slope(height: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(height, dtype=np.float32)
    gy = np.zeros_like(height, dtype=np.float32)
    gx[1:-1, 1:-1] = (
            -1 * height[:-2, :-2] + 1 * height[:-2, 2:]
            - 2 * height[1:-1, :-2] + 2 * height[1:-1, 2:]
            - 1 * height[2:, :-2] + 1 * height[2:, 2:]
    )
    gy[1:-1, 1:-1] = (
            -1 * height[:-2, :-2] + -2 * height[:-2, 1:-1] + -1 * height[:-2, 2:]
            + 1 * height[2:, :-2] + 2 * height[2:, 1:-1] + 1 * height[2:, 2:]
    )
    slope = np.hypot(gx, gy)
    p95 = np.percentile(slope, 95.0) or 1.0
    slope = np.clip(slope / p95, 0.0, 1.0).astype(np.float32)
    return slope


def _slope_degrees(height: np.ndarray) -> np.ndarray:
    h = height.astype(np.float32, copy=False)
    gy, gx = np.gradient(h, 1.0, 1.0, edge_order=2)  # central differences
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    return np.degrees(slope_rad).astype(np.float32)


def _soft_mask_gauss(mask01: np.ndarray, sigma: float = 0.75) -> np.ndarray:
    m = mask01.astype(np.float32, copy=False)
    if sigma > 0.0:
        m = _gauss_blur(m, sigma)
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def _apply_terrain_constraints(
        *,
        suitability: np.ndarray,
        height01: np.ndarray,
        slope_deg: np.ndarray,
        water_level: Optional[float],
        slope_limits_deg: Optional[Dict[str, Any]],
        soften_sigma: float = 0.75,
        pretty: bool = False,
) -> np.ndarray:
    s = suitability.astype(np.float32, copy=False)

    # Water mask
    # if water_level is not None:
    #    try:
    #        wl = float(water_level)
    #        water_mask = (height01 > wl).astype(np.float32)  # 1 = allowed
    #        water_mask = _soft_mask_gauss(water_mask, soften_sigma)
    #        s *= water_mask
    #        if pretty:
    #            wfrac = float((height01 <= wl).mean())
    #            print(f"  [scatter] water_level={wl:.3f} → masked {wfrac * 100:.1f}% cells")
    #    except Exception:
    #        if pretty:
    #            print("  [scatter] water_level invalid; skipping")

    # Slope limits mask
    if slope_limits_deg is not None and isinstance(slope_limits_deg, dict):
        try:
            smin = float(slope_limits_deg.get("min", 0.0))
            smax = float(slope_limits_deg.get("max", 90.0))
            valid = ((slope_deg >= smin) & (slope_deg <= smax)).astype(np.float32)
            valid = _soft_mask_gauss(valid, soften_sigma)
            s *= valid
            if pretty:
                vfrac = float(valid.mean())
                print(f"  [scatter] slope_limits_deg=[{smin:.1f},{smax:.1f}] → kept {vfrac * 100:.1f}% cells (soft)")
        except Exception:
            if pretty:
                print("  [scatter] slope_limits_deg invalid; skipping")

    mx = float(s.max())
    if mx > 1e-6:
        s = s / mx
    else:
        s = np.zeros_like(s, dtype=np.float32)

    return s


def _derive_suitability_params(height_props: Dict[str, Any], moisture_props: Dict[str, Any]) -> SuitabilityParams:
    freq = float(height_props.get("frequency", 0.05))
    octv = int(height_props.get("octaves", 3))
    ridged = bool(height_props.get("ridged", False))

    rugged = float(np.clip(freq * 20.0, 0.0, 1.0))

    slope_weight = float(np.clip(0.45 + 0.25 * rugged + 0.02 * (octv - 3), 0.35, 0.80))
    gauss_sigma = float(np.clip(0.60 + 2.0 * rugged, 0.40, 2.50))
    elev_drop_height = float(np.clip(0.58 + 0.20 * rugged - (0.05 if ridged else 0.0), 0.45, 0.85))

    return SuitabilityParams(
        moisture_exp=1.35,
        slope_weight=slope_weight,
        elev_drop_height=elev_drop_height,
        elev_drop_steepness=10.0,
        noise_weight=0.10,
        gauss_smooth_sigma=gauss_sigma,
    )


def _suitability(height: np.ndarray, moisture: np.ndarray, rng: np.random.Generator, P: SuitabilityParams) -> np.ndarray:
    h = np.clip(height, 0.0, 1.0).astype(np.float32)
    m = np.clip(moisture, 0.0, 1.0).astype(np.float32)

    slope = _sobel_slope(h)
    flat_pref = 1.0 - slope
    moist_pref = m ** P.moisture_exp

    # smooth logistic drop with elevation
    elev_penalty = 1.0 / (1.0 + np.exp(P.elev_drop_steepness * (h - P.elev_drop_height)))

    base = moist_pref * (1.0 - P.slope_weight + P.slope_weight * flat_pref) * elev_penalty

    # gentle noise (keeps low-value cells low)
    noise = rng.random(base.shape, dtype=np.float32)
    base = np.clip((1.0 - P.noise_weight) * base + P.noise_weight * base * noise, 0.0, 1.0)

    if P.gauss_smooth_sigma > 0:
        base = _gauss_blur(base, P.gauss_smooth_sigma)

    mx = float(np.max(base))
    if mx > 1e-6:
        base = base / mx
    return base.astype(np.float32)


def _instances_for_object(
        rng: np.random.Generator,
        *,
        count: int,
        positions: List[Tuple[float, float]],
        yaw_degrees: Tuple[float, float] = (0.0, 360.0),
        scale_range: Tuple[float, float, bool] = (1.0, 1.0, False),
        align_to_normal_default: bool = False,
        obj_align_override: Optional[bool] = None,
        category: str,
) -> List[Dict[str, Any]]:
    min_scale, max_scale, allow_non_uniform = scale_range
    out: List[Dict[str, Any]] = []
    use = min(count, len(positions))
    for i in range(use):
        x, y = positions[i]
        yaw = float(rng.uniform(yaw_degrees[0], yaw_degrees[1]))

        if min_scale == max_scale:
            s = min_scale
        else:
            s = float(rng.uniform(min_scale, max_scale))

        if allow_non_uniform:
            sx = float(np.clip(rng.normal(loc=s, scale=0.15 * s), min_scale, max_scale))
            sy = float(np.clip(rng.normal(loc=s, scale=0.15 * s), min_scale, max_scale))
            sz = float(np.clip(rng.normal(loc=s, scale=0.15 * s), min_scale, max_scale))
        else:
            sx = sy = sz = s

        align_to_normal = obj_align_override if obj_align_override is not None else align_to_normal_default

        asset_version = 1

        if category == "placement":
            asset_version = rng.integers(1, 4)

        out.append({
            "version": "v" + str(asset_version),
            "pos": [round(float(x), 3), round(float(y), 3)],
            "yaw": round(yaw, 3),
            "scale": [round(sx, 3), round(sy, 3), round(sz, 3)],
            "align_to_normal": bool(align_to_normal),
        })
    return out


def _seed_from_biome_and_chunk(biome_id: str, cx: int, cy: int, fallback_seed: Optional[int]) -> int:
    base = 0x9E3779B97F4A7C15
    mix = hash((str(biome_id), int(cx), int(cy))) & 0xFFFFFFFF
    if fallback_seed is None:
        return (mix ^ (base & 0xFFFFFFFF)) & 0xFFFFFFFF
    return (mix ^ (int(fallback_seed) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    mn, mx = float(arr.min()), float(arr.max())
    if mx > mn:
        return ((arr - mn) / (mx - mn)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def _generate_maps_from_props(
        *,
        height_props: Dict[str, Any],
        moisture_props: Dict[str, Any],
        chunk_x: int,
        chunk_y: int,
        height_seed: int,
        moisture_seed: int,
        pretty: bool
) -> Tuple[np.ndarray, np.ndarray]:
    if fractal_brownian_motion_tile is None:
        raise RuntimeError("Noise generator unavailable: alg.noise_gen.fractal_brownian_motion_tile not importable")

    if pretty:
        print("  [scatter] Generating height/moisture from profile.maps…")

    height = fractal_brownian_motion_tile(
        chunk_y, chunk_x,
        octaves=int(height_props.get("octaves", 3)),
        frequency=float(height_props.get("frequency", 0.05)),
        lacunarity=float(height_props.get("lacunarity", 2.0)),
        persistence=float(height_props.get("persistence", 0.5)),
        ridged=bool(height_props.get("ridged", False)),
        base_seed=int(height_seed),
    ).astype(np.float32)

    moisture = fractal_brownian_motion_tile(
        chunk_y, chunk_x,
        octaves=int(moisture_props.get("octaves", 3)),
        frequency=float(moisture_props.get("frequency", 0.05)),
        lacunarity=float(moisture_props.get("lacunarity", 2.0)),
        persistence=float(moisture_props.get("persistence", 0.5)),
        ridged=bool(moisture_props.get("ridged", False)),
        base_seed=int(moisture_seed),
    ).astype(np.float32)

    return _normalize_01(height), _normalize_01(moisture)


# ------------------- NEW helpers for per-object controls -------------------

def _bilinear_sample(arr: np.ndarray, u: float, v: float) -> float:
    h, w = arr.shape
    x = np.clip(u, 0.0, 1.0) * (w - 1)
    y = np.clip(v, 0.0, 1.0) * (h - 1)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    tx, ty = x - x0, y - y0
    a = arr[y0, x0] * (1 - tx) + arr[y0, x1] * tx
    b = arr[y1, x0] * (1 - tx) + arr[y1, x1] * tx
    return float(a * (1 - ty) + b * ty)


def _obj_target_count(obj: Dict[str, Any], chunk_size_units: float) -> Optional[int]:
    """Return target instance count from density_per_m2 and max_instances_per_chunk."""
    dens = obj.get("density_per_m2", None)
    mxc = obj.get("max_instances_per_chunk", None)
    if dens is None and mxc is None:
        return None
    area = float(chunk_size_units) * float(chunk_size_units)  # meters^2
    n = int(round(float(dens) * area)) if dens is not None else 10 ** 9
    if mxc is not None:
        n = min(n, int(mxc))
    return max(0, n)


def _range_ok(v: np.ndarray, r: Optional[List[float]]) -> np.ndarray:
    if not (isinstance(r, (list, tuple)) and len(r) == 2):
        return np.ones_like(v, dtype=np.float32)
    lo, hi = float(r[0]), float(r[1])
    return ((v >= lo) & (v <= hi)).astype(np.float32)


def _object_filter_mask(
        *, height01: np.ndarray, moisture01: np.ndarray, slope_deg: np.ndarray,
        obj: Dict[str, Any], water_level: Optional[float], water_clearance: float
) -> np.ndarray:
    """1 where the object-specific filters allow placement; also enforces above-water."""
    f = obj.get("filters", {}) or {}
    m_h = _range_ok(height01, f.get("elevation"))
    m_m = _range_ok(moisture01, f.get("moisture"))
    m_s = _range_ok(slope_deg, f.get("slope_deg"))
    mask = (m_h * m_m * m_s).astype(np.float32)

    # hard water guard
    # if water_level is not None:
    #    wl = float(water_level) + float(water_clearance)
    #    mask = mask * (height01 > wl).astype(np.float32)
    return mask


def _apply_clusters_bias(
        rng: np.random.Generator,
        base_suit: np.ndarray,
        n_clusters: int,
        radius_m: float,
        falloff: float,
        chunk_size_units: float
) -> np.ndarray:
    """Bias suitability toward randomly chosen cluster centers."""
    if n_clusters <= 0 or radius_m <= 0:
        return base_suit
    h, w = base_suit.shape
    centers = rng.random((n_clusters, 2), dtype=np.float32)  # (u,v) in [0,1]
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    xs = xs / (w - 1)
    ys = ys / (h - 1)
    acc = np.zeros_like(base_suit, dtype=np.float32)
    for cx, cy in centers:
        dx = (xs - cx) * chunk_size_units
        dy = (ys - cy) * chunk_size_units
        d = np.sqrt(dx * dx + dy * dy)
        r = float(radius_m)
        k = np.clip(1.0 - (d / r), 0.0, 1.0) ** float(max(falloff, 0.01))
        acc = np.maximum(acc, k)
    biased = np.clip(0.5 * base_suit + 0.5 * np.maximum(base_suit, acc * base_suit), 0.0, 1.0)
    mx = float(biased.max())
    return biased / mx if mx > 1e-6 else biased


def _sample_with_min_dist(
        rng: np.random.Generator,
        suitability: np.ndarray,
        n: int,
        chunk_size: float,
        min_dist_m: float
) -> List[Tuple[float, float]]:
    """Greedy dart throwing over weighted cells; ensures pairwise spacing >= min_dist_m."""
    h, w = suitability.shape
    probs = suitability.reshape(-1).astype(np.float64)
    s = probs.sum()
    if s <= 0:
        probs = None  # uniform fallback
    else:
        probs /= s

    cell_w = chunk_size / float(w)
    cell_h = chunk_size / float(h)
    pts: List[Tuple[float, float]] = []

    def ok(x: float, y: float) -> bool:
        if min_dist_m <= 0 or not pts:
            return True
        md2 = min_dist_m * min_dist_m
        for (px, py) in pts:
            dx, dy = (x - px), (y - py)
            if dx * dx + dy * dy < md2:
                return False
        return True

    tries = max(64, 6 * n)
    for _ in range(tries):
        if probs is None:
            xi = rng.integers(0, w);
            yi = rng.integers(0, h)
        else:
            idx = rng.choice(probs.size, p=probs)
            yi, xi = divmod(idx, w)
        jx = float(rng.uniform(0.15, 0.85))
        jy = float(rng.uniform(0.15, 0.85))
        x = (xi + jx) * cell_w
        y = (yi + jy) * cell_h
        if ok(x, y):
            pts.append((x, y))
            if len(pts) >= n:
                break
    return pts


# -------------------------------------------------------
# Public API
# -------------------------------------------------------

def scatter_chunk_for_profile(
        profile: Dict[str, Any],
        chunk_xy: Tuple[int, int],
        *,
        counts: Dict[str, int],
        chunk_size_units: float = DEFAULT_CHUNK_SIZE_UNITS,
        seed: Optional[int] = None,
        height_seed: int = DEFAULT_HEIGHT_SEED,
        moisture_seed: int = DEFAULT_MOISTURE_SEED,
        pretty: bool = False,
        height_override: Optional[np.ndarray] = None,  # supply the real shaped/blurred height map if available
        count_scale: float = 1.0,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Returns: { object_slug: [ {pos,yaw,scale,align_to_normal}, ... ], ... }
    """
    chunk_x, chunk_y = int(chunk_xy[0]), int(chunk_xy[1])

    biome_id = str(profile.get("biome_id", "biome"))
    rng = np.random.default_rng(_seed_from_biome_and_chunk(biome_id, chunk_x, chunk_y, seed))

    # --- Load map properties from profile ---
    maps = profile.get("maps") or {}
    height_props = maps.get("height") or {}
    moisture_props = maps.get("moisture") or {}

    terrain = profile.get("terrain") or {}
    # Note: we add water_clearance later at usage sites
    water_level = terrain.get("water_level", None)  # float in [0,1]
    slope_limits_deg = terrain.get("slope_limits_deg", None)  # {"min":..., "max":...}

    if pretty:
        print(f"  [scatter] Using height props: {height_props}")
        print(f"  [scatter] Using moisture props: {moisture_props}")

    # --- Generate maps using those properties (or override height) ---
    height, moisture = _generate_maps_from_props(
        height_props=height_props,
        moisture_props=moisture_props,
        chunk_x=chunk_x,
        chunk_y=chunk_y,
        height_seed=height_seed,
        moisture_seed=moisture_seed,
        pretty=pretty,
    )
    if height_override is not None:
        height = _normalize_01(height_override.astype(np.float32))

    if moisture.shape != height.shape:
        moisture = _resize_bilinear(moisture, height.shape)

    # (Optional, but helpful while debugging)
    if pretty:
        print(f"  [scatter] height shape:   {height.shape}")
        print(f"  [scatter] moisture shape: {moisture.shape}")
    # --- Suitability ---
    P = _derive_suitability_params(height_props, moisture_props)
    slope_deg = _slope_degrees(height)
    suit = _suitability(height, moisture, rng, P)

    # DEFENSIVE COERCE: ensure suit matches height
    if suit.shape != height.shape:
        suit = _resize_bilinear(suit, height.shape)

    # keep terrain constraints call as you had it (or with your chosen water logic)
    suit = _apply_terrain_constraints(
        suitability=suit,
        height01=height,
        slope_deg=slope_deg,
        water_level=None,
        slope_limits_deg=slope_limits_deg,
        soften_sigma=0.75,
        pretty=pretty,
    )

    result: Dict[str, List[Dict[str, Any]]] = {}

    def handle_category(cat_key: str):
        arr = profile.get(cat_key) or []
        if not isinstance(arr, list) or len(arr) == 0:
            return

        # Category-wide default if object has no density/max cap:
        per_obj_fallback = int(counts.get(cat_key, 0))

        for obj in arr:
            obj_id = obj.get("id") or obj.get("asset_id") or f"{cat_key}_obj"
            key = _slug(str(obj_id))

            # --- per-object count ---
            n = _obj_target_count(obj, chunk_size_units)

            if n is not None and count_scale != 1.0:
                n = max(0, int(round(float(n) * count_scale)))

            if n is None:
                mult = float(obj.get("scatter_multiplier", 1.0))
                n = max(0, int(round(per_obj_fallback * mult)))
            if n <= 0:
                continue

            # --- object filter mask (height/moisture/slope + above-water guard with clearance) ---
            obj_mask = _object_filter_mask(
                height01=height, moisture01=moisture, slope_deg=slope_deg,
                obj=obj, water_level=None, water_clearance=0.0
            )

            print(f" obj mask shape: {obj_mask.shape}, suit shape: {suit.shape}")

            if obj_mask.shape != suit.shape:
                obj_mask = _resize_bilinear(obj_mask, suit.shape)

            obj_suit = (suit * obj_mask).astype(np.float32)

            mx = float(obj_suit.max())
            if mx <= 1e-6:
                if pretty:
                    print(f"  [scatter] {key}: no valid cells after filters; skipping")
                continue
            obj_suit /= mx

            # --- optional clustering bias ---
            cl = obj.get("cluster") or {}
            if bool(cl.get("enabled", False)):
                # heuristic: ~1 cluster per 10 instances
                k = max(1, int(round(n / 10)))
                radius_m = float(cl.get("radius_m", 5.0))
                falloff = float(cl.get("falloff", 0.5))
                obj_suit = _apply_clusters_bias(rng, obj_suit, k, radius_m, falloff, chunk_size_units)

            # --- spacing via avoid_radius_m ---
            avoid_r = float(obj.get("avoid_radius_m", 0.0))
            positions = _sample_with_min_dist(rng, obj_suit, n=n, chunk_size=chunk_size_units, min_dist_m=avoid_r)

            placed = len(positions)
            if placed < n and pretty:
                print(f"  [scatter] {key}: placed {placed}/{n} (filters/spacing limited capacity)")

            # --- yaw & scale ---
            yaw_deg = float(obj.get("yaw_random_deg", 360.0))
            yaw_range = (-yaw_deg * 0.5, yaw_deg * 0.5) if yaw_deg < 360.0 else (0.0, 360.0)
            scale_range = _extract_scale_range(obj)
            obj_align = obj.get("align_to_normal")
            if obj_align is not None:
                obj_align = bool(obj_align)

            instances = _instances_for_object(
                rng,
                count=placed,
                positions=positions,
                yaw_degrees=yaw_range,
                scale_range=scale_range,
                align_to_normal_default=DEFAULT_ALIGN_TO_NORMAL.get(cat_key, False),
                obj_align_override=obj_align,
                category=cat_key
            )
            if instances:
                result.setdefault(key, []).extend(instances)

    for cat in ("placement", "landmarks", "resources"):
        handle_category(cat)

    return result
