import numpy as np
import opensimplex


def remap_flat_mid_boost_extremes(h: np.ndarray,
                                  mid_lo: float = 0.30,
                                  mid_hi: float = 0.70,
                                  mid_gain: float = 0.20,
                                  gamma_lo: float = 0.60,
                                  gamma_hi: float = 0.60) -> np.ndarray:
    """
    Keep [mid_lo..mid_hi] relatively flat (mid_gain < 1 compresses slope there),
    exaggerate tails with gamma < 1 (more mountains/deep seas).
    """
    h = np.clip(h, 0.0, 1.0).astype(np.float32)
    center = 0.5
    lo_span = mid_lo
    hi_span = 1.0 - mid_hi

    mask_mid = (h >= mid_lo) & (h <= mid_hi)
    mask_lo = h < mid_lo
    mask_hi = h > mid_hi

    out = np.empty_like(h)

    # Mid band: compress toward center
    out[mask_mid] = center + (h[mask_mid] - center) * mid_gain

    # Low tail
    if lo_span > 1e-6:
        t = h[mask_lo] / lo_span
        out[mask_lo] = (np.power(t, gamma_lo) * lo_span)
    else:
        out[mask_lo] = h[mask_lo]

    # High tail
    if hi_span > 1e-6:
        t = (h[mask_hi] - mid_hi) / hi_span
        out[mask_hi] = mid_hi + (np.power(t, gamma_hi) * hi_span)
    else:
        out[mask_hi] = h[mask_hi]

    return np.clip(out, 0.0, 1.0)


def apply_elevation_bias_curve(h: np.ndarray, points: list[list[float]]) -> np.ndarray:
    """
    Piecewise-linear remap. points = [[x0,y0],[x1,y1],...], 0..1 monotonic in x.
    """
    pts = np.array(points, dtype=np.float32)
    xs, ys = pts[:, 0], pts[:, 1]
    h_clamped = np.clip(h, 0.0, 1.0)
    # vectorized piecewise linear
    idx = np.maximum(0, np.searchsorted(xs, h_clamped, side="right") - 1)
    idx = np.minimum(idx, len(xs) - 2)
    x0, x1 = xs[idx], xs[idx + 1]
    y0, y1 = ys[idx], ys[idx + 1]
    t = np.where(x1 > x0, (h_clamped - x0) / (x1 - x0), 0.0)
    out = y0 + t * (y1 - y0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_elevation_scale_bands(h: np.ndarray, bands: list[dict]) -> np.ndarray:
    """
    Multiply height within band ranges by scale_multiplier, then clamp to [0,1].
    Keeps continuity if bands touch; order doesn’t matter if ranges don’t overlap.
    """
    out = h.astype(np.float32).copy()
    for band in bands:
        lo, hi = band["range"]
        mult = float(band["scale_multiplier"])
        mask = (out >= lo) & (out <= hi)
        out[mask] = out[mask] * mult
    return np.clip(out, 0.0, 1.0)


def slope_from_height(h: np.ndarray, world_xy_scale: float, z_amplitude_cm: float) -> np.ndarray:
    """
    Approx slope in degrees from heightmap h in [0,1], given world XY scale (cm per sample)
    and Z amplitude (cm). Central differences, clamped to [0,90].
    """
    dz = z_amplitude_cm
    dx = dy = world_xy_scale
    gy, gx = np.gradient(h.astype(np.float32) * dz, dy, dx, edge_order=2)
    # slope = arctan( sqrt(gx^2+gy^2) )
    slope_rad = np.arctan(np.sqrt(gx * gx + gy * gy))
    return np.degrees(slope_rad).astype(np.float32)


def feather_mask(h: int, w: int, pixels: int = 10, power: float = 2.0) -> np.ndarray:
    """
    Edge mask: 0 at borders, 1 inside. 'pixels' controls fade width;
    'power' >1 sharpens the transition (safer seams).
    """
    y = np.minimum(np.arange(h), np.arange(h)[::-1])
    x = np.minimum(np.arange(w), np.arange(w)[::-1])
    yy = np.minimum.outer(y, np.zeros(w) + np.inf)
    xx = np.minimum.outer(np.zeros(h) + np.inf, x)
    d = np.minimum(yy, xx)
    t = np.clip(d / float(max(1, pixels)), 0.0, 1.0).astype(np.float32)
    mask = 0.5 - 0.5 * np.cos(np.pi * t)  # raised cosine 0..1
    mask = np.power(mask, power).astype(np.float32)
    return mask


def gauss_kernel_1d(radius=2, sigma=1.25):
    xs = np.arange(-radius, radius + 1)
    k = np.exp(-(xs * xs) / (2 * sigma * sigma))
    k /= k.sum()
    return k


def gaussian_blur(img: np.ndarray, radius=2, sigma=1.25) -> np.ndarray:
    k = gauss_kernel_1d(radius, sigma)
    tmp = np.apply_along_axis(lambda r: np.convolve(r, k, mode='same'), 1, img)
    out = np.apply_along_axis(lambda c: np.convolve(c, k, mode='same'), 0, tmp)
    return out.astype(np.float32)


def suppress_mosaic_grid_ridges(mosaic: np.ndarray, step_h: int, step_w: int,
                                ring: int = 2, alpha: float = 0.75) -> np.ndarray:
    """
    Push the mosaic's seam lines (and a small ring around them) toward the
    average of the immediately-adjacent interior rows/cols.
    - ring: how many pixels to affect on each side of the seam line (1–3 works well)
    - alpha: how strongly to pull toward neighbor average (0..1)
    """
    H, W = mosaic.shape
    out = mosaic.copy()

    # vertical seams at x = k*step_w (k = 1, 2 for a 3x3)
    for k in range(1, 3):
        x = k * step_w
        x_left = max(0, x - 1)
        x_right = min(W - 1, x + 1)
        target_col = 0.5 * (out[:, x_left] + out[:, x_right])
        for r in range(-ring, ring + 1):
            xr = np.clip(x + r, 0, W - 1)
            out[:, xr] = (1.0 - alpha) * out[:, xr] + alpha * target_col

    # horizontal seams at y = k*step_h (k = 1, 2 for a 3x3)
    for k in range(1, 3):
        y = k * step_h
        y_up = max(0, y - 1)
        y_down = min(H - 1, y + 1)
        target_row = 0.5 * (out[y_up, :] + out[y_down, :])
        for r in range(-ring, ring + 1):
            yr = np.clip(y + r, 0, H - 1)
            out[yr, :] = (1.0 - alpha) * out[yr, :] + alpha * target_row

    return out.astype(np.float32)


def downsample(img: np.ndarray, factor=2) -> np.ndarray:
    return img[::factor, ::factor]


def fractal_brownian_motion_tile(
        chunk_x: int,
        chunk_y: int,
        *,
        base_seed: int,
        tile_size: int = 64,
        frequency: float = 1 / 64,
        octaves: int = 4,
        lacunarity: float = 2.0,
        persistence: float = 0.5,
        ridged: bool = False,
) -> np.ndarray:
    try:
        generator = opensimplex.OpenSimplex(base_seed)
        noise2 = getattr(generator, "noise2d", None) or getattr(generator, "noise2")
    except AttributeError:
        opensimplex.seed(base_seed)
        noise2 = lambda x, y: opensimplex.noise2(x=x, y=y)

    grid_y, grid_x = np.mgrid[0:tile_size, 0:tile_size].astype(np.float32)
    grid_x += chunk_x * (tile_size - 1)
    grid_y += chunk_y * (tile_size - 1)
    grid_x *= frequency
    grid_y *= frequency

    amplitude = 1.0
    amplitude_sum = 0.0
    values = np.zeros((tile_size, tile_size), dtype=np.float32)

    noise2_vec = np.vectorize(lambda x, y: float(noise2(x, y)), otypes=[np.float32])

    for _ in range(octaves):
        n = noise2_vec(grid_x, grid_y)
        if ridged:
            n = 1.0 - np.abs(n)
            n = n * n
            values += amplitude * n
        else:
            values += amplitude * n

        amplitude_sum += amplitude
        amplitude *= persistence
        grid_x *= lacunarity
        grid_y *= lacunarity

    if ridged:
        values = values / amplitude_sum
    else:
        values = (values / amplitude_sum + 1.0) * 0.5

    return values.clip(0.0, 1.0).astype(np.float32)
