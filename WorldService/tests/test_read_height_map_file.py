#!/usr/bin/env python3
"""
view_heightmap.py
Reads a .npy heightmap (float32 2D array) and prints actual values + quick stats.

Edit NPY_PATH at the bottom. No argparse.
"""

from pathlib import Path
import numpy as np

# ---------- CONFIG ----------
PRINT_PRECISION = 5
LINEWIDTH = 160
PRINT_FULL_IF_MAX_DIM = 32  # if both dims <= this, print full matrix
CENTER_CROP = 10  # size of center crop to print (NxN), set 0 to skip
WRITE_CSV = True  # save alongside .npy
CSV_SUFFIX = "_dump.csv"  # appended to the npy filename
HIST_BINS = 20  # 0 to skip histogram


# ----------------------------

def print_stats(h: np.ndarray, label: str = ""):
    if label:
        print(f"\n=== {label} ===")
    print(f"shape={h.shape}, dtype={h.dtype}")
    print(f"min={h.min():.6f}  max={h.max():.6f}  mean={h.mean():.6f}  std={h.std():.6f}")


def print_edges(h: np.ndarray):
    H, W = h.shape
    print("\n--- Edge diagnostics ---")
    edges = {
        "top": h[0, :],
        "bottom": h[-1, :],
        "left": h[:, 0],
        "right": h[:, -1],
    }
    for name, arr in edges.items():
        print(f"{name:>6}: min={arr.min():.6f}  max={arr.max():.6f}  mean={arr.mean():.6f}  std={arr.std():.6f}")
    # Peek at first few values on each edge
    k = min(16, W)
    print(f"\nTop    first {k}: {np.array2string(h[0, :k], precision=PRINT_PRECISION, suppress_small=True, max_line_width=LINEWIDTH)}")
    print(f"Bottom first {k}: {np.array2string(h[-1, :k], precision=PRINT_PRECISION, suppress_small=True, max_line_width=LINEWIDTH)}")
    k = min(16, H)
    print(f"Left   first {k}: {np.array2string(h[:k, 0], precision=PRINT_PRECISION, suppress_small=True, max_line_width=LINEWIDTH)}")
    print(f"Right  first {k}: {np.array2string(h[:k, -1], precision=PRINT_PRECISION, suppress_small=True, max_line_width=LINEWIDTH)}")


def print_center_crop(h: np.ndarray, size: int):
    if size <= 0:
        return
    H, W = h.shape
    cy, cx = H // 2, W // 2
    hy, hx = size // 2, size // 2
    y0, y1 = max(0, cy - hy), min(H, cy + hy + (size % 2))
    x0, x1 = max(0, cx - hx), min(W, cx + hx + (size % 2))
    c = h[y0:y1, x0:x1]
    print(f"\n--- Center crop {c.shape} at rows [{y0}:{y1}), cols [{x0}:{x1}) ---")
    print(np.array2string(c, precision=PRINT_PRECISION, suppress_small=True, max_line_width=LINEWIDTH))


def print_full_if_small(h: np.ndarray, limit: int):
    H, W = h.shape
    if H <= limit and W <= limit:
        print(f"\n--- Full matrix ({H}x{W}) ---")
        print(np.array2string(h, precision=PRINT_PRECISION, suppress_small=True, max_line_width=LINEWIDTH))
    else:
        print(f"\n(Matrix too large to print fully; increase PRINT_FULL_IF_MAX_DIM if needed.)")


def print_hist(h: np.ndarray, bins: int):
    if bins <= 0:
        return
    hist, edges = np.histogram(h, bins=bins, range=(float(h.min()), float(h.max())))
    print(f"\n--- Histogram ({bins} bins) ---")
    total = hist.sum()
    for i in range(len(hist)):
        lo, hi = edges[i], edges[i + 1]
        pct = 100.0 * hist[i] / total if total else 0.0
        print(f"[{lo:.4f}, {hi:.4f}): {hist[i]:6d}  ({pct:5.1f}%)")


def save_csv(h: np.ndarray, npy_path: Path, suffix: str):
    csv_path = npy_path.with_suffix("")  # strip .npy
    csv_path = csv_path.with_name(csv_path.name + suffix)
    np.savetxt(csv_path, h, delimiter=",", fmt="%.6f")
    print(f"\n✓ Wrote CSV: {csv_path}")


def main(npy_path: Path):
    if not npy_path.exists():
        raise SystemExit(f"File not found: {npy_path}")

    h = np.load(npy_path)
    if h.ndim != 2:
        print(f"Note: array has ndim={h.ndim}; showing flattened stats of entire array.")
        h2 = h.astype(np.float32).reshape(-1, 1)
        h = h2

    if not np.issubdtype(h.dtype, np.floating):
        h = h.astype(np.float32)

    np.set_printoptions(precision=PRINT_PRECISION, suppress=True, linewidth=LINEWIDTH)

    print_stats(h, label=npy_path.name)
    print_edges(h)
    print_center_crop(h, CENTER_CROP)
    print_full_if_small(h, PRINT_FULL_IF_MAX_DIM)
    print_hist(h, HIST_BINS)

    if WRITE_CSV:
        save_csv(h, npy_path, CSV_SUFFIX)


if __name__ == "__main__":
    # ---- EDIT THIS PATH ----
    NPY_PATH = Path(r"C:\Users\dejo1\Documents\GameDevelopment\BachelorThesis\Dejan\chunks\0_0__banana\chunk_0_0_height.npy")
    main(NPY_PATH)
