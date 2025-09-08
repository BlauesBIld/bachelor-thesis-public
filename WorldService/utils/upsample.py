# utils/upsample.py

import numpy as np
from noise import snoise2
from scipy.ndimage import zoom


def upsample(coarse: np.ndarray,
             size: int = 64,
             simplex_weight: float = 0.4,
             scale: float = 0.003,
             octaves: int = 6) -> np.ndarray:
    grid = coarse.shape[0]
    print("Upsampling grid : ", grid)
    hi = zoom(coarse, size / grid, order=3).astype(np.float32)
    for y in range(size):
        for x in range(size):
            n = (snoise2(x * scale, y * scale, octaves=octaves) + 1) * 0.5
            hi[y, x] = (1 - simplex_weight) * hi[y, x] + simplex_weight * n
    return np.clip(hi, 0.0, 1.0)
