# llm/hybrid.py
from typing import Tuple

import numpy as np

from alg.noise_gen import height_tile
from llm.blueprint import get_chunk_blueprint
from utils.upsample import upsample

CHUNK_RES = 256
DELTA_SCALE = 20.0
SEED_SALT = 31_337


def hybrid_height(chunk_x: int, chunk_y: int, seed: int) -> Tuple[np.ndarray, dict]:
    meta = {}
    true_seed = (seed ^ SEED_SALT) & 0xFFFFFFFF
    rng = np.random.default_rng(true_seed)

    noise_hm = height_tile(chunk_x, chunk_y, CHUNK_RES, rng)

    delta_grid = get_chunk_blueprint(chunk_x, chunk_y, rng.integers(0, 2 ** 31))

    delta_hm = upsample(delta_grid["elevation"], CHUNK_RES).astype(np.float32) * DELTA_SCALE

    hybrid = (noise_hm + delta_hm) / 2

    meta["seed"] = int(true_seed)
    meta["min/max"] = (float(hybrid.min()), float(hybrid.max()))
    return hybrid.astype(np.float32), meta
