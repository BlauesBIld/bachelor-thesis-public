from __future__ import annotations

from typing import Tuple

import numpy as np

from alg.noise_gen import moisture_tile, height_tile
from utils.embedding import embed

BIOMES: Tuple[str, ...] = (
    "ocean", "beach",
    "desert", "savanna", "plains", "forest", "rainforest",
    "mountains", "snow",
)
_BIOME_VECS = embed(BIOMES)


def _pick_biome_by_semantics(prompt: str) -> str:
    sims = _BIOME_VECS @ embed(prompt)  # cosine similarities
    return BIOMES[int(np.argmax(sims))]


def biome_tile(
        cx: int,
        cy: int,
        size: int = 256,
        *,
        height: np.ndarray | None = None,
        moisture: np.ndarray | None = None,
        semantic_hint: str | None = None,
) -> np.ndarray:
    if height is None:
        height = height_tile(cx, cy, size)
    if moisture is None:
        moisture = moisture_tile(cx, cy, size)

    biomes = np.empty((size, size), dtype="U10")

    for y in range(size):
        for x in range(size):
            height_value, moisture_value = height[y, x], moisture[y, x]

            if height_value < 0.18:
                biome = "ocean"
            elif height_value < 0.23:
                biome = "beach"

            elif height_value > 0.92:
                biome = "snow"
            elif height_value > 0.80:
                biome = "mountains"
            else:
                if moisture_value < 0.30:
                    biome = "desert" if height_value < 0.45 else "savanna"
                elif moisture_value < 0.60:
                    biome = "plains" if height_value < 0.60 else "forest"
                else:
                    biome = "rainforest" if height_value < 0.60 else "forest"
            biomes[y, x] = biome

    if semantic_hint:
        biomes[:] = _pick_biome_by_semantics(semantic_hint)

    return biomes
