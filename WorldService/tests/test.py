import numpy as np

from utils.embedding import embed
from utils.upsample import upsample

v1, v2 = embed(["lush jungle", "frozen tundra"])
print("Cosine:", float(v1 @ v2))

coarse = np.linspace(0, 1, 256).reshape(16, 16).astype(np.float32)
fine = upsample(coarse, size=512)
print(fine.min(), fine.max())

from PIL import Image
from alg.biome_map import biome_tile

palette = {
    "ocean": (0, 70, 127),
    "beach": (238, 214, 175),
    "desert": (210, 180, 140),
    "savanna": (189, 183, 107),
    "plains": (85, 170, 85),
    "forest": (34, 139, 34),
    "rainforest": (0, 100, 0),
    "taiga": (46, 139, 87),
    "mountains": (139, 137, 137),
    "snow": (255, 250, 250),
}

bm = biome_tile(0, 0, semantic_hint=None, size=512)
rgb = np.dstack([np.vectorize(lambda s: palette[s][i])(bm) for i in range(3)])
Image.fromarray(rgb.astype(np.uint8)).save("../biome_debug.png")
print("Wrote biome_debug.png")

from llm.blueprint import get_chunk_blueprint

blueprint = get_chunk_blueprint(2, 3)

out = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
       for k, v in blueprint.items()}
