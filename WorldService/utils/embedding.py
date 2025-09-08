from functools import lru_cache
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    return SentenceTransformer(_MODEL_NAME)


def embed(text: Union[str, List[str]]) -> np.ndarray:
    if isinstance(text, str):
        text = [text]

    model = _load_model()
    vecs = model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    return vecs[0] if len(vecs) == 1 else vecs
