# llm/blueprint.py
import functools
import json
import os

import numpy as np
import openai
from dotenv import load_dotenv

from storage.cache import load as cache_load, save as cache_save

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

MODEL = "gpt-5"
TEMPERATURE = 1
GRID_RES = 8
CACHE_NAMESPACE = "blueprint"

VALID_BIOMES = {
    "ocean", "beach",
    "desert", "savanna", "plains", "forest", "rainforest",
    "mountains", "snow"
}

PROMPT_TEMPLATE = (
    "You are a world-generation AI. For the chunk at coordinates ({cx},{cy}), "
    "generate a JSON object with keys: "
    "chunk_id, grid_res, elevation, biome, features. "
    "chunk_id is a string in the format '{cx}_{cy}'. "
    "grid_res must be {grid}. elevation is a {grid}x{grid} array of floats 0–1 showing height. "
    "biome is a {grid}x{grid} array of strings, each one of: "
    "ocean, beach, desert, savanna, plains, forest, rainforest, mountains, snow. "
    "Include at least three different biome types in the output. "
    "features is an array of up to 5 objects with "
    "type (e.g., river, lake, peak, ruins) and coordinates. "
    "Output only the raw JSON object."
)


def _edge_hints(cx: int, cy: int):
    def r(arr):  # round to 2 dp
        return [round(v, 2) for v in arr]

    hints = {}
    north = cache_load(CACHE_NAMESPACE, cx, cy + 1)
    south = cache_load(CACHE_NAMESPACE, cx, cy - 1)
    west = cache_load(CACHE_NAMESPACE, cx - 1, cy)
    east = cache_load(CACHE_NAMESPACE, cx + 1, cy)

    if north: hints["north_edge"] = r(north["elevation"][-1].tolist())
    if south: hints["south_edge"] = r(south["elevation"][0].tolist())
    if west:  hints["west_edge"] = r([row[-1] for row in west["elevation"]])
    if east:  hints["east_edge"] = r([row[0] for row in east["elevation"]])
    return hints


def _call_model(prompt: str) -> dict:
    response = openai.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_completion_tokens=5000,
        reasoning_effort="low",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    print(f"OpenAI response: {response.choices[0]}")
    return json.loads(response.choices[0].message.content)


@functools.lru_cache(maxsize=1024)
def get_chunk_blueprint(cx: int, cy: int) -> dict:
    cache_key = (CACHE_NAMESPACE, cx, cy)
    if cached := cache_load(*cache_key):
        return cached

    edges = _edge_hints(cx, cy)
    edge_json = "{}"
    if not edges or len(edges) == 0:
        print(f"No edge hints found for chunk ({cx}, {cy}), generating without hints.")
    else:
        edge_json = json.dumps(edges)

    print(f"Using edge hints for chunk ({cx}, {cy}): {edge_json}")

    prompt = (
            PROMPT_TEMPLATE.format(cx=cx, cy=cy, grid=GRID_RES)
            + f"\nHere are neighbouring edges you must match exactly: {edge_json}"
    )

    print(f"Generating blueprint for chunk ({cx}, {cy}) with prompt:\n{prompt}")
    blueprint = _call_model(prompt)

    elevation = np.array(blueprint["elevation"], dtype=np.float32)
    elevation = np.clip(elevation, 0.0, 1.0)

    biome = np.array(blueprint["biome"])
    if biome.shape != (GRID_RES, GRID_RES):
        raise ValueError("Invalid biome grid shape: " + str(biome.shape))
    if not set(np.unique(biome)).issubset(VALID_BIOMES):
        raise ValueError("Invalid biome values: " + str(np.unique(biome)))

    blueprint["elevation"] = elevation
    blueprint["biome"] = biome
    blueprint["grid_res"] = GRID_RES
    blueprint["cx"] = cx
    blueprint["cy"] = cy

    cache_save(blueprint, *cache_key)
    return blueprint
