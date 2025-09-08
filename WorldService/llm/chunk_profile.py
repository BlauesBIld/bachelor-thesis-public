# biome_author_min.py
from dotenv import load_dotenv
from openai import OpenAI
import argparse, json, re, sys
from typing import Any, Dict, List

load_dotenv()
client = OpenAI()

BIOME_SCHEMA = {
    "name": "biome_definition_min_v4_single_object",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "biome_label",
            "display_name",
            "version",
            "maps",
            "terrain",
            "placement",
            "landmarks",
            "resources",
            "gameplay"
        ],
        "properties": {
            "biome_label": {"type": "string", "minLength": 1},
            "display_name": {"type": "string", "minLength": 1},
            "version": {"type": "string", "pattern": "^\\d+\\.\\d+\\.\\d+$"},

            "maps": {
                "type": "object",
                "required": ["height", "moisture"],
                "additionalProperties": False,
                "properties": {
                    "height": {
                        "type": "object",
                        "required": ["frequency", "octaves", "lacunarity", "persistence"],
                        "additionalProperties": False,
                        "properties": {
                            "frequency": {"type": "number", "minimum": 0},
                            "octaves": {"type": "integer", "minimum": 1, "maximum": 8},
                            "lacunarity": {"type": "number", "minimum": 1},
                            "persistence": {"type": "number", "minimum": 0, "maximum": 1},
                            "ridged": {"type": "boolean", "default": False}
                        }
                    },
                    "moisture": {
                        "type": "object",
                        "required": ["frequency", "octaves", "lacunarity", "persistence"],
                        "additionalProperties": False,
                        "properties": {
                            "frequency": {"type": "number", "minimum": 0},
                            "octaves": {"type": "integer", "minimum": 1, "maximum": 8},
                            "lacunarity": {"type": "number", "minimum": 1},
                            "persistence": {"type": "number", "minimum": 0, "maximum": 1}
                        }
                    }
                }
            },

            "terrain": {
                "type": "object",
                "required": ["elevation_bias_curve", "elevation_scale_bands", "slope_limits_deg", "water_level", "color_bands"],
                "additionalProperties": False,
                "properties": {
                    "elevation_bias_curve": {
                        "type": "array",
                        "minItems": 2,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number"}
                        },
                        "description": "Pairs of [elev_norm, bias]; each inner array length=2."
                    },
                    "elevation_scale_bands": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["range", "scale_multiplier"],
                            "additionalProperties": False,
                            "properties": {
                                "range": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number"},
                                    "description": "[low, high] in 0..1"
                                },
                                "scale_multiplier": {"type": "number", "minimum": 0, "maximum": 5}
                            }
                        }
                    },
                    "slope_limits_deg": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "min": {"type": "number", "minimum": 0, "maximum": 90, "default": 0},
                            "max": {"type": "number", "minimum": 0, "maximum": 90, "default": 90}
                        }
                    },
                    "water_level": {"type": "number", "minimum": 0, "maximum": 1},

                    "color_bands": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Exactly 4 ordered height color bands that fully cover [0,1] without gaps or overlaps.",
                        "items": {
                            "type": "object",
                            "required": ["range", "color_rgb"],
                            "additionalProperties": False,
                            "properties": {
                                "range": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                                    "description": "[low, high] height range in 0..1."
                                },
                                "color_rgb": {
                                    "type": "array",
                                    "minItems": 3,
                                    "maxItems": 3,
                                    "items": {"type": "number", "minimum": 0, "maximum": 1},
                                    "description": "RGB color as floats in 0..1, e.g., [0.86, 0.78, 0.47] for sand yellow."
                                }
                            }
                        }
                    }
                }
            },

            "placement": {
                "type": "array",
                "description": "Static environment objects (trees, bushes, grass, rocks, mushrooms, etc.).",
                "items": {
                    "type": "object",
                    "required": ["id", "category", "density_per_m2", "asset_hint", "image_prompt"],
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "category": {
                            "type": "string",
                            "enum": ["tree", "bush", "grass", "flower", "rock", "mushroom", "debris", "other"]
                        },
                        "asset_hint": {"type": "string"},
                        "image_prompt": {"type": "string", "minLength": 10},
                        "density_per_m2": {"type": "number", "minimum": 0},
                        "scale_range": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number", "minimum": 0.01},
                            "default": [0.8, 1.2]
                        },
                        "yaw_random_deg": {"type": "number", "minimum": 0, "maximum": 180, "default": 180},
                        "cluster": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "enabled": {"type": "boolean", "default": False},
                                "radius_m": {"type": "number", "minimum": 0, "default": 3},
                                "falloff": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5}
                            }
                        },
                        "avoid_radius_m": {"type": "number", "minimum": 0, "default": 0},
                        "max_instances_per_chunk": {"type": "integer", "minimum": 0, "default": 0},
                        "filters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "elevation": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 1}
                                },
                                "slope_deg": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 90}
                                },
                                "moisture": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 1}
                                }
                            }
                        }
                    }
                }
            },

            "landmarks": {
                "type": "array",
                "description": "Rare, placeable single-object set-pieces (e.g., monolith, giant carved mask).",
                "items": {
                    "type": "object",
                    "required": ["id", "count_per_chunk", "image_prompt"],
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "asset": {"type": "string", "description": "Optional prebuilt GLB/asset path. If omitted, use image."},
                        "image_prompt": {"type": "string", "minLength": 10},
                        "count_per_chunk": {"type": "integer", "minimum": 0},
                        "place_on_flat_only": {"type": "boolean", "default": True},
                        "min_clear_radius_m": {"type": "number", "minimum": 0, "default": 5}
                    }
                },
                "default": []
            },

            "resources": {
                "type": "array",
                "description": "Collectibles players can pick up. Generated from a single-object image or prebuilt asset.",
                "items": {
                    "type": "object",
                    "required": ["id", "rarity", "cluster_size", "image_prompt"],
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "rarity": {"type": "string", "enum": ["common", "uncommon", "rare", "epic"]},
                        "cluster_size": {"type": "integer", "minimum": 1},
                        "distribution": {
                            "type": "string",
                            "enum": ["poisson", "perlin", "blue_noise"],
                            "default": "poisson"
                        },
                        "pickup_item_id": {"type": "string"},
                        "respawn_seconds": {"type": "integer", "minimum": 0, "default": 0},
                        "image_prompt": {"type": "string", "minLength": 10},
                        "filters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "elevation": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 1}
                                },
                                "slope_deg": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 90}
                                },
                                "moisture": {
                                    "type": "array",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {"type": "number", "minimum": 0, "maximum": 1}
                                }
                            }
                        }
                    }
                },
                "default": []
            },

            "gameplay": {
                "type": "object",
                "additionalProperties": False,
                "required": ["movement_multiplier", "environment_damage_per_sec"],
                "properties": {
                    "movement_multiplier": {"type": "number", "minimum": 0.1, "maximum": 3, "default": 1},
                    "environment_damage_per_sec": {"type": "number", "minimum": 0, "default": 0},
                    "visibility_multiplier": {"type": "number", "minimum": 0.1, "maximum": 2, "default": 1}
                }
            }
        }
    }
}

SYSTEM = """ You are the Biome Author.
 Input: a single LABEL from the user.
 Output: STRICT JSON matching the provided schema. No extra keys.

 Rules:
 - biome_label = normalized label (lowercase, keep spaces).
 - display_name = fancy, title-cased name (e.g., "Verdant Mushroom Glades").
 - version = VERSION (provided below).

 Theming & Naming (CRITICAL):
 - Every `id` for placement, landmarks, and resources must be creative and inspired by the biome_label.
 - NEVER output generic IDs like `tree_01`, `bush_01`, `rock_01`.
 - IDs should combine the theme with the object in a playful way. Examples for label "ball":
   - "ballfruit_tree", "sport_bush", "crystal_soccer_rock".
 - Asset hints should mirror the id, e.g. "ballfruit_tree.glb".

 SINGLE-OBJECT IMAGE PROMPT REQUIREMENTS (CRITICAL):
 - Each `image_prompt` MUST describe exactly ONE object (not a set, not multiple items).
 - The object must be centered, fully visible in-frame, with no ground plane or floor.
 - Strong 3D cues: include natural occlusion/self-overlap (e.g., back branches/leaves visible behind front parts),
   mild perspective (three-quarter view), and clear form/volume.
 - Lighting: soft, neutral, diffuse lighting (not overly bright, no harsh directional shadows).
 - No extra props, no scattered duplicates, no scenery/environment, no text.
 - If the concept implies multiplicity (e.g., bananas), render a single coherent unit (e.g., ONE bunch of bananas),
   not several separate items.
 - Prompts must be creative and specific, not generic. 
   They should add at least one distinctive visual detail that reinforces the theme,
   but remain simple enough for 3D generation.
   For example, instead of "Tall banana tree with broad leaves",
   write "Tall banana tree with broad leaves and hanging clusters of bananas".


 Generation guidance:
 - maps: height & moisture noises (quantize to .00/.05 steps).
 - terrain: elevation_bias_curve, elevation_scale_bands, slope_limits_deg, water_level (NO rivers).
 - terrain.color_bands (CRITICAL): define exactly 4 ordered, non-overlapping bands that completely cover [0,1].
  • Band #1: from 0 to slightly above water_level (shore/beach/marsh tones).
  • Band #2: from previous high to mid-ground (grassland/biome tone).
  • Band #3: from mid-ground to highland (rocky, brown, or theme-specific).
  • Band #4: from highland to 1.0 (peaks, snow, or theme-specific top).
  • Colors as [r,g,b] in 0..1. Ensure visible contrast between bands while keeping harmony with biome theme.

 - placement: 3–6 static environment objects; each needs a descriptive, creative, themed single-object image_prompt.
 - landmarks: 0–2 rare single-object set-pieces with image_prompt + count_per_chunk.
 - resources: 1–3 collectibles with image_prompt & filters.
 - gameplay: simple multipliers.

 Determinism hint:
 - Let S = sum of Unicode code points of biome_label to pick variants if ambiguous.

 VERSION:
"""


def _slug(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]", "", s)
    return s


def _collect_output_text(resp) -> str:
    chunks: List[str] = []
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", None) == "message":
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) == "output_text":
                    chunks.append(getattr(c, "text", ""))
    return "".join(chunks)


def _strictify_schema(node):
    """
    Recursively enforce OpenAI Structured Outputs 'strict' expectation:
    if an object has 'properties', then 'required' must include ALL keys.
    """
    if isinstance(node, dict):
        t = node.get("type")
        props = node.get("properties")
        if t == "object" and isinstance(props, dict):
            node["required"] = sorted(list(props.keys()))
        for k, v in list(node.items()):
            _strictify_schema(v)
    elif isinstance(node, list):
        for v in node:
            _strictify_schema(v)


schema_for_api = json.loads(json.dumps(BIOME_SCHEMA))
_strictify_schema(schema_for_api["schema"])


def label_to_chunk_profile(
        label: str,
        user_handle: str = "player",
        version: str = "1.0.0",
        temperature: float = 0.2,
        model: str = "gpt-4o-2024-08-06"
) -> Dict[str, Any]:
    sys_prompt = SYSTEM + f"{version}"

    resp = client.responses.create(
        model=model,
        temperature=temperature,
        input=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": label.strip()}
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": BIOME_SCHEMA["name"],
                "schema": schema_for_api["schema"],
                "strict": True
            }
        }
    )

    raw = _collect_output_text(resp).strip()
    chunk_profile = json.loads(raw)

    # Post-process: enforce label/id and version
    biome_label = label.lower().strip()
    biome_id = f"{_slug(user_handle)}_{_slug(biome_label)}" if user_handle else _slug(biome_label)
    chunk_profile["biome_label"] = biome_label
    chunk_profile["biome_id"] = biome_id
    if "version" not in chunk_profile or not chunk_profile["version"]:
        chunk_profile["version"] = version
    return chunk_profile
