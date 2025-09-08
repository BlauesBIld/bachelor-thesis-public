#!/usr/bin/env python3
# gen_images.py
# Low-cost image generator for world objects: 2 perspectives per prompt.

import os, json, base64, time, re, argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, asdict

from dotenv import load_dotenv
from openai import OpenAI

# ---------------- Configuration (tweak as needed) ----------------
IMAGE_MODEL = "gpt-image-1"
IMAGE_SIZE = "1024x1024"  # low-cost default
RATE_LIMIT_SLEEP = 0.35  # small pause between calls

# Global stylistic context automatically appended to every prompt
STYLE_CONTEXT = (
    "semi-realistic, simple geometry, centered subject, clean silhouette, "
    "transparent background, no floor, no base, no pedestal, no horizon, "
    "moderate perspective (~50mm lens), slight three-quarter angle, "
    "soft balanced lighting with gentle key, soft fill, faint rim, "
    "visible form shading and soft ambient occlusion in creases, "
    "avoid clipped whites and pure black materials, no text, no watermark, no borders"
)


# ---------------- Data model ----------------
@dataclass
class ImageMeta:
    object_prompt: str
    augmented_prompt: str
    model: str
    size: str
    file_path: str
    generation_time: float


def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def _sanitize(name: str) -> str:
    # Keep filesystem-friendly names (also good for engine imports)
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9\-_.]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "object"


def _rel_to_user(path: str | os.PathLike, user_dir: str | None) -> str:
    if not user_dir:
        return str(path)
    try:
        abs_user = os.path.abspath(user_dir)
        abs_path = os.path.abspath(str(path))
        rel = os.path.relpath(abs_path, start=abs_user)
        rel = rel.replace("/", os.path.sep).replace("\\", os.path.sep)
        if not rel.startswith(os.path.sep):
            rel = os.path.sep + rel
        return rel
    except Exception:
        return str(path)


def _augment_prompt(user_prompt: str) -> str:
    return (
        f"{user_prompt.strip()}. "
        f"{STYLE_CONTEXT}. "
        "Render a single isolated object, fully visible and centered, on a transparent background. "
        "Emphasize 3D depth: overlapping parts, self-occlusion, foreshortening, and parallax. "
        "Ensure some branches and details pass behind the trunk and others project toward the viewer. "
        "Vary apparent size with depth (near = larger, far = smaller), and show occluded elements peeking from behind. "
        "Keep edges crisp (minimal depth-of-field blur) so geometry remains reconstructable. "
        "[CRITICAL] No ground shadows or environment elements!"
    )


def _save_b64_png(b64_data: str, out_path: str) -> None:
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(b64_data))


# ---------------- Core function ----------------
def generate_image_throuple(
        object_prompt: str,
        desired_file_name: str,
        output_root: Path = Path("results"),
        size: str = IMAGE_SIZE,
        model: str = IMAGE_MODEL,
        user_dir: str | None = None,
) -> List[ImageMeta]:
    """
    1) Generate the base image from text (_v1).
    2) Generate a second version by editing _v1 with a subtle variation hint (_v2).
    3) Generate a third version by editing _v1 with another subtle hint (_v3).

    Returns [meta_v1, meta_v2, meta_v3].
    """
    # Use a stable, sanitized base name everywhere
    base = _sanitize(desired_file_name)

    # 1) Base
    meta_v1 = generate_single_image(
        object_prompt=object_prompt,
        desired_file_name=f"{base}_v1",
        output_root=output_root,
        size=size,
        model=model,
        user_dir=user_dir,
    )

    time.sleep(RATE_LIMIT_SLEEP)

    # 2) & 3) Variations via reference edit (both based on _v1)
    load_dotenv()
    client = OpenAI()

    first_abs = os.path.join(str(output_root), f"{base}_v1.png")
    if not os.path.isfile(first_abs):
        raise RuntimeError(f"First image not found for variants: {first_abs}")

    # Built-in subtle variation hints (no function parameters)
    hint_v2 = (
        "Create a subtle variation of the same object. Keep identity, proportions, materials, "
        "and transparent background. Make only small differences (pose, silhouette nuances, "
        "leaf/branch arrangement, minor texture variation). Same camera and style."
    )
    hint_v3 = (
        "Another subtle variation of the same object. Preserve identity and materials. "
        "Vary small secondary details (minor wear, micro-shape change, slight arrangement differences). "
        "Same camera and style; keep transparent background."
    )

    # ---- v2 ----
    t_v2_start = time.perf_counter()
    with open(first_abs, "rb") as f:
        edit_resp_2 = client.images.edit(
            model=model,
            image=f,
            prompt=f"{_augment_prompt(object_prompt)}. {hint_v2}",
            size=size,
            n=1,
            background="transparent",
        )
    b64_v2 = edit_resp_2.data[0].b64_json
    out_path_v2 = os.path.join(output_root, f"{base}_v2.png")
    _save_b64_png(b64_v2, out_path_v2)
    t_v2_end = time.perf_counter()
    meta_v2 = ImageMeta(
        object_prompt=object_prompt,
        augmented_prompt=f"{_augment_prompt(object_prompt)}. {hint_v2}",
        model=model,
        size=size,
        file_path=_rel_to_user(out_path_v2, user_dir),
        generation_time=t_v2_end - t_v2_start,
    )

    time.sleep(RATE_LIMIT_SLEEP)

    # ---- v3 ----
    t_v3_start = time.perf_counter()
    with open(first_abs, "rb") as f:
        edit_resp_3 = client.images.edit(
            model=model,
            image=f,
            prompt=f"{_augment_prompt(object_prompt)}. {hint_v3}",
            size=size,
            n=1,
            background="transparent",
        )
    b64_v3 = edit_resp_3.data[0].b64_json
    out_path_v3 = os.path.join(output_root, f"{base}_v3.png")
    _save_b64_png(b64_v3, out_path_v3)
    t_v3_end = time.perf_counter()
    meta_v3 = ImageMeta(
        object_prompt=object_prompt,
        augmented_prompt=f"{_augment_prompt(object_prompt)}. {hint_v3}",
        model=model,
        size=size,
        file_path=_rel_to_user(out_path_v3, user_dir),
        generation_time=t_v3_end - t_v3_start,
    )

    return [meta_v1, meta_v2, meta_v3]


def generate_single_image(
        object_prompt: str,
        desired_file_name: str = "",
        output_root: Path = Path("results"),
        size: str = IMAGE_SIZE,
        model: str = IMAGE_MODEL,
        user_dir: str | None = None,
) -> ImageMeta:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY missing (set env var or .env).")

    client = OpenAI()
    augmented = _augment_prompt(object_prompt)
    _safe_mkdir(str(output_root))

    t_v1_start = time.perf_counter()
    resp = client.images.generate(
        model=model,
        prompt=augmented,
        size=size,
        n=1,
        background="transparent",
    )
    b64 = resp.data[0].b64_json
    filename = f"{_sanitize(desired_file_name)}.png"
    out_path = os.path.join(output_root, filename)
    _save_b64_png(b64, out_path)
    t_v1_end = time.perf_counter()

    meta = ImageMeta(
        object_prompt=object_prompt,
        augmented_prompt=augmented,
        model=model,
        size=size,
        file_path=_rel_to_user(out_path, user_dir),
        generation_time=t_v1_end - t_v1_start,
    )
    return meta
