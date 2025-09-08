# assets/trellis_worker.py
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Iterable, Optional

_ASSET_DIR = Path("asset_cache")
_ASSET_DIR.mkdir(parents=True, exist_ok=True)
_GPU_LOCK = asyncio.Lock()

_SCRIPT = Path(__file__).with_name("run_trellis_glb.py").resolve()


def _slug(s: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in s).strip("_")[:80]


async def generate_prop_glb_from_image(
        image_path: str,
        out_dir: Path,
        *,
        seed: int = 1,
        name_hint: Optional[str] = None,
        timeout_sec: int = 0,  # 0 = no timeout
) -> Path:
    """
    Generate a .glb from an input IMAGE into out_dir and return its path.
    Expects run_trellis_glb.py to support: --image <path> --out <glb> --seed <n>
    Env vars:
      TRELLIS_PYTHON     -> Trellis venv python.exe
      TRELLIS_PYTHONPATH -> path to repo root that contains 'trellis/' package
    """
    py = os.environ.get("TRELLIS_PYTHON")
    if not py:
        raise RuntimeError("Set TRELLIS_PYTHON to Trellis env's python.exe")

    repo = os.environ.get("TRELLIS_PYTHONPATH")
    if not repo or not Path(repo).exists():
        raise RuntimeError("Set TRELLIS_PYTHONPATH to Trellis repo root (contains 'trellis/' package)")

    if not image_path or not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = _slug(name_hint or Path(image_path).stem) or "asset"
    out_glb = out_dir / f"{base}.glb"

    cmd = [
        py, str(_SCRIPT),
        "--image", str(Path(image_path).resolve()),
        "--out", str(out_glb),
        "--seed", str(seed),
    ]
    env = os.environ.copy()
    env.setdefault("SPCONV_ALGO", "native")

    # ensure PYTHONPATH contains the repo root
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo}{os.pathsep}{existing}" if existing else repo

    venv_scripts = str(Path(py).parent)
    env["PATH"] = venv_scripts + os.pathsep + env.get("PATH", "")
    env.setdefault("USE_NINJA", "1")
    env.setdefault("CMAKE_GENERATOR", "Ninja")

    async with _GPU_LOCK:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            cwd=repo,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            if timeout_sec > 0:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            else:
                out, err = await proc.communicate()
        except asyncio.TimeoutError:
            proc.kill()
            raise RuntimeError(f"Trellis timed out after {timeout_sec}s (seed={seed}, name={base})")

    if proc.returncode != 0:
        raise RuntimeError(
            "Trellis failed\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stdout: {out.decode('utf-8', 'ignore')}\n"
            f"  stderr: {err.decode('utf-8', 'ignore')}"
        )

    return out_glb


async def generate_props_for_chunk_from_images(
        chunk_id: str,
        image_paths: Iterable[str],
        *,
        variations_per_image: int = 1,
        seed_base: int = 1,
        out_dir: Optional[Path] = None,
        timeout_sec: int = 0,
) -> list[Path]:
    """
    Generate a small library of props for one chunk from IMAGE inputs.
    Default output: asset_cache/props/{chunk_id}/ unless out_dir is provided.
    """
    target_dir = Path(out_dir) if out_dir else (_ASSET_DIR / "props" / _slug(chunk_id))
    target_dir.mkdir(parents=True, exist_ok=True)

    results: list[Path] = []
    for img in image_paths:
        for v in range(variations_per_image):
            glb = await generate_prop_glb_from_image(
                image_path=img,
                out_dir=target_dir,
                seed=seed_base + v,
                name_hint=Path(img).stem,
                timeout_sec=timeout_sec,
            )
            results.append(glb)
    return results
