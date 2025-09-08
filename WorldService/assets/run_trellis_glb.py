# assets/run_trellis_glb.py
import argparse
import os
from pathlib import Path

# Windows-friendly defaults
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("USE_NINJA", "1")
os.environ.setdefault("CMAKE_GENERATOR", "Ninja")

from PIL import Image
from trellis.utils import postprocessing_utils as pp

# Try to import both pipelines; image may be missing on older builds
try:
    from trellis.pipelines import TrellisTextTo3DPipeline, TrellisImageTo3DPipeline  # type: ignore

    _HAS_IMAGE_PIPELINE = True
except Exception:
    from trellis.pipelines import TrellisTextTo3DPipeline  # type: ignore

    TrellisImageTo3DPipeline = None  # type: ignore
    _HAS_IMAGE_PIPELINE = False


def _ensure_parent(path_str: str) -> Path:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _move_to_cuda_or_cpu(pipe):
    try:
        pipe.cuda()
    except Exception:
        try:
            pipe.to("cpu")
        except Exception:
            pass
    return pipe


def main():
    ap = argparse.ArgumentParser(description="Run Trellis to produce a GLB from text or image.")
    mx = ap.add_mutually_exclusive_group(required=True)
    mx.add_argument("--prompt", help="Text prompt for 3D generation")
    mx.add_argument("--image", help="Path to reference image for 3D generation")

    ap.add_argument("--out", required=True, help="Output .glb path")
    ap.add_argument("--seed", type=int, default=1)

    # Models (align with official examples)
    ap.add_argument("--model_text", default="JeffreyXiang/TRELLIS-text-large")
    ap.add_argument("--model_image", default="microsoft/TRELLIS-image-large")

    # Post-processing
    ap.add_argument("--texture_size", type=int, default=1024)
    ap.add_argument("--simplify", type=float, default=0.95)

    args = ap.parse_args()
    out_path = _ensure_parent(args.out)

    if args.prompt:
        pipe = TrellisTextTo3DPipeline.from_pretrained(args.model_text)
        _move_to_cuda_or_cpu(pipe)
        outputs = pipe.run(args.prompt, seed=args.seed)

    else:
        if not _HAS_IMAGE_PIPELINE or TrellisImageTo3DPipeline is None:
            raise RuntimeError(
                "This Trellis install doesn’t expose TrellisImageTo3DPipeline. "
                "Update Trellis or use --prompt instead."
            )
        img_path = Path(args.image)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Load the image with Pillow (the pipeline expects a PIL.Image)
        image = Image.open(str(img_path)).convert("RGBA") if img_path.suffix.lower() in {".png"} else Image.open(str(img_path))

        pipe = TrellisImageTo3DPipeline.from_pretrained(args.model_image)
        _move_to_cuda_or_cpu(pipe)
        outputs = pipe.run(image, seed=args.seed)

    glb = pp.to_glb(
        outputs["gaussian"][0],
        outputs["mesh"][0],
        simplify=args.simplify,
        texture_size=args.texture_size,
    )
    glb.export(str(out_path))
    print(out_path.resolve())


if __name__ == "__main__":
    main()
