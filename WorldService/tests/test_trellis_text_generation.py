# test_trellis.py
import asyncio
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from assets.trellis_worker import generate_prop_glb

load_dotenv()


async def main():
    start_time = time.time()
    out_dir = Path("../test_assets")
    out_dir.mkdir(parents=True, exist_ok=True)

    before = {p: p.stat().st_mtime for p in out_dir.glob("**/*")}

    glb_path = await generate_prop_glb(
        prompt="A whimsical tree with branches covered in basketballs, footballs, and tennis balls as leaves",
        out_dir=out_dir.resolve(),
        seed=1,
        name_hint="test_sports_ball_tree",
    )
    glb_path = Path(glb_path)
    print("Returned path:", glb_path, " (abs:", glb_path.resolve(), ")")

    # 1) Immediate existence check
    if glb_path.exists():
        print("✅ Found at returned path:", glb_path.resolve())
        end_time = time.time() - start_time
        print("Time elapsed: ", end_time, " seconds")
        return

    # 2) Anything new in out_dir?
    time.sleep(0.2)  # in case of tiny delay
    after = list(out_dir.glob("**/*"))
    new_files = [p for p in after if p not in before]
    print("New files in out_dir:", [str(p) for p in new_files])

    # 3) Common alternate outputs (GLTF/BIN/TEXTURE)
    alts = list(out_dir.glob("**/*.gltf")) + list(out_dir.glob("**/*.bin")) + list(out_dir.glob("**/*.obj")) + list(out_dir.glob("**/*.fbx"))
    if alts:
        print("Found alternate outputs:", [str(p) for p in alts])

    # 4) Project-wide search for similarly named artifacts
    like = {"test-apple", "test_apple", "seed1"}
    hits = []
    for p in Path.cwd().rglob("*.*"):
        if p.suffix.lower() in {".glb", ".gltf", ".bin"} and any(k in p.name for k in like):
            hits.append(p)
    print("Project-wide hits:", [str(p) for p in hits])

    # 5) Fail loud so this can’t go unnoticed
    assert glb_path.exists(), f"❌ Expected GLB missing at {glb_path!s}"


if __name__ == "__main__":
    asyncio.run(main())
