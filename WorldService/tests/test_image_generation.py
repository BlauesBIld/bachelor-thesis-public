import json
import os
from pathlib import Path
from typing import List, Dict

from llm.gen_images import generate_single_image


def main():
    prompt: str = "A rock shaped like a banana"

    out_dir = Path("../test_assets")
    out_dir.mkdir(parents=True, exist_ok=True)

    metas = generate_single_image(prompt, output_root=out_dir.resolve())

    print(metas)


if __name__ == "__main__":
    main()
