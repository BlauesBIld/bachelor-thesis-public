import json
import os
from pathlib import Path
from typing import List, Dict

from llm.gen_images import generate_image_throuple


def main():
    prompt: str = "A rock shaped like a banana"

    out_dir = Path("../test_assets")
    out_dir.mkdir(parents=True, exist_ok=True)

    [meta1, meta2, meta3] = generate_image_throuple(prompt, desired_file_name="banana_test", output_root=out_dir.resolve())

    print(meta1)
    print("------------------------------")
    print(meta2)
    print("------------------------------")
    print(meta3)


if __name__ == "__main__":
    main()
