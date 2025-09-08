import io

import imageio.v3 as iio
import numpy as np
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from alg.noise_gen import height_tile
from llm.blueprint import get_chunk_blueprint
from llm.hybrid import hybrid_height
from schemas import TileRequest, HeightTileResponse, Mode
from utils.upsample import upsample

app = FastAPI(title="World-Service")


def np_to_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    iio.imwrite(buf, arr, extension=".png")
    buf.seek(0)
    return buf.read()


@app.get("/height", response_model=HeightTileResponse)
def height(chunk_x: int, chunk_y: int, mode: Mode = "hybrid", seed: int = 0):
    if mode == "pure_noise":
        hm = height_tile(chunk_x, chunk_y, seed)
        print("Generated pure noise heightmap : ", hm.shape)
    elif mode == "llm_blueprint":
        grid = get_chunk_blueprint(chunk_x, chunk_y)
        hm = upsample(grid["elevation"])
    else:
        hm, meta = hybrid_height(chunk_x, chunk_y, seed)

    return HeightTileResponse(
        size=64,
        height=hm.tolist(),
        mode=mode,
        x=chunk_x,
        y=chunk_y
    )


@app.post("/height_img")
def height_img(req: TileRequest):
    arr = np.array(height(req).height, dtype=np.uint16)
    png = np_to_png(arr)
    return StreamingResponse(io.BytesIO(png), media_type="image/png")
