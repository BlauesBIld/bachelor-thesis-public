from typing import Literal, List

from pydantic import BaseModel, Field

Mode = Literal["pure_noise", "llm_blueprint", "hybrid"]


class TileRequest(BaseModel):
    x: int = Field(..., description="Chunk X-index")
    y: int = Field(..., description="Chunk Y-index")
    mode: Mode = "pure_noise"
    seed: int | None = None


class HeightTileResponse(BaseModel):
    size: int
    height: List[List[float]]
    mode: Mode
    x: int
    y: int
