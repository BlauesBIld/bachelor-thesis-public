import numpy as np, pandas as pd, pathlib, cv2, scipy.ndimage as ndi
BASE=pathlib.Path("results")
TILE_SRC="results/biome_tiles"   # save biome PNGs there first!

def region_fraction(tile):
    labels,n = ndi.label(tile)
    sizes=np.bincount(labels.ravel())
    if len(sizes)<=1: return 1.0
    largest = sizes[1:].max()
    return largest / (tile.size)

rows=[]
for mode in ["noise","llm_blueprint","hybrid","height_img"]:
    fracs=[]
    for p in pathlib.Path(TILE_SRC).glob("*.png"):
        tile=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        fracs.append(region_fraction(tile))
    rows.append({"mode":mode,"coherence":np.mean(fracs)})
pd.DataFrame(rows).to_csv("results/biome_coherence.csv",index=False)
