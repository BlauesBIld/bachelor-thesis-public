import numpy as np, pandas as pd, cv2, pathlib
from scipy.stats import ks_2samp
BASE = pathlib.Path("results")
OUT  = pathlib.Path("results/hypsometry.csv")

def slope_sigma(img16):
    arr = (img16.astype(np.float32)) / 65535.0
    gx, gy = np.gradient(arr)
    slope = np.sqrt(gx**2 + gy**2)
    return slope.std()

def process(mode):
    vals=[]
    for p in (BASE/mode).glob("*.png"):
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        vals.append(slope_sigma(img))
    return vals

rows=[]
for mode in [d.name for d in BASE.iterdir() if d.is_dir()]:
    sigmas=process(mode)
    rows.append({"mode":mode,"sigma_mean":np.mean(sigmas)})
# optional KS vs. real DEM (load once)
pd.DataFrame(rows).to_csv(OUT,index=False)
print("✓ hypsometry →",OUT)
