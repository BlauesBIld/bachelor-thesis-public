import time, logging, json

from endpoints import app

logger = logging.getLogger("uvicorn.access")


@app.middleware("http")
async def log_time(request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    delta = (time.perf_counter() - t0) * 1000
    logger.info(json.dumps({
        "path": request.url.path,
        "mode": request.query_params.get("mode"),
        "ms": round(delta, 2)
    }))
    return response


import pandas as pd, matplotlib.pyplot as plt, pathlib

r = pathlib.Path("results")

df = pd.read_csv(r / "hypsometry.csv")
plt.bar(df.mode, df.sigma_mean)
plt.title("Slope σ by pipeline");
plt.ylabel("σ");
plt.xticks(rotation=30)
plt.savefig(r / "slope_bar.png", dpi=200);
plt.close()

df2 = pd.read_csv(r / "latency.csv")
box = df2.boxplot(column="ms", by="mode");
plt.ylabel("ms")
plt.savefig(r / "latency_box.png", dpi=200)
