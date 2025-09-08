"""
Pull N×N chunks for each mode and save locally as
results/<mode>/cx_cy.png  (16-bit)
"""
import httpx, pathlib, asyncio, itertools, argparse

MODES = ["noise", "llm_blueprint", "hybrid"]
IMG   = "height_img"             # diffusion endpoint
BASE  = pathlib.Path("results"); BASE.mkdir(exist_ok=True)

async def fetch(client, url, path):
    if path.exists(): return
    print("GET", url)
    r = await client.get(url, timeout=120)
    path.write_bytes(r.content)

async def main(size):
    async with httpx.AsyncClient() as cli:
        tasks=[]
        rng=range(-size//2,size//2)
        for cx,cy in itertools.product(rng,rng):
            for m in MODES:
                url = f"http://127.0.0.1:8080/height/{cx}/{cy}?mode={m}"
                path = BASE/m/f"{cx}_{cy}.png"
                path.parent.mkdir(exist_ok=True)
                tasks.append(fetch(cli,url,path))
            # diffusion
            url=f"http://127.0.0.1:8080/{IMG}/{cx}/{cy}"
            path=(BASE/IMG)/f"{cx}_{cy}.png"; path.parent.mkdir(exist_ok=True)
            tasks.append(fetch(cli,url,path))
        await asyncio.gather(*tasks)

if __name__=="__main__":
    asyncio.run(main(size=10))   # 10×10 grid
