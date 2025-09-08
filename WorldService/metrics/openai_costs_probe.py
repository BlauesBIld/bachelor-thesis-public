# costs_probe.py
import os, time, requests
from typing import Optional, Sequence
from dotenv import load_dotenv

load_dotenv()

OPENAI_ADMIN_KEY = os.environ["OPENAI_ADMIN_KEY"]  # required
PROJECT_ID = os.getenv("OPENAI_PROJECT_ID")  # optional: comma-separated project ids


def get_cost_usd(start_ts: int) -> float:
    """
    Returns USD cost for the window [start_ts, end_ts] (epoch seconds).
    """
    url = "https://api.openai.com/v1/organization/costs"
    headers = {"Authorization": f"Bearer {OPENAI_ADMIN_KEY}"}

    params = {
        "start_time": start_ts,
        "interval": "1d",
        "project_ids": PROJECT_ID
    }

    r = requests.get(url, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()

    # Be robust: sum any per-day line items if no pre-aggregated total is present.
    if isinstance(data, dict):
        # Try obvious fields first
        for k in ("total_cost_usd", "total_cost", "cost_usd"):
            if k in data and isinstance(data[k], (int, float)):
                return float(data[k])
        if "data" in data and isinstance(data["data"], list):
            s = 0.0
            for row in data["data"]:
                for k in ("cost_usd", "cost"):
                    if isinstance(row.get(k), (int, float)):
                        s += float(row[k])
            return s
    raise RuntimeError(f"Unexpected Costs API shape: {data}")


if __name__ == "__main__":
    t0 = int(time.time())
    print("Start your generation now…")
    # ... run your job ...
    t1 = int(time.time())

    proj_ids = [p.strip() for p in (PROJECT_ID or "").split(",") if p.strip()] or None
    # pad a few seconds to be safe
    cost = get_cost_usd(t0 - 2, t1 + 2, project_ids=proj_ids)
    print(f"Cost for window: ${cost:.4f}")
