#!/usr/bin/env python3
# test_costs_probe_simple.py
# Minimal test for costs_probe.get_cost_usd() using plain variables (no CLI args).

import os
import time
import importlib
import inspect
import sys
from dotenv import load_dotenv
from metrics.openai_costs_probe import get_cost_usd

load_dotenv()

# ---------------------------
# Config: set these variables
# ---------------------------
ADMIN_KEY = os.environ.get("OPENAI_ADMIN_KEY", "")
PROJECT_ID = os.environ.get("OPENAI_PROJECT_ID", "")
SLEEP_SECONDS = 3
PAD_SECONDS = 2


# ---------------------------

def main():
    # Ensure env vars are set BEFORE importing costs_probe (it reads on import)
    if ADMIN_KEY:
        os.environ["OPENAI_ADMIN_KEY"] = ADMIN_KEY
    if PROJECT_ID is not None:
        os.environ["OPENAI_PROJECT_ID"] = PROJECT_ID

    if "OPENAI_ADMIN_KEY" not in os.environ or not os.environ["OPENAI_ADMIN_KEY"].strip():
        print("ERROR: OPENAI_ADMIN_KEY is not set (set ADMIN_KEY variable or env var).", file=sys.stderr)
        sys.exit(2)

    # Time window
    t0 = int(time.time())
    if SLEEP_SECONDS > 0:
        print(f"Sleeping {SLEEP_SECONDS}s to create a measurable window…")
        time.sleep(SLEEP_SECONDS)
    t1 = int(time.time())

    start = t0 - PAD_SECONDS
    end = t1 + PAD_SECONDS

    usd = get_cost_usd(start)

    print(f"Cost for window: ${usd:.4f}")


if __name__ == "__main__":
    main()
