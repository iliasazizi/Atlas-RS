"""Start the HTTP API, build an index through it and search.

Needs: pip install 'atlas-rs[server]'
"""
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from atlas_rs.api import create_app
from atlas_rs.service import Service

DATA = Path(__file__).parent / "data"
TOKEN = "change-me"

with tempfile.TemporaryDirectory() as folder:
    # Sources are declared on the server. Callers use their names and never send paths or passwords.
    service = Service({"index_dir": folder, "sources": {"demo": {"source": str(DATA / "products.csv")}}})
    server = uvicorn.Server(uvicorn.Config(create_app(service, token=TOKEN), port=8765, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.1)
    try:
        with httpx.Client(base_url="http://127.0.0.1:8765", timeout=300, trust_env=False) as api:
            built = api.post("/indexes/shop", json={"source": "demo", "constraints": {"offline": True}},
                             headers={"Authorization": f"Bearer {TOKEN}"})
            print("Built", built.raise_for_status().json()["products"], "products")
            found = api.post("/indexes/shop/search", json={"query": "red hiking boots", "k": 2,
                                                           "filters": {"price": {"max": 200}}})
            for p in found.raise_for_status().json()["products"]:
                print(p["id"], p["title"], p["price"], p["currency"])
            print("Without the token:", api.post("/advise", json={"source": "demo"}).status_code)
    finally:
        server.should_exit = True
        thread.join()
