import asyncio
import json
import shutil
import subprocess

import numpy as np
import pytest
from fastapi.testclient import TestClient

from atlas_rs.agent import create_agent_server
from atlas_rs.api import create_app
from atlas_rs.browser import export
from atlas_rs.service import Service

ADMIN = {"Authorization": "Bearer secret"}


@pytest.fixture(scope="module")
def http(catalogue, tmp_path_factory):
    d = tmp_path_factory.mktemp("srv")
    catalogue.to_csv(d / "c.csv", index=False)
    (d / "atlas.json").write_text('{"index_dir": "%s", "sources": {"shop": {"source": "${CAT}"}}}' % (d / "ix"))
    mp = pytest.MonkeyPatch()
    mp.setenv("CAT", str(d / "c.csv"))
    mp.delenv("ATLAS_LLM_URL", raising=False)
    service = Service.from_file(d / "atlas.json")
    mp.undo()
    c = TestClient(create_app(service, token="secret"))
    r = c.post("/indexes/shop", json={"source": "shop", "constraints": {"offline": True}}, headers=ADMIN)
    assert r.status_code == 200, r.text
    return c


def test_admin_routes_need_the_token(http):
    for path, body in (("/advise", {"source": "shop"}), ("/indexes/x", {"source": "shop"}),
                       ("/indexes/shop/learn", {"labels": [{"query": "a", "product_id": "b"}]}),
                       ("/indexes/shop/events", {"events": [{"user_id": "a", "product_id": "b"}]})):
        assert http.post(path, json=body).status_code == 401
        assert http.post(path, json=body, headers={"Authorization": "Bearer nope"}).status_code == 401
    off = TestClient(create_app(Service()))
    assert off.post("/advise", json={"source": "shop"}, headers=ADMIN).status_code == 403


def test_callers_cannot_name_files_or_escape_the_index_folder(http):
    r = http.post("/advise", json={"source": "/etc/passwd"}, headers=ADMIN)
    assert r.status_code == 404 and "unknown source" in r.json()["detail"]
    assert http.post("/indexes/..%2Fevil", json={"source": "shop"}, headers=ADMIN).status_code in (404, 405, 422)
    assert http.post("/indexes/.hidden", json={"source": "shop"}, headers=ADMIN).status_code == 422


def test_http_search_recommend_and_errors(http):
    advice = http.post("/advise", json={"source": "shop"}, headers=ADMIN).json()
    assert advice["plan"]["title_field"] == "product_title"
    r = http.post("/indexes/shop/search", json={"query": "blue desk lamp", "k": 3, "filters": {"price": {"max": 150}}})
    top = r.json()["products"][0]
    assert "desk lamp blue" in top["title"] and top["price"] <= 150
    assert http.get(f"/indexes/shop/products/{top['id']}").json()["id"] == top["id"]
    assert http.post("/indexes/shop/recommend", json={"history": [top["id"]]}).status_code == 200
    assert http.post("/indexes/shop/recommend", json={"history": ["zz"]}).status_code == 404
    assert http.post("/indexes/shop/search", json={"query": "x", "filters": {"nope": 1}}).status_code == 422
    assert http.post("/indexes/none/search", json={"query": "x"}).status_code == 404
    info = http.get("/indexes/shop").text
    assert "supplier" not in info and "excluded" not in info


def test_events_route_keeps_serving(http):
    ids = [p["id"] for p in http.post("/indexes/shop/search", json={"query": "scarf", "k": 2}).json()["products"]]
    ev = [{"user_id": str(u), "product_id": i} for u in range(3) for i in ids]
    r = http.post("/indexes/shop/events", json={"events": ev}, headers=ADMIN)
    assert r.json() == {"products_with_neighbors": 2}


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_client_matches_python(engine, tmp_path):
    info = export(engine, tmp_path / "b", max_mb=5)
    assert info["items"] == len(engine.items) and info["mb"] < 1
    text = (tmp_path / "b/items.json").read_text()
    assert "supplier" not in text and "warranty" not in text
    (tmp_path / "b/package.json").write_text('{"type": "module"}')
    q = engine.vectors.vectors([0])[0] @ engine.vectors.rotation
    liked = [engine.ids[3], engine.ids[40]]
    (tmp_path / "b/run.js").write_text("""
import fs from "node:fs"; import { AtlasClient } from "./atlas-client.js";
globalThis.fetch = async (u) => { const b = fs.readFileSync(u);
  return { ok: true, json: async () => JSON.parse(b), 
    arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.length) }; };
const c = await AtlasClient.load(process.cwd());
const [q, liked] = JSON.parse(process.argv[2]);
console.log(JSON.stringify({ s: Array.from(c.scores(q)), r: c.recommend(liked, 8),
  f: c.similar(liked[0], 5, (x) => x.price < 50) }));
""")
    r = subprocess.run(["node", "run.js", json.dumps([q.tolist(), liked])], cwd=tmp_path / "b", capture_output=True,
                       text=True, check=True)
    out = json.loads(r.stdout)
    x = engine.vectors.vectors(np.arange(len(engine.items))) @ engine.vectors.rotation
    bar = np.where(x > 0, 1, -1) / np.sqrt(x.shape[1])
    want = (bar @ q) / (bar * x).sum(1)
    assert np.allclose(out["s"], want, atol=1e-4)
    true = engine.vectors.vectors(np.arange(len(engine.items))) @ engine.vectors.vectors([0])[0]
    assert np.corrcoef(out["s"], true)[0, 1] > 0.9
    assert not {p["id"] for p in out["r"]} & set(liked) and all(p["price"] < 50 for p in out["f"])
    with pytest.raises(ValueError, match="over the"):
        export(engine, tmp_path / "c", max_mb=0.001)


def call(server, *calls):
    from mcp import Client

    async def run():
        async with Client(server) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            return tools, [await c.call_tool(n, a)
                           for n, a in calls]
    return asyncio.run(run())


def test_agent_finds_a_product_through_mcp(engine):
    server = create_agent_server(lambda: engine)
    tools, (about, found, bad) = call(
        server, ("describe_catalog", {}),
        ("search_catalog", {"catalog": {"query": "green rain jacket", "pagination": {"limit": 3}, "filters": {
            "price": {"max": 15000}, "attributes": {"brand": ["Borealis"]}}}}),
        ("search_catalog", {"catalog": {"query": "x", "filters": {"attributes": {"made_up": 1}}}}))
    assert tools == {"describe_catalog", "search_catalog", "lookup_catalog", "get_product", "recommend_products"}
    assert "Borealis" in about.structured_content["attribute_filters"]["brand"]["values"]
    products = found.structured_content["products"]
    assert "rain jacket" in products[0]["title"]
    assert all(p["price_range"]["max"]["amount"] <= 15000 and p["attributes"]["brand"] == "Borealis" for p in products)
    assert bad.is_error and "available filters" in bad.content[0].text
    pid, cursor = products[0]["id"], found.structured_content["pagination"]["cursor"]
    _, (detail, look, page2, rec) = call(
        server, ("get_product", {"id": pid}), ("lookup_catalog", {"catalog": {"ids": [pid, "nope"]}}),
        ("search_catalog", {"catalog": {"query": "green rain jacket", "pagination": {"limit": 3, "cursor": cursor},
                                        "filters": {"price": {"max": 15000}, "attributes": {"brand": ["Borealis"]}}}}),
        ("recommend_products", {"history": [pid], "limit": 4}))
    assert "warranty" in detail.structured_content["product"]["details"]["description"]
    assert look.structured_content["messages"][0]["content"] == "nope"
    assert not {p["id"] for p in products} & {p["id"] for p in page2.structured_content["products"]}
    assert len(rec.structured_content["products"]) == 4
