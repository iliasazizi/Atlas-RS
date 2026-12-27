import json
import sqlite3

import pandas as pd
import pytest

from atlas_rs import sources
from atlas_rs.advisor import Constraints, advise, refine, validate
from atlas_rs.profile import language, profile, role_from_name


@pytest.mark.parametrize("name,role", [
    ("product_title", "title"), ("productName", "title"), ("title_id", "id"), ("supplier_cost", "sensitive"),
    ("customerEmail", "sensitive"), ("sale_price", "price"), ("img", "image"), ("Colour", "attribute"),
    ("in_stock", "availability"), ("EAN", "code"), ("bullet_point", "bullets"), ("foo", None),
    ("cost", "sensitive"), ("wholesale_price", "sensitive")])
def test_roles_from_column_names(name, role):
    assert role_from_name(name) == role


def test_plan_for_a_typical_shop(catalogue):
    p = profile(catalogue)
    plan = advise(p)
    assert plan.id_field in ("productId", "sku") and plan.title_field == "product_title"
    assert plan.price_field == "price" and p.language == "en"
    assert plan.bm25["product_title"] > plan.bm25["brand"] > plan.bm25["description"]
    assert "sku" in plan.bm25 and "sku" not in plan.embed
    assert {"brand", "category", "color", "price", "in_stock"} <= set(plan.filters)
    assert {"supplier_cost", "contact"} <= set(plan.excluded)
    assert not next(c for c in p.columns if c.name == "contact").samples
    assert plan.model == "BAAI/bge-small-en-v1.5"
    validate(plan, p)


def test_model_and_placement_follow_constraints(catalogue):
    p = profile(catalogue)
    assert advise(p, Constraints(gpu=True)).model.startswith("Qwen/")
    assert advise(p, Constraints(gpu=True, offline=True)).model == "atlas-local"
    where = {c: {x.component: x.where for x in advise(p, Constraints(**kw)).placement}
             for c, kw in {"open": {}, "private": {"private_catalogue": True},
                           "tiny": {"client_budget_mb": 0.01}}.items()}
    key = "similar items and recommendations"
    assert (where["open"][key], where["private"][key], where["tiny"][key]) == ("client", "server", "server")
    p.rows = 2_000_000
    big = advise(p)
    assert big.index == "rabitq-ivf"
    assert {x.component: x.where for x in big.placement}[key] == "server"


def test_languages():
    assert language(["una camisa de algodón para el verano con los botones"])[0] == "es"
    assert language(["赤い靴 ランニングシューズ"])[0] == "cjk"
    assert language(["красные кроссовки для бега"])[0] == "cyrillic"


def test_llm_can_adjust_but_not_break_or_leak(catalogue):
    p = profile(catalogue)
    plan = advise(p)
    seen = []

    def ask(answer):
        return lambda system, user: seen.append(user) or answer

    ok = refine(plan, p, ask('Sure: {"bm25": {"product_title": 5, "brand": 1}, "reasons": {"brand": "in title"}}'))
    assert ok.bm25 == {"product_title": 5, "brand": 1} and "llm.brand" in ok.reasons
    assert "supplier" not in json.dumps(seen)
    for bad in ('{"embed": ["supplier_cost"]}', '{"filters": ["nope"]}', "no json", '{"bm25": {"brand": -1}}',
                '{"bm25": {}}'):
        kept = refine(plan, p, ask(bad))
        assert kept.bm25 == plan.bm25 and kept.embed == plan.embed and kept.filters == plan.filters
        assert "ignored" in kept.warnings[-1]


def test_every_source_type_gives_the_same_plan(catalogue, tmp_path):
    small = catalogue.head(100)
    small.to_csv(tmp_path / "c.csv", index=False)
    small.to_json(tmp_path / "c.jsonl", orient="records", lines=True)
    small.to_parquet(tmp_path / "c.parquet")
    with sqlite3.connect(tmp_path / "shop.db") as db:
        small.to_sql("products", db, index=False)
    loaded = [sources.load(tmp_path / f) for f in ("c.csv", "c.jsonl", "c.parquet")]
    loaded.append(sources.load(f"sqlite:///{tmp_path}/shop.db", table="products"))
    loaded.append(sources.load(small.to_dict("records")))
    want = advise(profile(small)).bm25
    assert all(advise(profile(d)).bm25 == want for d in loaded)
    with pytest.raises(ValueError, match="available: products"):
        sources.load(f"sqlite:///{tmp_path}/shop.db", table="x; drop table products")


def test_messy_columns_do_not_crash():
    df = pd.DataFrame({"name": ["red shoe", "blue hat", None], "tags": [["a", "b"], None, []],
                       "meta": [{"size": 3}, {}, None], "empty": [None] * 3})
    plan = advise(profile(df))
    assert plan.title_field == "name" and "empty" in plan.excluded and plan.id_field is None


def test_brand_stays_a_filter_when_most_brands_appear_once():
    df = pd.DataFrame({"id": range(50), "title": [f"thing number {i}" for i in range(50)],
                       "brand": [f"Brand{i}" for i in range(50)]})
    assert "brand" in advise(profile(df)).filters
