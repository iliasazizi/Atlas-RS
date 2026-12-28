import pandas as pd
import pytest

from atlas_rs import Atlas


@pytest.fixture(scope="module")
def shop(catalogue):
    return Atlas.build(catalogue, offline=True)


def test_search_recommend_save_load(shop, tmp_path):
    r = shop.search("blue yoga mat", k=3, filters={"price": {"max": 150}})
    assert isinstance(r, pd.DataFrame) and "yoga mat blue" in r.title[0] and (r.price <= 150).all()
    assert shop.recommend(r.id[0], k=4).shape[0] == 4
    shop.save(tmp_path / "s")
    again = Atlas.load(tmp_path / "s")
    assert again.search("blue yoga mat").id.tolist() == shop.search("blue yoga mat").id.tolist()


def test_evaluate_and_quantization(shop):
    pairs = zip(shop.engine.ids[:40], shop.engine.items.product_title)
    labels = [{"query": t.lower(), "product_id": i} for i, t in pairs]
    labels.append({"query": "bad label", "product_id": shop.engine.ids[0], "label": 0})
    labels = pd.DataFrame(labels).fillna({"label": 1})
    r = shop.evaluate(labels, k=10)
    assert r.loc["bm25", "recall"] > 0.9 and r.loc["bm25", "queries"] == 40
    assert set(r.index) == {"bm25", "dense", "hybrid"}
    q = shop.quantization(labels["query"][:10], k=20)
    assert q[200] >= q[20] and q[200] > 0.9
    with pytest.raises(ValueError):
        shop.evaluate([{"query": "x", "product_id": "nope"}])


def test_swapping_the_model_keeps_the_text_index(shop):
    other = shop.with_model(shop.engine.model.clone())
    assert other.engine.bm25 is shop.engine.bm25 and other.engine.vectors is not shop.engine.vectors
    assert other.search("wool scarf", k=1).title[0] == shop.search("wool scarf", k=1).title[0]


def test_rebuilding_keeps_a_tuned_plan_and_model(shop, catalogue):
    plan = shop.plan.model_copy(deep=True)
    plan.dense_weight = 2.0
    new = Atlas.build(catalogue.head(50), plan=plan, model=shop.engine.model)
    assert new.plan.dense_weight == 2.0 and new.engine.model is shop.engine.model and len(new) == 50


def test_missing_extras_say_what_to_install(monkeypatch):
    import sys

    from atlas_rs._extras import need
    monkeypatch.setitem(sys.modules, "gradio", None)
    with pytest.raises(ImportError, match=r"pip install 'atlas-rs\[ui\]'"):
        need("gradio", "ui")


def test_page_searches_with_filters(shop):
    pytest.importorskip("gradio")
    from atlas_rs.ui import create_ui
    page = create_ui(shop)
    fn = next(f.fn for f in page.fns.values() if f.fn.__name__ == "search")
    blanks = [None] * (len(next(f for f in page.fns.values() if f.fn is fn).inputs) - 3)
    table, why = fn("desk lamp", "hybrid", 5, *blanks)
    assert len(table) == 5 and "matched" in why
    names = [i.label for i in next(f for f in page.fns.values() if f.fn is fn).inputs[3:]]
    values = ["100" if n == "price, max" else "" if "," in n else None for n in names]
    assert fn("desk lamp", "hybrid", 5, *values)[0].price.max() <= 100
