import numpy as np
import pandas as pd
import pytest

from atlas_rs.advisor import Constraints, advise
from atlas_rs.engine import Engine
from atlas_rs.finetune import finetune, learn, prepare
from atlas_rs.profile import profile
from atlas_rs.vectors import RaBitQ, normalize


def test_search_finds_and_explains(engine):
    r = engine.search("red running shoe waterproof", k=5)
    assert all("running shoe red" in x["title"] for x in r[:3])
    assert r[0]["why"]["missing"] == ["waterproof"]
    assert "red" in r[0]["why"]["matched"]["product_title"]
    assert engine.search(engine.items["sku"][7], k=1, mode="bm25")[0]["id"] == engine.ids[7]
    assert engine.search("acme lamp model 8", k=1, mode="bm25")[0]["title"].endswith("8")


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_filters_are_exact_in_every_mode(engine, mode):
    f = {"price": {"min": 50, "max": 120}, "brand": ["ACME", "Dune"], "in_stock": True}
    r = engine.search("jacket", k=20, filters=f, mode=mode)
    assert r
    for x in r:
        assert 50 <= x["price"] <= 120 and x["attributes"]["brand"] in ("Acme", "Dune")
        assert x["attributes"]["in_stock"] is True


def test_bad_filters_and_queries_are_errors(engine):
    for f in ({"supplier_cost": {"max": 3}}, {"brand": {"min": 3}}, {"price": {"below": 3}}):
        with pytest.raises(ValueError):
            engine.search("lamp", filters=f)
    with pytest.raises(ValueError):
        engine.search("  ")
    assert engine.search("lamp", filters={"brand": "nobody"}) == []


def test_pages_do_not_overlap(engine):
    a, b = engine.search("blue", k=10), engine.search("blue", k=10, offset=10)
    assert not {x["id"] for x in a} & {x["id"] for x in b}


def test_private_columns_never_reach_disk(engine, tmp_path):
    engine.save(tmp_path / "ix")
    blob = b"".join(f.read_bytes() for f in (tmp_path / "ix").rglob("*") if f.is_file())
    assert b"supplier.example" not in blob
    assert "supplier_cost" not in pd.read_parquet(tmp_path / "ix/items.parquet").columns


def test_save_load_round_trip_and_overwrite(engine, tmp_path):
    engine.save(tmp_path / "ix")
    loaded = Engine.load(tmp_path / "ix")
    f = {"price": {"max": 90}, "in_stock": True}
    assert [x["id"] for x in loaded.search("wool scarf", filters=f)] == [
        x["id"] for x in engine.search("wool scarf", filters=f)]
    loaded.save(tmp_path / "ix")  # its vectors are memory-mapped from the folder being replaced
    assert Engine.load(tmp_path / "ix").search("yoga mat")[0]["title"].split()[1] == "yoga"
    assert [p.name for p in tmp_path.iterdir()] == ["ix"]


def test_recommend_uses_history_events_and_filters(engine, tmp_path):
    shoe = engine.search("red running shoe", k=1)[0]["id"]
    r = engine.recommend([shoe], k=5)
    assert shoe not in {x["id"] for x in r} and all("running shoe" in x["title"] for x in r[:3])
    bottle = engine.search("water bottle", k=1)[0]["id"]
    events = [{"user_id": u, "product_id": p, "timestamp": t} for u in range(20) for t, p in enumerate([shoe, bottle])]
    assert engine.learn_events(events) == 2
    try:
        r = engine.recommend([shoe], k=5)
        assert bottle in {x["id"] for x in r}
        assert "bought_together" in next(x for x in r if x["id"] == bottle)["ranks"]
        r = engine.recommend([shoe], k=5, filters={"category": "Kitchen"})
        assert {x["attributes"]["category"] for x in r} == {"Kitchen"}
    finally:
        engine.covisit = {}
    with pytest.raises(KeyError):
        engine.recommend(["nope"])


def test_repeated_ids_are_refused(catalogue):
    plan = advise(profile(catalogue), Constraints(offline=True))
    df = catalogue.copy()
    df.loc[1, plan.id_field] = df.loc[0, plan.id_field]
    with pytest.raises(ValueError, match="repeated"):
        Engine.build(df, plan)


@pytest.mark.parametrize("kind", ["rabitq-flat", "rabitq-ivf"])
def test_rabitq_recall_size_and_filters(kind):
    rng = np.random.default_rng(0)
    c = rng.normal(size=(200, 128))
    x = normalize(c[rng.integers(200, size=30000)] + 0.7 * rng.normal(size=(30000, 128)))
    q = normalize(c[rng.integers(200, size=30)] + 0.7 * rng.normal(size=(30, 128)))
    ix = RaBitQ.build(x, kind)
    assert ix.index.sa_code_size() <= 128 // 8 + 12
    even = np.arange(len(x)) % 2 == 0
    r, rf = [], []
    for v in q:
        s = x @ v
        r.append(len(set(ix.search(v, 10)[0]) & set(np.argsort(-s)[:10])) / 10)
        got = ix.search(v, 10, allowed=even, brute=100)[0]
        assert (got % 2 == 0).all() and len(got) == 10
        rf.append(len(set(got) & set(np.argsort(-np.where(even, s, -9))[:10])) / 10)
    assert np.mean(r) > 0.9 and np.mean(rf) > 0.9


def labels(engine):
    """Shoppers call things by words the catalogue does not contain."""
    slang = {"running shoe": "sneakers", "rain jacket": "anorak", "coffee grinder": "burr mill",
             "desk lamp": "luminaire", "usb cable": "charger cord", "yoga mat": "pilates pad",
             "water bottle": "canteen", "wool scarf": "muffler"}
    out = []
    for i, t in zip(engine.ids, engine.items["product_title"]):
        brand, rest = t.split(" ", 1)
        kind = next(k for k in slang if rest.startswith(k))
        color = rest[len(kind) + 1:].split()[0]
        out.append({"query": f"{color} {slang[kind]} {brand}", "product_id": i, "label": 1})
    return out


def test_learning_helps_on_unseen_queries_and_leaves_the_original_alone(catalogue):
    e = Engine.build(catalogue, advise(profile(catalogue), Constraints(offline=True)))
    old = e.model
    report = learn(e, labels(e), epochs=30, bs=64, k=10)
    assert report["model"]["applied"] and report["model"]["recall_after"] > report["model"]["recall_before"] + 0.2
    assert e.model is not old
    assert "running shoe" in e.search("black sneakers", k=1, mode="dense")[0]["title"]


def test_useless_labels_are_rejected(catalogue):
    e = Engine.build(catalogue, advise(profile(catalogue), Constraints(offline=True)))
    rng = np.random.default_rng(0)
    good = labels(e)
    for x in good:  # real queries, random products
        x["product_id"] = e.ids[rng.integers(len(e.ids))]
    old = e.model
    assert not finetune(e, prepare(e, good), epochs=2, bs=64, k=10)["applied"]
    assert e.model is old
    assert not finetune(e, prepare(e, good[:20]))["applied"]


def test_hub_model_path_with_a_tiny_random_transformer(catalogue, tmp_path):
    st = pytest.importorskip("sentence_transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    from sentence_transformers.sentence_transformer import modules as m
    from transformers import BertConfig, BertModel, BertTokenizer

    from atlas_rs.models import HubModel, load_model
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    texts = pd.concat([catalogue.product_title, pd.Series(["red sneakers query passage"])])
    words = texts.str.lower().str.split().explode()
    (tmp_path / "vocab.txt").write_text("\n".join(vocab + sorted(set(words))))
    BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path / "bert")
    size = len(vocab) + words.nunique()
    BertModel(BertConfig(vocab_size=size, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64)).save_pretrained(tmp_path / "bert")
    word = m.Transformer(str(tmp_path / "bert"), max_seq_length=64)
    net = st.SentenceTransformer(modules=[word, m.Pooling(32)], device="cpu")
    model = HubModel("tiny-e5", net)
    assert model.prompts == ("query: ", "passage: ")
    e = Engine.build(catalogue, advise(profile(catalogue)), model=model)
    before = e.model.encode(["red sneakers"], query=True)
    pairs = labels(e)[:80]
    tuned = e.model.clone().fit([x["query"] for x in pairs], catalogue.product_title.str.lower().tolist(),
                                list(range(80)), epochs=1, bs=8, lr=1e-3, out=str(tmp_path / "o"))
    assert np.allclose(before, e.model.encode(["red sneakers"], query=True))
    assert not np.allclose(before, tuned.encode(["red sneakers"], query=True))
    tuned.save(tmp_path / "saved")
    again = load_model(tmp_path / "saved")
    assert np.allclose(tuned.encode(["a lamp"]), again.encode(["a lamp"]), atol=1e-5)



def test_bm25f_matches_a_direct_implementation(tmp_path):
    from atlas_rs.lexical import BM25F, tokenize
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(30)]
    texts = {f: [" ".join(rng.choice(words, rng.integers(0, 9))) for _ in range(300)] for f in ("title", "body")}
    ix = BM25F.build(texts)
    ix.save(tmp_path)
    weights, q = {"title": 3.0, "body": 0.5}, "w1 w2 w1 unknown w29"
    want = np.zeros(300)
    mean = {f: np.mean([len(tokenize(t)) for t in rows]) for f, rows in texts.items()}
    for t in ("w1", "w2", "w29"):
        acc = np.array([sum(w * texts[f][i].split().count(t) / (0.25 + 0.75 * len(texts[f][i].split()) / mean[f])
                            for f, w in weights.items()) for i in range(300)])
        df = (acc > 0).sum()
        want += np.log1p((300 - df + 0.5) / (df + 0.5)) * acc * 2.2 / (acc + 1.2)
    for index in (ix, BM25F.load(tmp_path)):
        assert np.allclose(index.scores(q, weights), want, rtol=1e-4)
        some = np.array([0, 5, 77, 299])
        assert np.allclose(index.combine(index.parts(q, some), [3.0, 0.5]), want[some], rtol=1e-4)


def test_fusion_is_tuned_only_on_queries_the_model_never_saw(engine, monkeypatch):
    from atlas_rs import finetune as ft
    data = prepare(engine, labels(engine))
    seen = []
    monkeypatch.setattr(engine, "lexical", lambda q, k: seen.append(q) or np.zeros(1, int))
    monkeypatch.setattr(engine, "semantic", lambda q, k: (np.zeros(1, int), None))
    old = engine.plan.dense_weight
    ft.tune_fusion(engine, data)
    engine.plan.dense_weight = old
    assert seen and not set(seen) & set(data["train"]["query"])


def test_learning_never_leaves_hybrid_search_behind_on_a_small_shop(catalogue):
    """Every weight ties at recall@100 here; that once switched a perfect model off."""
    from atlas_rs import Atlas
    shop = Atlas.build(catalogue, offline=True)
    all_labels = pd.DataFrame(labels(shop.engine))
    test = all_labels.sample(frac=0.2, random_state=0)
    before = shop.evaluate(test, k=5).recall
    report = shop.learn(all_labels.drop(test.index), epochs=30, bs=64)
    after = shop.evaluate(test, k=5).recall
    assert report["k"] == 9 and report["fusion"]["dense_weight"] >= 1
    assert after["dense"] > before["dense"] and after["hybrid"] > before["hybrid"] + 0.2


def test_same_data_gives_the_same_index(catalogue):
    plan = advise(profile(catalogue), Constraints(offline=True))
    a, b = (Engine.build(catalogue.head(200), plan) for _ in range(2))
    assert a.model.tok.get_vocab() == b.model.tok.get_vocab()
    assert np.array_equal(a.vectors.full, b.vectors.full)
