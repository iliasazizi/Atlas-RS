"""Export a browser bundle: 1-bit RaBitQ codes plus public item fields, searched on the device."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import clean, plain

JS = Path(__file__).with_name("atlas-client.js")


def encode(x, rotation):
    """Sign bits of the rotated unit vectors, and <o, o_bar>, RaBitQ's correction factor."""
    r = np.asarray(x, "float32") @ rotation
    factor = np.abs(r).sum(1) / np.sqrt(r.shape[1])
    return np.packbits(r > 0, axis=1, bitorder="little"), factor.astype("<f4")


def export(engine, out, fields=None, max_mb=None, max_items=None):
    """`fields` are the item columns to publish; by default the plan's display fields.

    Everything written here becomes public. Private columns never reach the engine in the first place.
    """
    plan = engine.plan
    fields = list(plan.display) if fields is None else list(fields)
    unknown = set(fields) - set(engine.items.columns)
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    if engine.vectors.dim % 8:
        raise ValueError("the client needs a vector size divisible by 8")
    n = len(engine.items) if max_items is None else min(max_items, len(engine.items))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    codes, factor = encode(engine.vectors.vectors(np.arange(n)), engine.vectors.rotation)
    items = engine.items.iloc[:n]
    columns = {"id": items["_id"].tolist(), "title": clean(items[plan.title_field]).tolist()}
    if plan.price_field:
        columns["price"] = [plain(v) for v in pd.to_numeric(items[plan.price_field], errors="coerce")]
    for f in fields:
        if f != plan.price_field:
            columns[f] = [plain(v) for v in items[f]]
    body = json.dumps({"dim": engine.vectors.dim, "count": n, "currency": plan.currency, "columns": columns},
                      ensure_ascii=False, separators=(",", ":"))
    mb = (codes.nbytes + factor.nbytes + len(body.encode())) / 1e6
    if max_mb is not None and mb > max_mb:
        raise ValueError(f"the bundle would be {mb:.1f} MB, over the {max_mb:g} MB limit; "
                         "publish fewer fields or items, or keep this on the server")
    (out / "codes.bin").write_bytes(codes.tobytes())
    (out / "factors.bin").write_bytes(factor.tobytes())
    (out / "items.json").write_text(body, encoding="utf-8")
    shutil.copy(JS, out / "atlas-client.js")
    return {"items": n, "mb": round(mb, 3), "fields": list(columns)}
