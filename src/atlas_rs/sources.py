"""Read a product catalogue from a file, a SQL database or Python objects into one DataFrame."""
from pathlib import Path

import pandas as pd

from ._extras import need


def load(source, table=None, query=None, limit=None):
    """`source` is a DataFrame, a list of dicts, a file path or a SQLAlchemy database URL."""
    if isinstance(source, pd.DataFrame):
        df = source
    elif not isinstance(source, (str, Path)):
        df = pd.DataFrame(list(source))
    elif "://" in str(source):
        df = _sql(str(source), table, query, limit)
    else:
        df = _file(Path(source))
    df = (df.head(limit) if limit else df).reset_index(drop=True)
    if df.empty:
        raise ValueError("the source returned no products")
    df.columns = [str(c) for c in df.columns]
    return df


def _file(path):
    name = path.name.lower().removesuffix(".gz")
    if name.endswith((".csv", ".tsv")):
        return pd.read_csv(path, sep="\t" if name.endswith(".tsv") else ",", low_memory=False)
    if name.endswith((".jsonl", ".ndjson")):
        return pd.read_json(path, lines=True, dtype=False)
    if name.endswith(".json"):
        return pd.read_json(path, dtype=False)
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    raise ValueError(f"unsupported file type: {path.name} (use csv, tsv, json, jsonl or parquet)")


def _sql(url, table, query, limit):
    sa = need("sqlalchemy", "sql")

    engine = sa.create_engine(url)
    try:
        if query is None:
            names = sa.inspect(engine).get_table_names() + sa.inspect(engine).get_view_names()
            if table not in names:
                raise ValueError(f"choose a table with `table=`; available: {', '.join(sorted(names))}")
            stmt = sa.select(sa.Table(table, sa.MetaData(), autoload_with=engine))
            stmt = stmt.limit(limit) if limit else stmt
        else:
            stmt = sa.text(query)
        with engine.connect() as c:
            return pd.read_sql(stmt, c)
    finally:
        engine.dispose()
