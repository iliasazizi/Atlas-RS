"""Command line: advise, build, search, recommend, learn, export-client, serve, mcp."""
import argparse
import json
import os
import sys
from pathlib import Path

from . import sources
from .advisor import Constraints, Plan
from .engine import Engine
from .service import Service


def add_source(p):
    p.add_argument("source", help="csv, tsv, json, jsonl or parquet file, or a SQLAlchemy database URL")
    p.add_argument("--table", help="database table or view")
    p.add_argument("--query", help="SQL query, instead of --table")
    p.add_argument("--limit", type=int)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--offline", action="store_true", help="never download a model")
    p.add_argument("--labeled-queries", type=int, default=0)
    p.add_argument("--client-budget-mb", type=float, default=20)
    p.add_argument("--private-catalogue", action="store_true", help="never publish a client bundle")
    p.add_argument("--currency", default="USD")


def show(p, plan, out=sys.stderr):
    def w(s=""):
        print(s, file=out)
    w(f"{p.rows:,} products, language: {p.language}\n")
    w("BM25 fields      " + ", ".join(f"{k} (x{v:g})" for k, v in plan.bm25.items()))
    w("Embedded fields  " + ", ".join(plan.embed))
    w("Filters          " + (", ".join(plan.filters) or "none"))
    w(f"Model            {plan.model}: {plan.reasons['model']}")
    w(f"Index            {plan.index}: {plan.reasons['index']}")
    w(f"Learning         {plan.reasons['finetune']}")
    if plan.excluded:
        w("\nLeft out")
        for k, v in plan.excluded.items():
            w(f"  {k}: {v}")
    w("\nWhere it runs")
    for x in plan.placement:
        w(f"  [{x.where:6}] {x.component}: {x.reason}")
    for x in plan.warnings:
        w(f"\nWarning: {x}")


def main(argv=None):
    a = argparse.ArgumentParser(prog="atlas", description=__doc__)
    sub = a.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("advise", help="profile a catalogue and print a plan as JSON")
    add_source(p)
    p = sub.add_parser("build", help="build an index")
    add_source(p)
    p.add_argument("--out", required=True)
    p.add_argument("--plan", help="plan JSON from `atlas advise`, possibly edited")
    p = sub.add_parser("search")
    p.add_argument("index")
    p.add_argument("text")
    p.add_argument("--filters", type=json.loads, default={}, help='JSON, e.g. \'{"price": {"max": 50}}\'')
    p.add_argument("-k", type=int, default=5)
    p = sub.add_parser("recommend")
    p.add_argument("index")
    p.add_argument("ids", nargs="+")
    p.add_argument("-k", type=int, default=5)
    p = sub.add_parser("learn", help="tune and fine-tune from a file of query, product_id, label")
    p.add_argument("index")
    p.add_argument("labels")
    p.add_argument("--no-model", action="store_true", help="only tune field and fusion weights")
    p = sub.add_parser("export-client", help="write the browser bundle")
    p.add_argument("index")
    p.add_argument("--out", required=True)
    p.add_argument("--fields", nargs="*")
    p.add_argument("--max-mb", type=float, default=20)
    p.add_argument("--max-items", type=int)
    p = sub.add_parser("serve", help="HTTP API")
    p.add_argument("--config")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("mcp", help="agent interface over stdio or HTTP")
    p.add_argument("index")
    p.add_argument("--http", action="store_true")
    a = a.parse_args(argv)

    def dump(x):
        print(json.dumps(x, indent=2, ensure_ascii=False, default=str))

    if a.cmd in ("advise", "build"):
        df = sources.load(a.source, a.table, a.query, a.limit)
        c = Constraints(gpu=a.gpu, offline=a.offline, labeled_queries=a.labeled_queries, currency=a.currency,
                        client_budget_mb=a.client_budget_mb, private_catalogue=a.private_catalogue)
        out = Path(a.out) if a.cmd == "build" else Path("indexes/x")
        s = Service({"index_dir": str(out.parent)})
        prof, plan = s.advise(df, c)
        if a.cmd == "build" and a.plan:
            plan = Plan.model_validate_json(Path(a.plan).read_text())
        show(prof, plan)
        if a.cmd == "advise":
            print(plan.model_dump_json(indent=2))
        else:
            s.build(out.name, df, plan)
            print(f"\nindex written to {out}", file=sys.stderr)
    elif a.cmd == "search":
        dump(Engine.load(a.index).search(a.text, a.k, a.filters))
    elif a.cmd == "recommend":
        dump(Engine.load(a.index).recommend(a.ids, a.k))
    elif a.cmd == "learn":
        from .finetune import learn
        e = Engine.load(a.index)
        report = learn(e, sources.load(a.labels), model=not a.no_model)
        e.save(a.index)
        dump(report)
    elif a.cmd == "export-client":
        from .client import export
        dump(export(Engine.load(a.index), a.out, a.fields, a.max_mb, a.max_items))
    elif a.cmd == "serve":
        import uvicorn

        from .api import create_app
        path = a.config or os.environ.get("ATLAS_CONFIG")
        uvicorn.run(create_app(Service.from_file(path) if path else Service()), host=a.host, port=a.port)
    elif a.cmd == "mcp":
        from .agent import create_agent_server
        e = Engine.load(a.index)
        create_agent_server(lambda: e).run("streamable-http" if a.http else "stdio")


if __name__ == "__main__":
    main()
