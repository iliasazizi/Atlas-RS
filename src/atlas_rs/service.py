"""Configured sources and indexes, shared by the HTTP API, the agent server and the command line.

Config file (JSON):
  {"index_dir": "indexes",
   "sources": {"shop": {"source": "${SHOP_DB_URL}", "table": "products"}}}
Sources are named here and never accepted from HTTP callers, who could otherwise read any file or
database the server can reach. `${NAME}` is read from the environment, so secrets stay out of the file.
"""
import json
import os
import re
import threading
from pathlib import Path

from . import sources
from .advisor import advise, openai_compatible, refine, validate
from .engine import Engine
from .profile import profile

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


class Service:
    def __init__(self, config=None):
        config = config or {}
        self.sources = config.get("sources", {})
        self.dir = Path(config.get("index_dir", "indexes"))
        self.engines, self.lock, self.building = {}, threading.Lock(), threading.Lock()

    @classmethod
    def from_file(cls, path):
        def env(m):
            if m[1] not in os.environ:
                raise ValueError(f"environment variable {m[1]} is not set")
            return json.dumps(os.environ[m[1]])[1:-1]
        return cls(json.loads(re.sub(r"\$\{(\w+)\}", env, Path(path).read_text())))

    def path(self, name):
        if not NAME.fullmatch(name):
            raise ValueError("index names use letters, digits, '-' and '_'")
        return self.dir / name

    def data(self, source, limit=None):
        if source not in self.sources:
            raise KeyError(f"unknown source '{source}'; configured: {', '.join(self.sources) or 'none'}")
        s = self.sources[source]
        return sources.load(s["source"], s.get("table"), s.get("query"), limit)

    def advise(self, df, constraints=None):
        p = profile(df)
        plan = advise(p, constraints)
        if os.environ.get("ATLAS_LLM_URL"):
            plan = refine(plan, p, openai_compatible(os.environ["ATLAS_LLM_URL"],
                                                     os.environ.get("ATLAS_LLM_MODEL", ""),
                                                     os.environ.get("ATLAS_LLM_KEY")))
        return p, plan

    def build(self, name, df, plan):
        target = self.path(name)
        validate(plan, profile(df))
        with self.building:
            engine = Engine.build(df, plan)
            engine.save(target)
        with self.lock:
            self.engines[name] = engine
        return engine

    def replace(self, name, engine):
        engine.save(self.path(name))
        with self.lock:
            self.engines[name] = engine

    def names(self):
        saved = [p.parent.name for p in self.dir.glob("*/plan.json") if NAME.fullmatch(p.parent.name)]
        return sorted({*self.engines, *saved})

    def engine(self, name):
        with self.lock:
            if name not in self.engines:
                p = self.path(name)
                if not (p / "plan.json").exists():
                    raise KeyError(f"unknown index '{name}'; available: {', '.join(self.names()) or 'none'}")
                self.engines[name] = Engine.load(p)
            return self.engines[name]
