"""HTTP API. Search routes are public; routes that read sources or change indexes need a token."""
import copy
import hmac
import os
from typing import Any, Literal

from ._extras import need

need("fastapi", "server")

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .advisor import Constraints, Plan
from .finetune import learn
from .service import Service
from .vectors import normalize


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(10, ge=1, le=100)
    offset: int = Field(0, ge=0, le=400)
    filters: dict[str, Any] = {}
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"


class RecommendIn(BaseModel):
    history: list[str] = Field(min_length=1, max_length=100, description="product ids, oldest first")
    k: int = Field(10, ge=1, le=100)
    filters: dict[str, Any] = {}


class EmbedIn(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class AdviseIn(BaseModel):
    source: str
    constraints: Constraints = Constraints()


class BuildIn(BaseModel):
    source: str
    plan: Plan | None = None
    constraints: Constraints = Constraints()


class Label(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    product_id: str
    label: float = Field(1.0, ge=0, le=1)


class LearnIn(BaseModel):
    labels: list[Label] = Field(min_length=1, max_length=2_000_000)
    model: bool = True


class Event(BaseModel):
    user_id: str
    product_id: str
    timestamp: float = 0


class EventsIn(BaseModel):
    events: list[Event] = Field(min_length=1, max_length=5_000_000)


def create_app(service: Service, token: str | None = None):
    token = token or os.environ.get("ATLAS_ADMIN_TOKEN")
    app = FastAPI(title="Atlas RS", version=__version__,
                  description="Product search and recommendation over any catalogue")

    def admin(authorization: str = Header("")):
        if not token:
            raise HTTPException(403, "admin routes are off: set ATLAS_ADMIN_TOKEN to enable them")
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "missing or wrong admin token")

    @app.exception_handler(KeyError)
    def missing(_: Request, e: KeyError):
        return JSONResponse({"detail": str(e.args[0])}, 404)

    @app.exception_handler(ValueError)
    def invalid(_: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, 422)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "indexes": service.names()}

    @app.post("/advise", dependencies=[Depends(admin)])
    def advise_route(b: AdviseIn):
        """Profile a source and recommend fields, model, index and client/server placement."""
        p, plan = service.advise(service.data(b.source), b.constraints)
        return {"profile": p, "plan": plan}

    @app.post("/indexes/{name}", dependencies=[Depends(admin)])
    def build(name: str, b: BuildIn):
        df = service.data(b.source)
        plan = b.plan or service.advise(df, b.constraints)[1]
        engine = service.build(name, df, plan)
        return {"index": name, "products": len(engine.items), "plan": engine.plan}

    @app.post("/indexes/{name}/learn", dependencies=[Depends(admin)])
    def learn_route(name: str, b: LearnIn):
        """Tune field weights and fine-tune the model from labels; changes are kept only if they help."""
        live = service.engine(name)
        with service.building:
            engine = copy.copy(live)  # searches keep using the live engine until the new one is ready
            engine.plan = live.plan.model_copy(deep=True)
            report = learn(engine, [x.model_dump() for x in b.labels], model=b.model)
            service.replace(name, engine)
        return report

    @app.post("/indexes/{name}/events", dependencies=[Depends(admin)])
    def events(name: str, b: EventsIn):
        """Replace the co-visitation data used by recommendations."""
        with service.building:
            engine = copy.copy(service.engine(name))
            n = engine.learn_events([x.model_dump() for x in b.events])
            service.replace(name, engine)
        return {"products_with_neighbors": n}

    @app.get("/indexes/{name}")
    def info(name: str):
        """What a client or an agent needs to know. The full plan stays private."""
        e = service.engine(name)
        return {"products": len(e.items), "currency": e.plan.currency, "price_field": e.plan.price_field,
                "filters": e.facets(), "placement": e.plan.placement}

    @app.post("/indexes/{name}/search")
    def search(name: str, b: SearchIn):
        return {"products": service.engine(name).search(b.query, b.k, b.filters, b.mode, b.offset)}

    @app.post("/indexes/{name}/recommend")
    def recommend(name: str, b: RecommendIn):
        return {"products": service.engine(name).recommend(b.history, b.k, b.filters)}

    @app.get("/indexes/{name}/products/{product_id:path}")
    def product(name: str, product_id: str):
        e = service.engine(name)
        return e.result(e.rows([product_id])[0])

    @app.post("/indexes/{name}/embed")
    def embed(name: str, b: EmbedIn):
        """Query vector in the rotated space the browser client searches in."""
        e = service.engine(name)
        return {"vector": (normalize(e.model.encode([b.query], query=True)) @ e.vectors.rotation)[0].tolist()}

    return app
