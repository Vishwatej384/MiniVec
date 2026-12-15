from __future__ import annotations

from fastapi import APIRouter, Request

from .schemas import Create, Data, Item, Query

router = APIRouter()
base = "/collections"
one = base + "/{name}"
vectors = one + "/vectors"


@router.get("/health")
def health() -> dict:
    """Report service liveness."""
    return {"status": "ok"}


@router.post(base, status_code=201)
def create(request: Request, body: Create) -> dict:
    """Create a durable named collection."""
    return request.app.state.engine.create(**body.model_dump())


@router.get(base)
def names(request: Request) -> list[str]:
    """List collection names in sorted order."""
    return request.app.state.engine.names()


@router.delete(one)
def drop(request: Request, name: str) -> dict:
    """Remove the collection and all its records."""
    return request.app.state.engine.call(name, "drop")


@router.post(vectors, status_code=201)
def insert(request: Request, name: str, body: Item | list[Item]) -> dict:
    """Insert one record or an atomic batch."""
    items = body if isinstance(body, list) else [body]
    return request.app.state.engine.call(name, "put", [r.model_dump() for r in items])


@router.get(vectors + "/{id}")
def get(request: Request, name: str, id: str) -> dict:
    """Return a detached copy of one record."""
    return request.app.state.engine.call(name, "get", id)


@router.put(vectors + "/{id}")
def update(request: Request, name: str, id: str, body: Data) -> dict:
    """Replace a record including its metadata."""
    return request.app.state.engine.call(
        name, "put", [dict(id=id, **body.model_dump())], update=True
    )


@router.delete(vectors + "/{id}")
def delete(request: Request, name: str, id: str) -> dict:
    """Log a soft deletion."""
    return request.app.state.engine.call(name, "delete", id)


@router.post(one + "/search")
def search(request: Request, name: str, body: Query) -> list[dict]:
    """Return nearest rows in ascending distance order."""
    return request.app.state.engine.call(name, "search", **body.model_dump())


@router.post(one + "/compact")
def compact(request: Request, name: str) -> dict:
    """Remove tombstones and checkpoint live rows."""
    return request.app.state.engine.call(name, "compact")


@router.get(one + "/stats")
def stats(request: Request, name: str) -> dict:
    """Report configuration and logical record counts."""
    return request.app.state.engine.call(name, "stats")
