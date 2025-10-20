import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)


MILVUS_HOST = os.getenv("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "demo_api")
VECTOR_FIELD = "vector"
ID_FIELD = "id"
DIM = int(os.getenv("DIM", "128"))

INDEX_PARAMS = {
    "index_type": "HNSW",
    "metric_type": "IP",
    "params": {"M": 16, "efConstruction": 200},
}

SEARCH_PARAMS = {"metric_type": INDEX_PARAMS["metric_type"], "params": {"ef": 64}}

app = FastAPI(title="Milvus FastAPI Example")


_collection_cache: Optional[Collection] = None


def ensure_connected() -> None:
    if "default" not in connections.list_connections():
        connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)


def ensure_collection() -> Collection:
    global _collection_cache

    if _collection_cache is not None:
        return _collection_cache

    ensure_connected()

    if not utility.has_collection(COLLECTION_NAME):
        id_field = FieldSchema(name=ID_FIELD, dtype=DataType.INT64, is_primary=True, auto_id=True)
        vec_field = FieldSchema(name=VECTOR_FIELD, dtype=DataType.FLOAT_VECTOR, dim=DIM)
        schema = CollectionSchema(fields=[id_field, vec_field], description="Web API demo schema")
        coll = Collection(name=COLLECTION_NAME, schema=schema)
    else:
        coll = Collection(name=COLLECTION_NAME)

    # Create index if missing
    try:
        has_index = len(coll.indexes) > 0
    except Exception:
        has_index = False
    if not has_index:
        coll.create_index(field_name=VECTOR_FIELD, index_params=INDEX_PARAMS, timeout=180)

    # Load once and cache
    coll.load(replica_number=1)
    _collection_cache = coll
    return coll


def release_collection() -> None:
    global _collection_cache
    if _collection_cache is not None:
        try:
            _collection_cache.release()
        finally:
            _collection_cache = None


class InsertRequest(BaseModel):
    vectors: List[List[float]] = Field(..., description="List of vectors, each of length DIM")


class InsertResponse(BaseModel):
    insert_count: int
    ids: Optional[List[int]]


class SearchRequest(BaseModel):
    query_vectors: List[List[float]]
    top_k: int = Field(5, gt=0, le=1000)
    consistency_level: Optional[str] = None


class SearchHit(BaseModel):
    id: int
    distance: float


class SearchResponse(BaseModel):
    results: List[List[SearchHit]]


@app.on_event("startup")
def on_startup() -> None:
    ensure_connected()
    ensure_collection()


@app.on_event("shutdown")
def on_shutdown() -> None:
    try:
        release_collection()
    finally:
        try:
            connections.disconnect(alias="default")
        except Exception:
            pass


@app.get("/health")
def health() -> dict:
    try:
        ensure_connected()
        version = utility.get_server_version()
        return {"status": "ok", "milvus_version": version}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}


@app.post("/insert", response_model=InsertResponse)
def insert_vectors(payload: InsertRequest) -> InsertResponse:
    coll = ensure_collection()

    if len(payload.vectors) == 0:
        return InsertResponse(insert_count=0, ids=[])

    for vec in payload.vectors:
        if len(vec) != DIM:
            raise HTTPException(status_code=400, detail=f"All vectors must have length {DIM}")

    try:
        mr = coll.insert([payload.vectors])
        coll.flush()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Insert failed: {exc}")

    try:
        ids = list(mr.primary_keys) if mr is not None else None
    except Exception:
        ids = None
    return InsertResponse(insert_count=len(payload.vectors), ids=ids)


@app.post("/search", response_model=SearchResponse)
def search_vectors(payload: SearchRequest) -> SearchResponse:
    coll = ensure_collection()

    if len(payload.query_vectors) == 0:
        return SearchResponse(results=[])

    for vec in payload.query_vectors:
        if len(vec) != DIM:
            raise HTTPException(status_code=400, detail=f"All query vectors must have length {DIM}")

    try:
        coll.load(replica_number=1)
    except Exception:
        pass

    try:
        results = coll.search(
            data=payload.query_vectors,
            anns_field=VECTOR_FIELD,
            param=SEARCH_PARAMS,
            limit=payload.top_k,
            output_fields=[],
            consistency_level=payload.consistency_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}")

    serialized: List[List[SearchHit]] = []
    for hits in results:
        group: List[SearchHit] = []
        for hit in hits:
            group.append(SearchHit(id=int(hit.id), distance=float(hit.distance)))
        serialized.append(group)

    return SearchResponse(results=serialized)


@app.post("/release")
def release_loaded_collection() -> dict:
    release_collection()
    return {"released": True}


@app.delete("/drop")
def drop_collection() -> dict:
    global _collection_cache
    ensure_connected()
    if utility.has_collection(COLLECTION_NAME):
        if _collection_cache is not None:
            try:
                _collection_cache.release()
            except Exception:
                pass
            _collection_cache = None
        Collection(name=COLLECTION_NAME).drop()
        return {"dropped": True}
    return {"dropped": False}


if __name__ == "__main__":
    try:
        import uvicorn  # type: ignore

        uvicorn.run("examples.web_api_fastapi:app", host="0.0.0.0", port=8000, reload=False)
    except Exception as exc:  # pragma: no cover
        print(
            "Failed to start with uvicorn. Install with 'pip install uvicorn fastapi' or run via:\n"
            "  uvicorn examples.web_api_fastapi:app --host 0.0.0.0 --port 8000\n",
            exc,
        )


