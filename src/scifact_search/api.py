"""Small FastAPI adapter for the SciFact retrieval project.

Run from the project root with:
    uvicorn scifact_search.api:app --app-dir src --reload
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(os.environ.get("SCIFACT_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
RAW_DIR = Path(os.environ.get("SCIFACT_RAW_DIR", PROJECT_ROOT / "data/raw/scifact"))
BM25_INDEX = Path(os.environ.get("SCIFACT_BM25_INDEX", PROJECT_ROOT / "indexes/bm25"))
DENSE_INDEX_ROOT = Path(os.environ.get("SCIFACT_DENSE_INDEX", PROJECT_ROOT / "indexes/dense"))
DENSE_MODEL_NAME = os.environ.get("SCIFACT_DENSE_MODEL", "bge-small")
DENSE_DEVICE = os.environ.get("SCIFACT_DENSE_DEVICE", "cpu")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    method: Literal["bm25", "qld", "dense", "hybrid"] = "bm25"
    top_k: int = Field(default=10, ge=1, le=100)


state: dict = {
    "dataset": None,
    "bm25": None,
    "qld": None,
    "dense": None,
    "hybrid": None,
    "errors": {},
}
retriever_lock = threading.RLock()
dense_init_lock = threading.Lock()


def _initialize() -> None:
    """Load inexpensive dataset/lexical components; dense is lazy-loaded on demand."""
    try:
        from .dataset import SciFactDataset

        state["dataset"] = SciFactDataset(RAW_DIR)
    except Exception as exc:  # surface setup errors through /api/status
        state["errors"]["dataset"] = f"{type(exc).__name__}: {exc}"
        return

    try:
        from .retrieval.bm25 import BM25Retriever

        state["bm25"] = BM25Retriever(BM25_INDEX, state["dataset"].abstracts)
    except Exception as exc:
        state["errors"]["bm25"] = f"{type(exc).__name__}: {exc}"

    try:
        from .retrieval.qld import QLDRetriever

        state["qld"] = QLDRetriever(BM25_INDEX, state["dataset"].abstracts)
    except Exception as exc:
        state["errors"]["qld"] = f"{type(exc).__name__}: {exc}"


def _get_dense():
    if state["dense"] is not None:
        return state["dense"]
    with dense_init_lock:
        if state["dense"] is not None:
            return state["dense"]
        if state["dataset"] is None:
            raise RuntimeError(state["errors"].get("dataset", "SciFact dataset did not load."))
        from .retrieval.dense import DenseRetriever
        from .retrieval.encoders import get_encoder_config

        config = get_encoder_config(DENSE_MODEL_NAME)
        index_dir = DENSE_INDEX_ROOT / config.name
        state["dense"] = DenseRetriever(
            index_dir,
            state["dataset"].abstracts,
            config=config,
            device=DENSE_DEVICE,
        )
        state["errors"].pop("dense", None)
        return state["dense"]


def _get_retriever(method: str):
    if state["dataset"] is None:
        raise RuntimeError(state["errors"].get("dataset", "SciFact dataset did not load."))
    if method == "bm25":
        retriever = state["bm25"]
    elif method == "qld":
        retriever = state["qld"]
    elif method == "dense":
        retriever = _get_dense()
    else:
        if state["bm25"] is None:
            raise RuntimeError(state["errors"].get("bm25", "BM25 index is unavailable."))
        dense = _get_dense()
        if state["hybrid"] is None:
            from .retrieval.hybrid import HybridRetriever
            state["hybrid"] = HybridRetriever(state["bm25"], dense, method="rrf")
        retriever = state["hybrid"]
    if retriever is None:
        raise RuntimeError(state["errors"].get(method, f"{method.upper()} is not available."))
    return retriever


@asynccontextmanager
async def lifespan(_: FastAPI):
    _initialize()
    yield
    for key in ("bm25", "qld", "dense"):
        retriever = state.get(key)
        if retriever is not None:
            try:
                retriever.close()
            except Exception:
                pass


app = FastAPI(title="SciFact Retrieval API", version="1.0.0", lifespan=lifespan)


@app.get("/api/status")
def get_status():
    dataset = state["dataset"]
    return {
        "ready": dataset is not None,
        "dataset": "SciFact" if dataset is not None else None,
        "documents": len(dataset.abstracts) if dataset is not None else 0,
        "methods": {
            "bm25": state["bm25"] is not None,
            "qld": state["qld"] is not None,
            "dense": state["dense"] is not None,
            "hybrid": state["hybrid"] is not None,
        },
        "dense_model": DENSE_MODEL_NAME,
        "dense_device": DENSE_DEVICE,
        "errors": state["errors"],
    }


@app.post("/api/search")
def search(request: SearchRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Enter a non-empty search query.")
    try:
        retriever = _get_retriever(request.method)
        started = time.perf_counter()
        with retriever_lock:
            hits = retriever.search(query, top_k=request.top_k)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    return {
        "query": query,
        "method": request.method,
        "elapsed_ms": elapsed_ms,
        "count": len(hits),
        "hits": [
            {
                "rank": rank,
                "doc_id": hit.abstract.doc_id,
                "title": hit.abstract.title,
                "abstract": " ".join(sentence.text for sentence in hit.abstract.sentences),
                "score": hit.score,
            }
            for rank, hit in enumerate(hits, start=1)
        ],
    }


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=FRONTEND_DIR), name="frontend-assets")
