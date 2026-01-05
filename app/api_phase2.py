# app/api_phase2.py
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.phase25 import synthesize_legal_answer  # NOTE: dùng relative import trong package app/


# -------------------------
# Paths / Globals
# -------------------------
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent  # project root
DATA_DIR = ROOT_DIR / "data"

NODES_JSONL = DATA_DIR / "nodes_v2_clean.jsonl"
CHROMA_DIR = DATA_DIR / "chroma_legal_v2"
CHROMA_COLLECTION = "legal_docs_v2"

# Embedding model (HF) - bạn đang dùng paraphrase-multilingual-MiniLM-L12-v2
HF_EMBED_MODEL = os.getenv("HF_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# runtime objects
app = FastAPI(title="Legal AI Assistant - Phase 2 / 2.5", version="2.5")

_bm25: Optional[BM25Okapi] = None
_bm25_nodes: List[Dict[str, Any]] = []
_bm25_corpus_tokens: List[List[str]] = []

_embedder: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_chroma_collection = None


# -------------------------
# Request/Response Schemas
# -------------------------
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = 5
    bm25_k: int = 20
    vector_k: int = 20
    do_synthesis: bool = True


class SourceOut(BaseModel):
    file: Optional[str] = None
    law_name: Optional[str] = None
    article: Optional[str] = None
    score: Optional[float] = None
    snippet: str


class QueryResponse(BaseModel):
    query: str
    answer: Optional[str] = None
    top_sources: List[SourceOut]


# -------------------------
# Helpers
# -------------------------
def _tokenize_vi(text: str) -> List[str]:
    # tokenizer đơn giản, đủ dùng cho BM25 baseline
    text = (text or "").lower()
    return [t for t in "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text).split() if t]


def _load_bm25_nodes(jsonl_path: Path) -> Tuple[BM25Okapi, List[Dict[str, Any]], List[List[str]]]:
    nodes: List[Dict[str, Any]] = []
    corpus_tokens: List[List[str]] = []

    skipped = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                skipped += 1
                continue

            # normalize fields
            snippet = obj.get("text") or obj.get("snippet") or obj.get("node_text") or ""
            snippet = str(snippet).strip()
            if not snippet:
                continue

            nodes.append(obj)
            corpus_tokens.append(_tokenize_vi(snippet))

    bm25 = BM25Okapi(corpus_tokens)
    print(f"[BM25] Loaded nodes={len(nodes)}, skipped_bad_lines={skipped}, path={jsonl_path}")
    return bm25, nodes, corpus_tokens


def _init_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(HF_EMBED_MODEL)
    return _embedder


def _init_chroma():
    """
    QUAN TRỌNG: Không truyền embedding_function vào collection để tránh:
    'Embedding function conflict ... new vs persisted'
    Ta sẽ tự embed query và query bằng query_embeddings.
    """
    global _chroma_client, _chroma_collection

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    _chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    _chroma_collection = _chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    print("[Startup] OK: collection=", CHROMA_COLLECTION, "chroma_dir=", CHROMA_DIR)


def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _clean_source(obj: Dict[str, Any], score: Optional[float] = None) -> Dict[str, Any]:
    """
    Trả về source gọn, KHÔNG dump metadata/_node_content/file_path dài.
    """
    snippet = obj.get("snippet") or obj.get("text") or ""
    snippet = str(snippet).strip()

    return {
        "file": obj.get("file") or obj.get("file_name"),
        "law_name": obj.get("law_name") or obj.get("law"),
        "article": obj.get("article"),
        "score": score,
        "snippet": snippet,
    }


def _bm25_retrieve(query: str, k: int) -> List[Dict[str, Any]]:
    if _bm25 is None:
        return []
    tokens = _tokenize_vi(query)
    scores = _bm25.get_scores(tokens)
    idx = np.argsort(scores)[::-1][:k]
    out = []
    for i in idx:
        node = _bm25_nodes[int(i)]
        out.append(_clean_source(node, score=float(scores[int(i)])))
    return out


def _vector_retrieve(query: str, k: int) -> List[Dict[str, Any]]:
    if _chroma_collection is None:
        return []

    embedder = _init_embedder()
    q_emb = embedder.encode([query], normalize_embeddings=True)[0].tolist()

    res = _chroma_collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    out: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        # dist càng nhỏ càng giống; convert sang score kiểu "similarity"
        sim = None
        try:
            sim = float(1.0 - float(dist))
        except Exception:
            sim = None

        obj = {
            "snippet": doc,
            "file": meta.get("file") or meta.get("file_name"),
            "law_name": meta.get("law_name") or meta.get("law"),
            "article": meta.get("article"),
        }
        out.append(_clean_source(obj, score=sim))
    return out


def _merge_sources(bm25_sources: List[Dict[str, Any]], vec_sources: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    """
    Merge đơn giản: ưu tiên vector, sau đó bổ sung bm25, loại trùng theo (law_name+snippet prefix)
    """
    merged: List[Dict[str, Any]] = []
    seen = set()

    def key(s: Dict[str, Any]) -> str:
        law = (s.get("law_name") or "").strip().lower()
        snip = (s.get("snippet") or "").strip().lower()[:120]
        return f"{law}::{snip}"

    for s in vec_sources + bm25_sources:
        k = key(s)
        if k in seen:
            continue
        seen.add(k)
        if s.get("snippet"):
            merged.append(s)
        if len(merged) >= top_k:
            break

    return merged


# -------------------------
# Startup
# -------------------------
@app.on_event("startup")
def _startup():
    global _bm25, _bm25_nodes, _bm25_corpus_tokens
    if NODES_JSONL.exists():
        _bm25, _bm25_nodes, _bm25_corpus_tokens = _load_bm25_nodes(NODES_JSONL)
    else:
        print("[BM25] WARNING: nodes file not found:", NODES_JSONL)

    _init_chroma()
    _init_embedder()


# -------------------------
# Routes
# -------------------------
@app.get("/health")
def health():
    return {"ok": True}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    q = req.query.strip()

    bm25_sources = _bm25_retrieve(q, k=max(1, req.bm25_k))
    vec_sources = _vector_retrieve(q, k=max(1, req.vector_k))

    top_sources = _merge_sources(bm25_sources, vec_sources, top_k=max(1, req.top_k))

    answer: Optional[str] = None
    if req.do_synthesis:
        # Synthesis offline (NO OpenAI)
        answer = synthesize_legal_answer(q, top_sources)

    return {
        "query": q,
        "answer": answer,
        "top_sources": top_sources,
    }
