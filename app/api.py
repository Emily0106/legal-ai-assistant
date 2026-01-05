import os
import chromadb
from fastapi import FastAPI
from pydantic import BaseModel

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

CHROMA_DIR = os.path.join("..", "data", "chroma_legal")
COLLECTION_NAME = "legal_docs"

app = FastAPI(title="Legal AI Assistant - Phase 1 API")

class QueryReq(BaseModel):
    query: str
    top_k: int = 5

def load_index():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # IMPORTANT: dùng cùng embedding model như lúc ingest
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
        embed_model=embed_model
    )
    return index

index = load_index()

@app.get("/health")
def health():
    return {"status": "ok", "collection": COLLECTION_NAME}

@app.post("/query")
def query(req: QueryReq):
    qe = index.as_query_engine(similarity_top_k=req.top_k)
    resp = qe.query(req.query)

    sources = []
    for sn in getattr(resp, "source_nodes", [])[: req.top_k]:
        md = sn.node.metadata or {}
        sources.append({
            "file": md.get("file_name") or md.get("source"),
            "page": md.get("page_label") or md.get("page"),
            "score": getattr(sn, "score", None),
            "snippet": sn.node.get_text().replace("\n", " ")[:400]
        })

    return {"answer": str(resp), "sources": sources}
