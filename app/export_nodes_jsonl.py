import json
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_legal_v2"
COLLECTION_NAME = "legal_docs_v2"
OUT = BASE_DIR / "data" / "nodes_v2_clean.jsonl"

client = chromadb.PersistentClient(path=str(CHROMA_DIR))
col = client.get_or_create_collection(COLLECTION_NAME)

# lấy toàn bộ docs + metadata
# Chroma trả về dict: ids, documents, metadatas
data = col.get(include=["documents", "metadatas"])

count = 0
with open(OUT, "w", encoding="utf-8") as f:
    for doc, md in zip(data["documents"], data["metadatas"]):
        obj = {
            "text": doc,
            "metadata": md or {}
        }
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        count += 1

print("Wrote:", count, "to", OUT)
