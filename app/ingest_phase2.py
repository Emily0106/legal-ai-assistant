import os, re, json
import chromadb

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.schema import TextNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PDF_DIR = os.path.join("..", "data", "raw_pdfs")
CHROMA_DIR = os.path.join("..", "data", "chroma_legal_v2")   # 👈 DB mới cho Phase 2
COLLECTION_NAME = "legal_docs_v2"
NODES_DUMP = os.path.join("..", "data", "nodes_v2.jsonl")

ARTICLE_RE = re.compile(r"(^|\n)\s*(Điều\s+\d+)\.?\s*", re.IGNORECASE)

def split_by_article(text: str):
    # Tách theo "Điều X"
    parts = ARTICLE_RE.split(text)
    # parts dạng: [prefix, sep, "Điều 1", content, sep, "Điều 2", content, ...]
    chunks = []
    cur_article = None
    buf = ""

    for i in range(len(parts)):
        p = parts[i]
        if isinstance(p, str) and p.strip().lower().startswith("điều "):
            # flush cái trước
            if cur_article and buf.strip():
                chunks.append((cur_article, buf.strip()))
            cur_article = p.strip()
            buf = ""
        else:
            buf += p if isinstance(p, str) else ""

    if cur_article and buf.strip():
        chunks.append((cur_article, buf.strip()))
    return chunks

def guess_doc_name(file_name: str):
    base = os.path.splitext(os.path.basename(file_name))[0]
    return base

def ingest():
    if not os.path.exists(PDF_DIR):
        raise FileNotFoundError(f"Không thấy PDF_DIR: {os.path.abspath(PDF_DIR)}")

    documents = SimpleDirectoryReader(
        input_dir=PDF_DIR,
        recursive=True,
        required_exts=[".pdf"],
        filename_as_id=True,
    ).load_data()

    if not documents:
        raise RuntimeError("Không load được PDF nào.")

    # Embedding local (giống Phase 1)
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    nodes: list[TextNode] = []
    fallback_splitter = SentenceSplitter(chunk_size=700, chunk_overlap=80)

    for doc in documents:
        file_name = (doc.metadata or {}).get("file_name") or (doc.metadata or {}).get("source") or "unknown.pdf"
        law_name = guess_doc_name(file_name)

        text = doc.text or ""
        article_chunks = split_by_article(text)

        if len(article_chunks) < 3:
            # PDF khó tách Điều (scan/format lạ) -> fallback chunk sentence
            for n in fallback_splitter.get_nodes_from_documents([doc]):
                md = n.metadata or {}
                md.update({"law_name": law_name})
                nodes.append(TextNode(text=n.get_text(), metadata=md))
            continue

        for (article, content) in article_chunks:
            md = {
                "file_name": os.path.basename(file_name),
                "law_name": law_name,
                "article": article,  # ví dụ "Điều 139"
            }
            nodes.append(TextNode(text=content, metadata=md))

    # Dump nodes để BM25 dùng lại (Phase 2 Hybrid)
    os.makedirs(os.path.dirname(NODES_DUMP), exist_ok=True)
    with open(NODES_DUMP, "w", encoding="utf-8") as f:
        for n in nodes:
            f.write(json.dumps({"text": n.text, "metadata": n.metadata}, ensure_ascii=False) + "\n")

    # Persist Chroma
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    _ = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)

    print("✅ Phase 2 ingest xong!")
    print("📁 PDF_DIR:", os.path.abspath(PDF_DIR))
    print("🧠 Chroma:", os.path.abspath(CHROMA_DIR))
    print("📦 Collection:", COLLECTION_NAME)
    print("🧾 Nodes dump:", os.path.abspath(NODES_DUMP))
    print("🔢 #nodes:", len(nodes))

if __name__ == "__main__":
    ingest()
