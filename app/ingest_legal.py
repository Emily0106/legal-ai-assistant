import os
import chromadb

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

# ✅ Local embeddings (free, no OpenAI quota)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PDF_DIR = os.path.join("..", "data", "raw_pdfs")
CHROMA_DIR = os.path.join("..", "data", "chroma_legal")
COLLECTION_NAME = "legal_docs"

def ingest():
    if not os.path.exists(PDF_DIR):
        raise FileNotFoundError(f"Không thấy thư mục PDF: {os.path.abspath(PDF_DIR)}")

    # 1) Load PDFs
    documents = SimpleDirectoryReader(
        input_dir=PDF_DIR,
        recursive=True,
        required_exts=[".pdf"],
        filename_as_id=True,
    ).load_data()

    if not documents:
        raise RuntimeError("Không load được document nào. Kiểm tra PDF_DIR và định dạng PDF.")

    # 2) Chunk MVP
    splitter = SentenceSplitter(chunk_size=700, chunk_overlap=80)
    nodes = splitter.get_nodes_from_documents(documents)

    # 3) Chroma persist
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 4) Build index with LOCAL embeddings
    embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    _ = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model
    )

    print("✅ Ingest xong!")
    print("📁 PDF_DIR:", os.path.abspath(PDF_DIR))
    print("🧠 Chroma persist:", os.path.abspath(CHROMA_DIR))
    print("📦 Collection:", COLLECTION_NAME)
    print("🔢 #chunks:", len(nodes))

if __name__ == "__main__":
    ingest()
