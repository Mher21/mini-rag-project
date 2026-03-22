from ingestion.loader import load_rag_dataset
from ingestion.chunker import chunk_text
from embeddings.embedder import embed
from vector_store.faiss_store import build_faiss, load_faiss
from rag.pipeline import rag_query
from pathlib import Path
import argparse

VECTOR_DB_PATH = Path("vector_db/faiss.index")
CHUNKS_PATH = Path("vector_db/chunks.pkl")


def build_index(force_rebuild=False):
    if VECTOR_DB_PATH.exists() and CHUNKS_PATH.exists() and not force_rebuild:
        print(f"Vector DB already exists at {VECTOR_DB_PATH}. Skipping rebuild.")
        return load_faiss(str(VECTOR_DB_PATH), str(CHUNKS_PATH))

    print("Loading dataset...")
    docs = load_rag_dataset()
    print(f"Loaded {len(docs)} documents")

    if not docs:
        raise ValueError("No documents found in corpus. Check loader path and json files.")

    print("Chunking documents...")
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc))

    print("Generating embeddings...")
    embeddings = embed(all_chunks)

    print("Building FAISS index...")
    build_faiss(embeddings, all_chunks)
    print("Index built!")

    return load_faiss(str(VECTOR_DB_PATH), str(CHUNKS_PATH))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG project entry point")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of FAISS index")
    args = parser.parse_args()

    # Build index (or load existing one)
    index, chunks = build_index(force_rebuild=args.rebuild)

    # Test RAG query (uses loaded/built index and chunks)
    while True:
        q = input(">> ")
        if not q:
            continue
        print(rag_query(q, index=index, chunks=chunks))