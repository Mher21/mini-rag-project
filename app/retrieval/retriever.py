from vector_store.faiss_store import load_faiss
from embeddings.embedder import embed
import numpy as np


def retrieve(query, k=3, index=None, chunks=None):
    if index is None or chunks is None:
        index, chunks = load_faiss()
    query_vec = embed([query])
    D, I = index.search(np.array(query_vec), k)
    return [chunks[i] for i in I[0]]
