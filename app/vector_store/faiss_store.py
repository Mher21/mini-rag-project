import faiss
import numpy as np
import pickle


def build_faiss(
    embeddings,
    chunks,
    index_path="vector_db/faiss.index",
    chunks_path="vector_db/chunks.pkl",
):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, index_path)
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)


def load_faiss(index_path="vector_db/faiss.index", chunks_path="vector_db/chunks.pkl"):
    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks
