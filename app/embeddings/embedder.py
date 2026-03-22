from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en")


def embed(texts):
    return model.encode(texts, show_progress_bar=True)
