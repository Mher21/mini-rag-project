from retrieval.retriever import retrieve
from llm.llm import generate_answer


def rag_query(query: str, index=None, chunks=None) -> str:
    """
    Executes a RAG query:
    1) retrieves top-k relevant chunks from FAISS
    2) formats the prompt
    3) sends to LLM and returns the answer
    """
    chunks = retrieve(query, index=index, chunks=chunks)
    context = "\n\n".join(chunks)

    prompt = f"""
Answer the question using only the context below:

Context:
{context}

Question:
{query}
"""
    print(f"Generated prompt for LLM:\n{prompt}")
    return generate_answer(prompt)
