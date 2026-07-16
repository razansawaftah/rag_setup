
from sentence_transformers import CrossEncoder
from config import CACHE_DIR
from embedding import get_embedding_model

def get_existing_store():
    """Connects to the Chroma database we built in the previous step."""
    from langchain_chroma import Chroma
    
    embeddings = get_embedding_model()
    CHROMA_DIR = CACHE_DIR / "chroma"
    
    return Chroma(
        collection_name="RagChunks",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

def retrieve_and_rerank(question: str):
    print(f"\n🔎 Searching for answers to: '{question}'")
    
    # 1. Fast, wide retrieval (top 50)
    store = get_existing_store()
    retriever = store.as_retriever(search_kwargs={"k": 50})
    candidates = retriever.invoke(question)
    print(f"🎣 Retrieved {len(candidates)} initial candidate chunks.")

    # 2. Precise Reranking (top 5)
    print("⚖️ Reranking with cross-encoder (ms-marco-MiniLM-L-6-v2)...")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    
    # Score how well each chunk actually answers the question
    pairs = [(question, doc.page_content) for doc in candidates]
    scores = reranker.predict(pairs)
    
    # Sort them by the highest score and keep the top 5
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    top_docs = [doc for score, doc in ranked[:5]]
    
    print("✅ Reranking complete!")
    return top_docs

# --- Test Block ---
if __name__ == "__main__":
    test_question = "How long must audit logs be retained?"
    best_chunks = retrieve_and_rerank(test_question)
    
    print("\n🏆 Top Reranked Context:")
    for i, chunk in enumerate(best_chunks, 1):
        # We clean up the text slightly just for a prettier terminal output
        clean_text = chunk.page_content[:120].replace('\n', ' ').strip()
        print(f"  {i}. {clean_text}...")