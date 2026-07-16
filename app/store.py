import json
import copy
from config import CACHE_DIR
from parsing import load_and_chunk_document
from embedding import get_embedding_model

def build_vector_store():
    print("🗄️ Setting up the Vector Store...")
    
    # 1. Bring in the work from our previous steps!
    chunks = load_and_chunk_document()
    embeddings = get_embedding_model()
    INDEX_NAME = "RagChunks"
    
    # 2. Try to connect to Weaviate (if Docker is running)
    try:
        import weaviate
        from langchain_weaviate import WeaviateVectorStore
        
        client = weaviate.connect_to_local()
        assert client.is_ready()
        print("🟢 Connected to Weaviate.")
        
        if client.collections.exists(INDEX_NAME):
            client.collections.delete(INDEX_NAME)
            
        vectorstore = WeaviateVectorStore.from_documents(
            chunks, embedding=embeddings, client=client,
            index_name=INDEX_NAME, text_key="text",
        )
        print(f"✅ Stored {len(chunks)} chunks in Weaviate collection '{INDEX_NAME}'.")
        return vectorstore
        
    except Exception as e:
        # 3. If Weaviate isn't running, fall back to Chroma
        print("⚠️ Weaviate not reachable -> using Chroma fallback.")
        from langchain_chroma import Chroma
        
        # Chroma requires metadata to be simple text/numbers, so we convert lists to JSON strings
        def _chroma_safe(doc):
            d = copy.copy(doc)
            d.metadata = {
                k: (v if isinstance(v, (str, int, float, bool)) or v is None else json.dumps(v))
                for k, v in doc.metadata.items()
            }
            return d

        CHROMA_DIR = CACHE_DIR / "chroma"
        vectorstore = Chroma(
            collection_name=INDEX_NAME, 
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        )
        
        vectorstore.reset_collection() # Wipe old data before re-ingesting
        vectorstore.add_documents([_chroma_safe(c) for c in chunks])
        print(f"✅ Stored {len(chunks)} chunks in Chroma collection '{INDEX_NAME}' -> {CHROMA_DIR}")
        return vectorstore

# --- Test Block ---
if __name__ == "__main__":
    store = build_vector_store()
    print("🎉 Database ingestion complete!")