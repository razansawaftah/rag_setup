import config  # This silently applies the truststore fix!
from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():
    print("🧠 Loading embedding model (BAAI/bge-small-en-v1.5)...")
    
    # We use the exact same model from your notebook, configured for CPU
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}, # Required for reliable similarity search
    )
    return embeddings

# --- Test Block ---
if __name__ == "__main__":
    model = get_embedding_model()
    test_question = "How long must audit logs be retained?"
    
    # Let's test it by embedding a single question
    vec = model.embed_query(test_question)
    
    print(f"✅ Model loaded successfully!")
    print(f"📏 Vector dimension: {len(vec)}")
    print(f"🔢 First 5 numbers: {[round(x, 4) for x in vec[:5]]}")