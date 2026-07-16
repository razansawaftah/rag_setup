import json
from threading import Thread
from transformers import pipeline, TextIteratorStreamer
from retrieval import retrieve_and_rerank
import database # <-- 1. Import our new database file!

_generator = None

def get_generator():
    global _generator
    if _generator is None:
        print("🤖 Loading LLM (Qwen/Qwen2.5-0.5B-Instruct)...")
        print("   (This is ~1GB, so it might take a minute on the first run!)")
        
        GEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
        _generator = pipeline("text-generation", model=GEN_MODEL, dtype="auto")
        
    return _generator

# 2. Update to accept chat_id
def stream_answer(question: str, chat_id: str):
    top_chunks = retrieve_and_rerank(question)
    
    if not top_chunks:
        fallback_text = "I couldn't find any relevant information to answer your question."
        fallback_data = json.dumps({"text": fallback_text})
        yield f"data: {fallback_data}\n\n"
        # Save fallback response to database
        database.save_message(chat_id, "assistant", fallback_text)
        return
        
    # We add [1], [2], etc. to the front of each text chunk so the AI knows its number
    context = "\n\n".join(f"[{i+1}] {chunk.page_content}" for i, chunk in enumerate(top_chunks))
    
    messages = [
        {
            "role": "system",
            "content": "You are a security-controls assistant. Answer ONLY from the context below. If the answer is not in the context, say you don't know."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    
    print("\n✍️ Generating streaming answer...")
    generator = get_generator()
    
    streamer = TextIteratorStreamer(generator.tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    def generate_task():
        generator(messages, max_new_tokens=256, do_sample=False, streamer=streamer)

    thread = Thread(target=generate_task)
    thread.start()
    
    # 3. Create an empty string to collect the full answer as it streams
    full_answer = ""
    
    for new_text in streamer:
        if new_text:
            full_answer += new_text # Add each word to our full answer
            chunk_data = json.dumps({"text": new_text})
            yield f"data: {chunk_data}\n\n"
            
    # 4. Prepare the citations list
    citations_list = []
    for chunk in top_chunks:
        metadata = getattr(chunk, 'metadata', {})
        raw_source = metadata.get("source", "Security Document")
        doc_name = raw_source.split("/")[-1].split("\\")[-1] 
        
        # 1. Look for 'page' or 'page_number' in the metadata
        page_num = metadata.get("page", metadata.get("page_number", "N/A"))
        
        # 2. If it found a number, add 1 because LangChain pages start at 0!
        if isinstance(page_num, int):
            page_num = str(page_num + 1)
            
        snippet = chunk.page_content[:150].strip() + "..." # Grab a slightly longer snippet
        
        citations_list.append({
            "document": doc_name,
            "page": page_num,
            "snippet": snippet
        })
        
    # 5. Save the complete answer + citations to MongoDB!
    database.save_message(chat_id, "assistant", full_answer, citations_list)
    
    # 6. Send one final chunk to the frontend containing the citations
    final_data = json.dumps({
        "text": "", 
        "citations": citations_list
    })
    yield f"data: {final_data}\n\n"