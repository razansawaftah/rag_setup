import pickle
import re
from collections import defaultdict
from langchain_unstructured import UnstructuredLoader

# Import our paths from the config file we just made
from config import CACHE_DIR, IMAGES_DIR, get_pdf_path

def load_and_chunk_document():
    pdf_path = get_pdf_path()
    chunks_cache = CACHE_DIR / "chunks.pkl"

    # 1. Check if we already did the hard work (cache)
    if chunks_cache.exists():
        print("📦 Loading cached chunks...")
        with open(chunks_cache, "rb") as f:
            chunks = pickle.load(f)
        return chunks

    # 2. Parse and Chunk the PDF
    print("🔍 Parsing and chunking PDF (this might take a minute)...")
    loader = UnstructuredLoader(
        file_path=str(pdf_path),
        strategy="fast",
        extract_image_block_types=["Image", "Table"],
        extract_image_block_output_dir=str(IMAGES_DIR),
        chunking_strategy="by_title",
        max_characters=1400,
        new_after_n_chars=1200,
        combine_text_under_n_chars=250,
        overlap=140,
    )
    chunks = loader.load()

    # 3. Link any extracted images/tables back to the chunks they came from
    saved_images = sorted(p for p in IMAGES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    images_by_page = defaultdict(list)
    
    for p in saved_images:
        m = re.search(r"-(\d+)-\d+$", p.stem)
        if m:
            images_by_page[int(m.group(1))].append(str(p))

    for c in chunks:
        page = c.metadata.get("page_number")
        c.metadata["image_paths"] = images_by_page.get(page, [])
        
        # --- NEW: Explicitly save the page so it survives the database ---
        if page:
            c.metadata["page"] = int(page)
    # 4. Save to cache so we don't have to wait next time
    with open(chunks_cache, "wb") as f:
        pickle.dump(chunks, f)
    
    print(f"✅ Parsed, chunked, and linked {len(chunks)} chunks!")
    return chunks

# --- Test Block ---
if __name__ == "__main__":
    chunks = load_and_chunk_document()
    print(f"Total chunks ready: {len(chunks)}")
    if chunks:
        print(f"Sample chunk snippet:\n{chunks[3].page_content[:200]}...")