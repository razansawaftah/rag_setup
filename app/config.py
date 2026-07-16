import truststore
truststore.inject_into_ssl()

import os
from pathlib import Path

# Anchor paths to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"
IMAGES_DIR = CACHE_DIR / "images"

# Ensure our necessary directories exist
CACHE_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

def get_pdf_path() -> Path:
    try:
        return next(DATA_DIR.glob("*.pdf"))
    except StopIteration:
        raise FileNotFoundError(f"No PDF found in the data directory: {DATA_DIR}")

# --- Test Block ---
if __name__ == "__main__":
    print("✅ Config loaded successfully (with Truststore SSL patch)!")