# RAG Setup — Internal Ship Program

Starter project for the **Internal Ship Program** RAG track. It gives you a ready-to-run
environment for building a Retrieval-Augmented Generation (RAG) system with the
**LangChain ecosystem** and **local open-source models** — no API keys, your data never
leaves the machine.

The teaching notebook walks through a **complete** RAG pipeline on a real document
(CIS Controls v8), from raw PDF to a grounded answer:

```
  OFFLINE  (build once)                          ONLINE  (every question)
  Parse → Chunk → Embed → Store        ····▶     Retrieve → Rerank → Answer
  unstructured splitters bge-small Weaviate        top-50     top-5    llama3.2
```

| # | Stage | What it does | Tool / model |
|---|-------|--------------|--------------|
| 1 | **Parse** | Extract text, tables, and images from the PDF | `langchain-unstructured` (`hi_res` + OCR) |
| 2 | **Chunk** | Split into retrieval-sized pieces | `langchain-text-splitters` |
| 3 | **Embed** | Turn chunks into vectors, locally on CPU | `BAAI/bge-small-en-v1.5` |
| 4 | **Store** | Save vectors in a DB you can search by similarity | `langchain-weaviate` + Weaviate |
| 5 | **Retrieve** | Fetch the top-k candidate chunks for a question | `as_retriever(k=50)` |
| 6 | **Rerank** | Keep only the truly relevant few | `BAAI/bge-reranker-v2-m3` |
| 7 | **Answer** | Write a grounded answer from the chunks *(optional)* | `llama3.2:3b` via Ollama |

The accompanying deck (`RAG_Pipeline.pptx`) explains the same stages conceptually.

## Prerequisites

Make sure the following are installed **before** you start.

### 1. Python 3.12+

This project requires Python **3.12 or newer** (see `requires-python` in `pyproject.toml`).

### 2. uv (Python package/environment manager)

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Install it once:

```bash
# Linux / macOS / WSL
curl -LsSf https://astral.sh/uv/install.sh | sh
```

uv reads `pyproject.toml` + `uv.lock` and creates an isolated `.venv` for you — you don't
need to manage virtualenvs or `pip` by hand.

### 3. System packages for hi-res PDF parsing

`unstructured` uses OCR and a layout model to detect tables and images. Install these
system libraries (Debian / Ubuntu / WSL):

```bash
sudo apt-get update && sudo apt-get install -y poppler-utils tesseract-ocr libgl1
```

| Package | Why it's needed |
|---------|-----------------|
| `poppler-utils` | renders PDF pages to images |
| `tesseract-ocr` | reads text from those images (OCR) |
| `libgl1` | shared library the layout/vision model needs |

> On macOS use Homebrew instead: `brew install poppler tesseract`.

### 4. Docker (for Weaviate, recommended)

The vector database stage uses **Weaviate**. Running it in Docker is the recommended path
(an embedded fallback exists, but Docker is more reliable). Install
[Docker](https://docs.docker.com/get-docker/), then start Weaviate:

```bash
docker run -p 8080:8080 -p 50051:50051 cr.weaviate.io/semitechnologies/weaviate:1.27.0
```

> **No Docker?** The notebook falls back to **Chroma** (pure Python, no services)
> automatically — just run `uv add langchain-chroma` first.

### 5. Optional — Ollama (for the final "answer" stage)

Stages 1–6 are the RAG pipeline itself. The optional generation stage uses a small local
LLM via [Ollama](https://ollama.com):

```bash
ollama pull llama3.2:3b     # after installing Ollama
uv add langchain-ollama
```

If Ollama isn't present the notebook skips this stage cleanly — the reranked chunks are
already the RAG result.

## Setup

From the `rag_setup/` directory:

```bash
# 1. Install Python dependencies into an isolated .venv
uv sync

# 2. Launch Jupyter
uv run jupyter lab        # or: uv run jupyter notebook
```

Open [`notebooks/01_RAG_setup.ipynb`](notebooks/01_RAG_setup.ipynb), select this project's
`.venv` as the kernel, and run the cells top to bottom.

> **First run is slow (one-time):** it downloads the embedding model (~130 MB) and the
> layout model, and `hi_res` parsing of the full PDF takes a few minutes on CPU. Everything
> is cached afterward.

## Project layout

```
rag_setup/
├── data/                        # CIS Controls v8 PDF (sample document)
├── notebooks/
│   └── 01_RAG_setup.ipynb       # full pipeline walkthrough (parse → … → answer)
├── RAG_Pipeline.pptx            # teaching deck (conceptual companion to the notebook)
├── main.py                      # placeholder entry point
├── pyproject.toml               # dependencies + Python version
└── uv.lock                      # pinned dependency versions
```
