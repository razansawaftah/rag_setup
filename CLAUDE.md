# Security RAG Assistant - AI Instructions

## Project Overview
This project is a full-stack Retrieval-Augmented Generation (RAG) system for querying security protocols.

## Tech Stack
*   **Frontend:** React, Vite, Tailwind CSS, shadcn/ui, lucide-react.
*   **Backend:** Python, FastAPI, Uvicorn.
*   **AI/RAG Pipeline:** LangChain, Hugging Face (`transformers`, `sentence-transformers`), Chroma (Vector DB), Qwen2.5 LLM.

## Coding Rules & Guidelines
1. **Frontend:** 
   - State is managed centrally in `App.jsx`.
   - Never remove Tailwind classes or shadcn/ui structures when modifying components.
   - Always assume the backend is running on `http://localhost:8000`.
2. **Backend:**
   - Any new dependencies must be documented. If you suggest a new pip package, remind the user to update `requirements.txt`.
   - Ensure CORS middleware is always maintained in `api.py` to allow `http://localhost:5173`.
3. **General:**
   - Write clean, descriptive commit messages.
   - Keep answers concise and strictly related to this specific tech stack.