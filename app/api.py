from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from fastapi.responses import StreamingResponse

# 1. Import our new database file
import database 
from generation import stream_answer 

app = FastAPI(title="Security RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Update the request model so React can tell us WHICH chat thread we are in
class ChatRequest(BaseModel):
    query: str
    chat_id: str

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Backend is alive"}

# --- NEW MONGODB ENDPOINTS FOR SIDEBAR ---

@app.get("/chats")
def get_chats():
    """Returns all chat threads for the React sidebar."""
    return database.get_all_chats()

@app.post("/chats")
def create_chat(title: dict):
    """Creates a new empty chat and returns the ID."""
    chat_title = title.get("title", "New Conversation")
    chat_id = database.create_new_chat(chat_title)
    return {"chat_id": chat_id}

@app.get("/chats/{chat_id}")
def get_chat(chat_id: str):
    """Returns the full message history of a specific chat."""
    return database.get_chat_history(chat_id)

# --- NEW: RENAME/AUTO-TITLE ENDPOINT ---

class ChatTitleUpdate(BaseModel):
    title: str

@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, payload: ChatTitleUpdate):
    """Renames a chat thread. Used to auto-title new chats from the first message."""
    database.update_chat_title(chat_id, payload.title)
    return {"status": "Chat renamed successfully!"}

@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str):
    """Permanently deletes a chat thread and its messages."""
    deleted = database.delete_chat(chat_id)
    if not deleted:
        return {"status": "Chat not found", "deleted": False}
    return {"status": "Chat deleted successfully!", "deleted": True}

# --- UPDATED CHAT ENDPOINT ---

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    # 3. Save the user's question to MongoDB immediately
    database.save_message(request.chat_id, "user", request.query)
    
    # 4. Pass request.chat_id to the generator so it can save the AI's response later
    return StreamingResponse(
        stream_answer(request.query, request.chat_id), 
        media_type="text/event-stream"
    )

# --- NEW FEEDBACK ENDPOINT ---

class FeedbackPayload(BaseModel):
    chat_id: str
    message_index: int
    rating: str  # "up" or "down"
    reason: Optional[str] = None
    comment: Optional[str] = None

@app.post("/feedback")
def submit_feedback(payload: FeedbackPayload):
    """Receives HITL feedback from React and saves it to MongoDB."""
    database.save_feedback(
        chat_id=payload.chat_id,
        message_index=payload.message_index,
        rating=payload.rating,
        reason=payload.reason,
        comment=payload.comment
    )
    return {"status": "Feedback saved successfully!"}