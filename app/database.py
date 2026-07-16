from pymongo import MongoClient
from datetime import datetime
import uuid

# 1. Connect to your local MongoDB
client = MongoClient("mongodb://localhost:27017/")

# 2. Create (or connect to) a database named "security_rag"
db = client["security_rag"]

# 3. Create (or connect to) a collection named "conversations"
chats_collection = db["conversations"]

def create_new_chat(title="New Conversation"):
    """Creates a new empty chat thread and returns its unique ID."""
    chat_id = str(uuid.uuid4())
    new_chat = {
        "chat_id": chat_id,
        "title": title,
        "created_at": datetime.utcnow(),
        "messages": []
    }
    chats_collection.insert_one(new_chat)
    return chat_id

def get_all_chats():
    """Fetches all chat threads to display in the React sidebar."""
    # We sort by created_at descending (newest first)
    chats = chats_collection.find({}, {"_id": 0, "chat_id": 1, "title": 1, "created_at": 1}).sort("created_at", -1)
    return list(chats)

def get_chat_history(chat_id: str):
    """Fetches the full message history for a specific chat."""
    chat = chats_collection.find_one({"chat_id": chat_id}, {"_id": 0})
    return chat

def save_message(chat_id: str, role: str, content: str, citations: list = None):
    """Appends a new user or assistant message to an existing chat."""
    message = {
        "role": role,
        "content": content,
        "timestamp": datetime.utcnow()
    }
    if citations:
        message["citations"] = citations

    chats_collection.update_one(
        {"chat_id": chat_id},
        {"$push": {"messages": message}}
    )

def update_chat_title(chat_id: str, title: str):
    """Renames a chat thread, e.g. auto-titling it from the first user message."""
    chats_collection.update_one(
        {"chat_id": chat_id},
        {"$set": {"title": title}}
    )

def delete_chat(chat_id: str):
    """Permanently removes a chat thread and all of its messages."""
    result = chats_collection.delete_one({"chat_id": chat_id})
    return result.deleted_count > 0

def save_feedback(chat_id: str, message_index: int, rating: str, reason: str = None, comment: str = None):
    """Updates a specific message in MongoDB with user feedback."""
    chats_collection.update_one(
        {"chat_id": chat_id},
        {
            "$set": {
                # We use the message_index to attach the feedback to the exact chat bubble
                f"messages.{message_index}.feedback": {
                    "rating": rating,
                    "reason": reason,
                    "comment": comment
                }
            }
        }
    )