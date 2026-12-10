
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from src.retrieval.semantic_search import semantic_search
from src.generation.answer_generator import generate_answer

from src.generation.conversation import ConversationManager
from uuid import uuid4


app = FastAPI(
    title="AgriChain Intelligence API",
    description="A domain-specific RAG framework for food supply chain knowledge management.",
    version="1.0.0"
)


# Request Model - MUST come before /ask

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3)
    config: Literal["config_A", "config_B"] = "config_B"
    top_k: int = Field(default=3, ge=1, le=10)
    

    # ==========================================
    # Conversation Session Storage
    # ==========================================

sessions = {}


@app.get("/")
def home():
    return {
        "message": "Welcome to AgriChain Intelligence API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    try:
        retrieved_results = semantic_search(
            query=request.question,
            config=request.config,
            top_k=request.top_k
        )

        if not retrieved_results:
            return {
                "question": request.question,
                "answer": "I could not find sufficient information.",
                "sources": []
            }

        answer = generate_answer(
            query=request.question,
            retrieved_results=retrieved_results
        )

        sources = []
        seen_sources = set()

        for result in retrieved_results:
            metadata = result.get("metadata", {})

            source = metadata.get("source", "Unknown")
            page = metadata.get("page", "Unknown")

            if (source, page) not in seen_sources:
                sources.append({
                    "document": source,
                    "page": page
                })
                seen_sources.add((source, page))

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==========================================
# Conversational RAG Endpoint
# ==========================================

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3)
    session_id: str = None


@app.post("/chat")
def chat_endpoint(request: ChatRequest):

    try:
        # Create a new session if needed
        session_id = request.session_id

        if not session_id or session_id not in sessions:
            session_id = str(uuid4())

            sessions[session_id] = ConversationManager(
                config="config_B",
                top_k=3
            )

        # Get conversation manager
        conversation = sessions[session_id]

        # Process the question
        answer = conversation.chat(request.question)

        return {
            "session_id": session_id,
            "question": request.question,
            "answer": answer,
            "history": conversation.get_history()
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# Clear Conversation Endpoint
# ==========================================

@app.delete("/chat/{session_id}")
def clear_chat(session_id: str):

    if session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail="Conversation session not found"
        )

    sessions[session_id].clear_history()

    del sessions[session_id]

    return {
        "message": "Conversation cleared successfully",
        "session_id": session_id
    }
