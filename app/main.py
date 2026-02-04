"""
RAG Document Chatbot - Main Application
"""
from fastapi import FastAPI
from app.api.v1.routes import api_router

app = FastAPI(
    title="RAG Document Chatbot",
    version="1.0.0",
    description="RAG chatbot for PDFs and documents using embeddings and vector store"
)

app.include_router(api_router, prefix="/v1")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}
