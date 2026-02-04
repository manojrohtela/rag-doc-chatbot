"""
RAG API Routes
"""
from fastapi import APIRouter, HTTPException
from app.schemas.models import IngestRequest, AskRequest, AskResponse
from app.services.rag import RAGService

api_router = APIRouter()
rag_service = RAGService()


@api_router.post("/ingest")
async def ingest_document(request: IngestRequest):
    """Ingest a document for RAG"""
    try:
        if request.text:
            rag_service.ingest_text(request.text)
        elif request.file_path:
            rag_service.ingest_file(request.file_path)
        else:
            raise HTTPException(status_code=400, detail="Either 'text' or 'file_path' must be provided")
        
        return {"status": "success", "message": "Document ingested successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Ask a question using RAG"""
    try:
        result = rag_service.query(request.question, top_k=request.top_k)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
