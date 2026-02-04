"""
Pydantic Models for API
"""
from pydantic import BaseModel
from typing import Optional, List


class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    text: Optional[str] = None
    file_path: Optional[str] = None


class AskRequest(BaseModel):
    """Request model for asking questions"""
    question: str
    top_k: int = 3


class Source(BaseModel):
    """Source chunk information"""
    chunk_id: str
    text: str
    score: float


class AskResponse(BaseModel):
    """Response model for questions"""
    answer: str
    sources: List[Source]
