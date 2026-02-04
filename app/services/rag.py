"""
RAG Service - Main RAG Pipeline
"""
from typing import List
from app.services.chunking import ChunkingService
from app.services.embedding import get_embedding_service
from app.services.vector_store import VectorStore
from app.schemas.models import AskResponse, Source


class RAGService:
    """RAG Service implementing the full pipeline"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunking_service = ChunkingService(chunk_size, chunk_overlap)
        self.embedding_service = get_embedding_service("hash", dimension=384)
        self.vector_store = VectorStore()
    
    def ingest_text(self, text: str):
        """Ingest text document"""
        # Chunk the text
        chunks = self.chunking_service.chunk_text(text)
        
        if not chunks:
            return
        
        # Generate embeddings
        embeddings = self.embedding_service.embed_batch(chunks)
        
        # Store in vector store
        self.vector_store.add_vectors(embeddings, chunks)
    
    def ingest_file(self, file_path: str):
        """Ingest document from file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            self.ingest_text(text)
        except Exception as e:
            raise ValueError(f"Error reading file: {str(e)}")
    
    def query(self, question: str, top_k: int = 3) -> AskResponse:
        """
        Query the RAG system
        
        Args:
            question: User question
            top_k: Number of relevant chunks to retrieve
            
        Returns:
            AskResponse with answer and sources
        """
        if self.vector_store.size() == 0:
            return AskResponse(
                answer="No documents have been ingested yet.",
                sources=[]
            )
        
        # Generate query embedding
        query_embedding = self.embedding_service.embed(question)
        
        # Search for relevant chunks
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        if not results:
            return AskResponse(
                answer="No relevant information found.",
                sources=[]
            )
        
        # Build answer from retrieved chunks
        sources = []
        context_parts = []
        
        for chunk_id, chunk_text, score in results:
            sources.append(Source(
                chunk_id=chunk_id,
                text=chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text,
                score=score
            ))
            context_parts.append(chunk_text)
        
        # Simple answer generation (can be enhanced with LLM)
        context = "\n\n".join(context_parts)
        answer = self._generate_answer(question, context)
        
        return AskResponse(
            answer=answer,
            sources=sources
        )
    
    def _generate_answer(self, question: str, context: str) -> str:
        """
        Generate answer from question and context
        Simple template-based approach (can be replaced with LLM)
        """
        # Simple template-based answer
        answer = f"Based on the provided context:\n\n{context[:500]}"
        
        if len(context) > 500:
            answer += "\n\n[Answer truncated. See sources for full context.]"
        
        return answer
