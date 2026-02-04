"""
Vector Store Service
"""
import numpy as np
from typing import List, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity


class VectorStore:
    """Simple vector store using in-memory storage with cosine similarity"""
    
    def __init__(self):
        self.vectors = []
        self.chunks = []
        self.chunk_ids = []
    
    def add_vectors(self, vectors: List[List[float]], chunks: List[str]):
        """
        Add vectors and their corresponding chunks
        
        Args:
            vectors: List of embedding vectors
            chunks: List of text chunks
        """
        start_id = len(self.chunk_ids)
        
        for i, (vector, chunk) in enumerate(zip(vectors, chunks)):
            chunk_id = f"chunk_{start_id + i}"
            self.vectors.append(vector)
            self.chunks.append(chunk)
            self.chunk_ids.append(chunk_id)
    
    def search(self, query_vector: List[float], top_k: int = 3) -> List[Tuple[str, str, float]]:
        """
        Search for similar vectors
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of (chunk_id, chunk_text, score) tuples
        """
        if not self.vectors:
            return []
        
        # Convert to numpy arrays
        query_array = np.array(query_vector).reshape(1, -1)
        vectors_array = np.array(self.vectors)
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_array, vectors_array)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk_id = self.chunk_ids[idx]
            chunk_text = self.chunks[idx]
            score = float(similarities[idx])
            results.append((chunk_id, chunk_text, score))
        
        return results
    
    def clear(self):
        """Clear all stored vectors"""
        self.vectors = []
        self.chunks = []
        self.chunk_ids = []
    
    def size(self) -> int:
        """Get number of stored vectors"""
        return len(self.vectors)
