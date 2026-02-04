"""
Embedding Service Interface
"""
import hashlib
import numpy as np
from typing import List
from abc import ABC, abstractmethod


class EmbeddingInterface(ABC):
    """Abstract interface for embedding models"""
    
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        pass


class HashEmbedding(EmbeddingInterface):
    """
    Hash-based embedding (fallback when no API key available)
    Creates deterministic embeddings using hash functions
    """
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
    
    def embed(self, text: str) -> List[float]:
        """Generate hash-based embedding"""
        # Use multiple hash functions to create a vector
        embedding = []
        for i in range(self.dimension):
            hash_input = f"{text}_{i}".encode('utf-8')
            hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
            # Normalize to [-1, 1]
            normalized = (hash_value % 20000) / 10000.0 - 1.0
            embedding.append(normalized)
        
        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = [e / norm for e in embedding]
        
        return embedding
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for batch"""
        return [self.embed(text) for text in texts]
    
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        return self.dimension


def get_embedding_service(model_name: str = "hash", dimension: int = 384) -> EmbeddingInterface:
    """
    Factory function to get embedding service
    
    Args:
        model_name: Name of the embedding model
        dimension: Embedding dimension
        
    Returns:
        EmbeddingInterface instance
    """
    if model_name == "hash":
        return HashEmbedding(dimension=dimension)
    else:
        raise ValueError(f"Unknown embedding model: {model_name}")
