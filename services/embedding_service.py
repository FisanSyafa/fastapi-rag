import random
from abc import ABC, abstractmethod
from typing import List


class EmbeddingService(ABC):
    """Abstract base class for embedding services."""
    
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding vector for given text."""
        pass


class FakeEmbeddingService(EmbeddingService):
    """Fake embedding service for demo purposes.
    
    Generates deterministic pseudo-random vectors based on input text hash.
    """
    
    def __init__(self, vector_size: int = 128):
        self.vector_size = vector_size
    
    def embed(self, text: str) -> List[float]:
        """Generate a deterministic fake embedding vector."""
        random.seed(abs(hash(text)) % 10000)
        return [random.random() for _ in range(self.vector_size)]
