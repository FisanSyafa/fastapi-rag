from abc import ABC, abstractmethod
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

from services.embedding_service import EmbeddingService


class DocumentStore(ABC):
    """Abstract base class for document storage."""
    
    @abstractmethod
    def add(self, text: str) -> int:
        """Add document and return its ID."""
        pass
    
    @abstractmethod
    def search(self, query: str, limit: int = 2) -> List[str]:
        """Search for relevant documents."""
        pass
    
    @abstractmethod
    def count(self) -> int:
        """Return number of documents stored."""
        pass


class InMemoryDocumentStore(DocumentStore):
    """Simple in-memory document storage with basic text matching."""
    
    def __init__(self, embedding_service: EmbeddingService):
        self._documents: List[str] = []
        self._embedding_service = embedding_service
    
    def add(self, text: str) -> int:
        doc_id = len(self._documents)
        self._documents.append(text)
        return doc_id
    
    def search(self, query: str, limit: int = 2) -> List[str]:
        results = []
        query_lower = query.lower()
        
        for doc in self._documents:
            if query_lower in doc.lower():
                results.append(doc)
                if len(results) >= limit:
                    break
        
        if not results and self._documents:
            results = [self._documents[0]]
        
        return results
    
    def count(self) -> int:
        return len(self._documents)


class QdrantDocumentStore(DocumentStore):
    """Qdrant-based document storage with vector similarity search."""
    
    def __init__(
        self, 
        embedding_service: EmbeddingService,
        host: str = "http://localhost:6333",
        collection_name: str = "demo_collection",
        vector_size: int = 128
    ):
        self._embedding_service = embedding_service
        self._collection_name = collection_name
        self._doc_count = 0
        
        self._client = QdrantClient(host)
        self._client.recreate_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )
    
    def add(self, text: str) -> int:
        doc_id = self._doc_count
        embedding = self._embedding_service.embed(text)
        
        self._client.upsert(
            collection_name=self._collection_name,
            points=[PointStruct(id=doc_id, vector=embedding, payload={"text": text})]
        )
        
        self._doc_count += 1
        return doc_id
    
    def search(self, query: str, limit: int = 2) -> List[str]:
        embedding = self._embedding_service.embed(query)
        
        try:
            hits = self._client.search(
                collection_name=self._collection_name,
                query_vector=embedding,
                limit=limit
            )
        except AttributeError:
            try:
                res = self._client.search_points(
                    collection_name=self._collection_name,
                    vector=embedding,
                    limit=limit
                )
                hits = res.result
            except AttributeError:
                res = self._client.query_points(
                    collection_name=self._collection_name,
                    query=embedding,
                    limit=limit
                )
                hits = res.points

        return [hit.payload["text"] for hit in hits]
    
    def count(self) -> int:
        return self._doc_count