from typing import Tuple

from services.embedding_service import EmbeddingService
from services.document_store import DocumentStore, InMemoryDocumentStore, QdrantDocumentStore


class DocumentStoreFactory:
    """Factory for creating document store instances."""
    
    @staticmethod
    def create(
        embedding_service: EmbeddingService,
        qdrant_host: str = "http://localhost:6333",
        collection_name: str = "demo_collection",
        vector_size: int = 128
    ) -> Tuple[DocumentStore, bool]:
        """
        Create a document store, preferring Qdrant if available.
        
        Returns:
            Tuple of (DocumentStore instance, is_using_qdrant flag)
        """
        try:
            store: DocumentStore = QdrantDocumentStore(
                embedding_service=embedding_service,
                host=qdrant_host,
                collection_name=collection_name,
                vector_size=vector_size
            )
            return store, True
        except Exception as e:
            print(f"⚠️  Qdrant not available. Falling back to in-memory list. Error: {e}")
            store = InMemoryDocumentStore(embedding_service=embedding_service)
            return store, False
