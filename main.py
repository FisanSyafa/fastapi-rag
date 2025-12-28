from fastapi import FastAPI

from services.embedding_service import FakeEmbeddingService
from services.document_store_factory import DocumentStoreFactory
from services.rag_workflow import RagWorkflow
from api.routes import RagRouter


def create_app() -> FastAPI:
    """Application factory that creates and configures the FastAPI app."""
    app = FastAPI(title="Learning RAG Demo")
    
    embedding_service = FakeEmbeddingService(vector_size=128)
    document_store, is_using_qdrant = DocumentStoreFactory.create(
        embedding_service=embedding_service
    )
    workflow = RagWorkflow(document_store=document_store)
    
    rag_router = RagRouter(
        document_store=document_store,
        workflow=workflow,
        is_using_qdrant=is_using_qdrant
    )
    
    app.include_router(rag_router.router)
    
    return app


app = create_app()
