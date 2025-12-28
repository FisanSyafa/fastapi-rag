import time

from fastapi import APIRouter, HTTPException

from api.schemas import (
    QuestionRequest, QuestionResponse,
    DocumentRequest, DocumentResponse,
    StatusResponse
)
from services.document_store import DocumentStore
from services.rag_workflow import RagWorkflow


class RagRouter:
    """Router class that handles RAG API endpoints."""
    
    def __init__(
        self, 
        document_store: DocumentStore, 
        workflow: RagWorkflow,
        is_using_qdrant: bool
    ):
        self._document_store = document_store
        self._workflow = workflow
        self._is_using_qdrant = is_using_qdrant
        self.router = APIRouter()
        self._register_routes()
    
    def _register_routes(self):
        """Register all API routes."""
        self.router.post("/ask", response_model=QuestionResponse)(self.ask_question)
        self.router.post("/add", response_model=DocumentResponse)(self.add_document)
        self.router.get("/status", response_model=StatusResponse)(self.get_status)
    
    async def ask_question(self, req: QuestionRequest) -> QuestionResponse:
        """Process a question through the RAG workflow."""
        start = time.time()
        try:
            result = self._workflow.invoke(req.question)
            return QuestionResponse(
                question=req.question,
                answer=result["answer"],
                context_used=result.get("context", []),
                latency_sec=round(time.time() - start, 3)
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    async def add_document(self, req: DocumentRequest) -> DocumentResponse:
        """Add a new document to the store."""
        try:
            doc_id = self._document_store.add(req.text)
            return DocumentResponse(id=doc_id, status="added")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_status(self) -> StatusResponse:
        """Get system status."""
        return StatusResponse(
            qdrant_ready=self._is_using_qdrant,
            in_memory_docs_count=self._document_store.count(),
            graph_ready=self._workflow.is_ready
        )
