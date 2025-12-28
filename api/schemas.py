from pydantic import BaseModel
from typing import List


class QuestionRequest(BaseModel):
    """Request model for asking questions."""
    question: str


class QuestionResponse(BaseModel):
    """Response model for question answers."""
    question: str
    answer: str
    context_used: List[str]
    latency_sec: float


class DocumentRequest(BaseModel):
    """Request model for adding documents."""
    text: str


class DocumentResponse(BaseModel):
    """Response model for document addition."""
    id: int
    status: str


class StatusResponse(BaseModel):
    """Response model for system status."""
    qdrant_ready: bool
    in_memory_docs_count: int
    graph_ready: bool
