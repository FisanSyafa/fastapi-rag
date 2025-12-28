from typing import Dict, Any, List

from langgraph.graph import StateGraph, END

from services.document_store import DocumentStore


class RagWorkflow:
    """RAG workflow that retrieves context and generates answers."""
    
    def __init__(self, document_store: DocumentStore):
        self._document_store = document_store
        self._chain = self._build_graph()
    
    def _build_graph(self) -> Any:
        """Build the LangGraph workflow."""
        workflow = StateGraph(dict)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("answer", self._answer)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "answer")
        workflow.add_edge("answer", END)
        return workflow.compile()
    
    def _retrieve(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieve relevant documents for the question."""
        query = state["question"]
        results = self._document_store.search(query, limit=2)
        state["context"] = results
        return state
    
    def _answer(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Generate answer based on retrieved context."""
        context = state.get("context", [])
        
        if context:
            answer = f"I found this: '{context[0][:100]}...'"
        else:
            answer = "Sorry, I don't know."
        
        state["answer"] = answer
        return state
    
    def invoke(self, question: str) -> Dict[str, Any]:
        """Execute the RAG workflow for a question."""
        return self._chain.invoke({"question": question})
    
    @property
    def is_ready(self) -> bool:
        """Check if workflow is properly initialized."""
        return self._chain is not None
