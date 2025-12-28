# Refactoring Notes

## Design Decisions

I separated the code into several modules with clear responsibilities:

1. **services/embedding_service.py** - Abstract base class `EmbeddingService` with `FakeEmbeddingService` implementation. This allows easy switching to a real embedding model (OpenAI, HuggingFace, etc.) without changing other code.

2. **services/document_store.py** - Abstract base class `DocumentStore` with two implementations: `InMemoryDocumentStore` and `QdrantDocumentStore`. Both follow the same interface so they can be swapped without changing the business logic.

3. **services/document_store_factory.py** - Factory pattern to create the appropriate document store based on Qdrant availability.

4. **services/rag_workflow.py** - Encapsulates LangGraph workflow. Accepts `DocumentStore` for dependency injection, instead of accessing global state.

5. **api/schemas.py** - Pydantic models for request/response, separated from logic.

6. **api/routes.py** - `RagRouter` class that handles HTTP endpoints with dependencies injected through the constructor.

7. **main.py** - Application factory pattern (`create_app()`) that chains all components.

## Considered Trade-offs

I chose not to use a dependency injection framework (such as FastAPI's `Depends` with global instances) because for this scale of application, constructor injection is sufficient and more explicit. The trade-off is that the setup in `main.py` is a bit more verbose, but the advantage is that the dependencies are very clear and easy to mock for testing.

## Improved Maintainability

1. **Testability** - Each class can be tested in isolation with mock dependencies. Example: `RagWorkflow` can be tested with a mock `DocumentStore`.

2. **Extensibility** - Adding a new embedding service or a new document store only requires implementing an abstract class, without changing existing code.

3. **Readability** - Each file has a single, clear responsibility. New developers can quickly understand the structure.

4. **No Global State** - All state is encapsulated in class instances, eliminating unexpected side effects.