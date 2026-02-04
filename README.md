# RAG Document Chatbot

RAG chatbot for PDFs and documents using embeddings, vector store, and FastAPI APIs. Implements chunking, embedding, retrieval, and grounded answer generation.

## Features

- Document ingestion via text or file path
- Recursive text chunking with overlap
- Pluggable embedding interface (with hash-based fallback)
- Vector store using FAISS (with cosine similarity fallback)
- Top-K retrieval
- Grounded answer generation with source citations
- FastAPI REST API

## Architecture

```mermaid
graph TD
    A[Document Input] --> B[Text Chunking]
    B --> C[Embedding Generation]
    C --> D[Vector Store]
    E[User Query] --> F[Query Embedding]
    F --> G[Similarity Search]
    D --> G
    G --> H[Top-K Retrieval]
    H --> I[Prompt Template]
    I --> J[Answer Generation]
    J --> K[Response with Sources]
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### Ingest Document

```bash
curl -X POST "http://localhost:8000/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your document text here..."
  }'
```

Or with file path:

```bash
curl -X POST "http://localhost:8000/v1/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "file_path": "sample_docs/document1.txt"
  }'
```

### Ask Question

```bash
curl -X POST "http://localhost:8000/v1/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the document?"
  }'
```

Response:

```json
{
  "answer": "The main topic is...",
  "sources": [
    {
      "chunk_id": "chunk_1",
      "text": "Relevant text snippet...",
      "score": 0.85
    }
  ]
}
```

## Configuration

Create a `.env` file:

```env
EMBEDDING_MODEL=hash  # Options: hash, openai (requires API key)
EMBEDDING_DIMENSION=384
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=3
```

## Project Structure

```
app/
├── main.py              # FastAPI app
├── api/
│   └── v1/
│       └── routes.py    # API endpoints
├── services/
│   ├── chunking.py      # Text chunking logic
│   ├── embedding.py     # Embedding interface
│   ├── vector_store.py  # Vector store operations
│   └── rag.py           # RAG pipeline
└── schemas/
    └── models.py         # Pydantic models
sample_docs/              # Sample documents
```

## License

MIT License
