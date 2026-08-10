# MedGuide AI - System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          USER INTERFACE LAYER                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              Streamlit Frontend (Port 8501)                  │   │
│  │                                                              │   │
│  │  • Modern UI with custom CSS                                │   │
│  │  • Real-time backend status monitoring                      │   │
│  │  • Conversation history (last 5 turns)                      │   │
│  │  • Source document viewer with relevance scores             │   │
│  │  • Confidence indicator badges (High/Medium/Low)            │   │
│  │  • Emergency alert system with red flags                    │   │
│  │  • Quick example queries                                    │   │
│  │  • Knowledge base statistics dashboard                      │   │
│  └────────────────────┬────────────────────────────────────────┘   │
│                       │                                              │
│                       │ HTTP/REST API                                │
│                       ▼                                              │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        API & ROUTING LAYER                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │               FastAPI Backend (Port 8000)                    │   │
│  │                                                              │   │
│  │  Endpoints:                                                  │   │
│  │  • POST /api/qa/ask        - Ask questions                  │   │
│  │  • GET  /api/qa/health     - Health check + stats           │   │
│  │  • GET  /api/qa/stats      - Knowledge base statistics      │   │
│  │  • GET  /docs              - Interactive API docs           │   │
│  │                                                              │   │
│  │  Features:                                                   │   │
│  │  • Pydantic request/response validation                     │   │
│  │  • Comprehensive error handling                             │   │
│  │  • Structured logging                                       │   │
│  │  • CORS configuration                                       │   │
│  └────────────────────┬────────────────────────────────────────┘   │
│                       │                                              │
└───────────────────────┼──────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       AGENTIC AI LAYER                               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    Medical Agent                             │   │
│  │              (Agentic AI Orchestrator)                       │   │
│  │                                                              │   │
│  │  Capabilities:                                               │   │
│  │  1. Safety Check                                            │   │
│  │     └─ Emergency keyword detection                          │   │
│  │                                                              │   │
│  │  2. Query Processing                                        │   │
│  │     ├─ Query decomposition (complex → simple)               │   │
│  │     └─ Sub-query generation                                 │   │
│  │                                                              │   │
│  │  3. Information Retrieval                                   │   │
│  │     ├─ Calls Vector Store Service                           │   │
│  │     ├─ Retrieves relevant documents                         │   │
│  │     └─ De-duplicates and ranks results                      │   │
│  │                                                              │   │
│  │  4. Context Building                                        │   │
│  │     ├─ Formats retrieved documents                          │   │
│  │     ├─ Adds conversation history                            │   │
│  │     └─ Creates structured prompt                            │   │
│  │                                                              │   │
│  │  5. Answer Generation                                       │   │
│  │     ├─ Calls Gemini LLM                                     │   │
│  │     ├─ Generates comprehensive answer                       │   │
│  │     └─ Calculates confidence score                          │   │
│  │                                                              │   │
│  │  6. Response Assembly                                       │   │
│  │     ├─ Adds source attribution                              │   │
│  │     ├─ Includes confidence level                            │   │
│  │     └─ Attaches metadata                                    │   │
│  └────┬──────────────────┬──────────────────────┬──────────────┘   │
│       │                  │                      │                   │
└───────┼──────────────────┼──────────────────────┼───────────────────┘
        │                  │                      │
        ▼                  ▼                      ▼
┌─────────────┐  ┌─────────────────┐  ┌─────────────────────┐
│  Vector     │  │  Embedding      │  │  Document           │
│  Store      │  │  Service        │  │  Processor          │
└─────────────┘  └─────────────────┘  └─────────────────────┘
```

## Service Layer Details

### 1. Vector Store Service
```
┌─────────────────────────────────────────────────────────────┐
│                    Vector Store Service                      │
│                      (ChromaDB Backend)                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Core Operations:                                           │
│  • get_or_create_collection()  - Initialize DB              │
│  • add_documents()             - Store embeddings           │
│  • retrieve()                  - Semantic search            │
│  • retrieve_with_reranking()   - Advanced retrieval         │
│  • get_collection_stats()      - Statistics                 │
│                                                              │
│  Retrieval Strategy:                                        │
│  1. Query Embedding                                         │
│     └─ Convert query to 768-dim vector                      │
│                                                              │
│  2. Vector Search                                           │
│     ├─ L2 distance calculation                              │
│     ├─ Filter by metadata (optional)                        │
│     └─ Retrieve initial top-K results                       │
│                                                              │
│  3. Re-ranking (optional)                                   │
│     ├─ Boost medication name matches                        │
│     ├─ Boost relevant sections                              │
│     └─ Apply combined scoring                               │
│                                                              │
│  4. Filtering                                               │
│     ├─ Apply similarity threshold                           │
│     └─ Return final top-K                                   │
│                                                              │
│  Storage:                                                    │
│  • Persistent local storage                                 │
│  • Location: data/chroma_db/                                │
│  • Format: SQLite + vector indices                          │
└─────────────────────────────────────────────────────────────┘
```

### 2. Embedding Service
```
┌─────────────────────────────────────────────────────────────┐
│                    Embedding Service                         │
│               (Google Gemini Embeddings)                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Features:                                                   │
│  • Batch processing (up to 100 texts)                       │
│  • In-memory caching                                        │
│  • Retry logic with exponential backoff                     │
│  • Rate limiting between batches                            │
│  • Progress tracking                                        │
│  • Cosine similarity computation                            │
│                                                              │
│  Model: text-embedding-004                                  │
│  Dimension: 768                                             │
│  Max batch size: 100                                        │
│                                                              │
│  Caching Strategy:                                          │
│  • Cache key: Text content (exact match)                    │
│  • Storage: Python dictionary (in-memory)                   │
│  • Persistence: Session-based                               │
│  • Benefit: Avoids redundant API calls                      │
│                                                              │
│  Error Handling:                                            │
│  • Max retries: 3 (configurable)                            │
│  • Backoff: Exponential (2^n seconds)                       │
│  • Fallback: Raise exception with details                   │
└─────────────────────────────────────────────────────────────┘
```

### 3. Document Processor
```
┌─────────────────────────────────────────────────────────────┐
│                   Document Processor                         │
│            (Intelligent Text Processing)                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Pipeline:                                                   │
│                                                              │
│  1. Document Loading                                        │
│     ├─ Read .txt files from data/sources/                   │
│     ├─ Extract medication name from filename                │
│     └─ Create MedicalDocument objects                       │
│                                                              │
│  2. Text Cleaning                                           │
│     ├─ Normalize whitespace                                 │
│     ├─ Preserve medical terms (mg/kg, etc.)                 │
│     ├─ Remove excessive special characters                  │
│     └─ Expand abbreviations                                 │
│                                                              │
│  3. Section Detection                                       │
│     ├─ Identify: Side Effects                               │
│     ├─ Identify: Warnings & Precautions                     │
│     ├─ Identify: Dosage & Administration                    │
│     ├─ Identify: Drug Interactions                          │
│     └─ Identify: Other standard sections                    │
│                                                              │
│  4. Intelligent Chunking                                    │
│     ├─ RecursiveCharacterTextSplitter                       │
│     ├─ Separators: ["\n\n", "\n", ". ", ", ", " "]        │
│     ├─ Chunk size: 1000 characters                          │
│     ├─ Overlap: 200 characters                              │
│     └─ Section-aware splitting                              │
│                                                              │
│  5. Metadata Enrichment                                     │
│     ├─ Source file                                          │
│     ├─ Medication name                                      │
│     ├─ Section type                                         │
│     ├─ Chunk index                                          │
│     └─ Document type                                        │
│                                                              │
│  Output: List of chunks with rich metadata                  │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow: User Question → Answer

```
1. User submits question via Streamlit UI
   │
   ▼
2. FastAPI receives POST /api/qa/ask
   │
   ├─ Validate request (Pydantic)
   └─ Log request
   │
   ▼
3. Medical Agent processes question
   │
   ├─ 3.1 Safety Check
   │   ├─ Scan for emergency keywords
   │   └─ Return emergency response if detected
   │
   ├─ 3.2 Query Decomposition (optional)
   │   ├─ Analyze question complexity
   │   ├─ Generate sub-queries if needed
   │   └─ Store sub-queries
   │
   ├─ 3.3 Information Retrieval
   │   ├─ For each (sub)query:
   │   │   ├─ Embed query (768-dim vector)
   │   │   ├─ Search vector store
   │   │   └─ Get top-K documents
   │   ├─ De-duplicate results
   │   └─ Re-rank by relevance
   │
   ├─ 3.4 Context Assembly
   │   ├─ Format retrieved documents
   │   ├─ Add source citations
   │   ├─ Include conversation history
   │   └─ Build structured prompt
   │
   ├─ 3.5 Answer Generation
   │   ├─ Send prompt to Gemini LLM
   │   ├─ Receive generated answer
   │   └─ Calculate confidence score
   │
   └─ 3.6 Response Assembly
       ├─ Structure response JSON
       ├─ Add sources with metadata
       ├─ Include confidence level
       └─ Add timestamps
   │
   ▼
4. FastAPI returns response
   │
   ├─ Log response
   └─ Send JSON to frontend
   │
   ▼
5. Streamlit displays result
   │
   ├─ Show answer with formatting
   ├─ Display confidence badge
   ├─ Show source documents
   └─ Add to conversation history
```

## Configuration Management

```
┌─────────────────────────────────────────────────────────────┐
│                  Configuration System                        │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Source: .env file + backend/app/config.py                  │
│                                                              │
│  Key Settings:                                              │
│                                                              │
│  API Configuration:                                         │
│  • GEMINI_API_KEY          - Required                       │
│  • LLM_MODEL               - Gemini 2.0 Flash               │
│  • EMBEDDING_MODEL         - text-embedding-004             │
│  • LLM_TEMPERATURE         - 0.1 (accuracy)                 │
│  • LLM_MAX_TOKENS          - 2048                           │
│                                                              │
│  Document Processing:                                       │
│  • CHUNK_SIZE              - 1000 characters                │
│  • CHUNK_OVERLAP           - 200 characters                 │
│  • SOURCE_DIR              - data/sources/                  │
│                                                              │
│  Retrieval:                                                 │
│  • RETRIEVAL_TOP_K         - 5 documents                    │
│  • SIMILARITY_THRESHOLD    - 0.7 (70%)                      │
│  • EMBEDDING_BATCH_SIZE    - 100 texts                      │
│                                                              │
│  Vector Store:                                              │
│  • CHROMA_DIR              - data/chroma_db/                │
│  • COLLECTION_NAME         - medguide_docs                  │
│                                                              │
│  Server:                                                    │
│  • API_HOST                - 0.0.0.0                        │
│  • API_PORT                - 8000                           │
│  • API_RELOAD              - True (dev only)                │
│                                                              │
│  Safety:                                                    │
│  • ENABLE_SAFETY_CHECK     - True                           │
│  • RED_FLAG_KEYWORDS       - [...emergency terms...]        │
└─────────────────────────────────────────────────────────────┘
```

---

**Legend:**
- → : Data flow
- ├─ : Process branch
- └─ : Process end/result
- ▼ : Sequential flow
