# MedGuide AI - Advanced Medical Information Assistant

An intelligent, agentic AI system for answering questions about medication side effects, drug interactions, and patient safety. Built with advanced RAG (Retrieval Augmented Generation) architecture, vector embeddings, and Google's Gemini AI.

## Key Features

### Advanced AI Agent
- **Agentic Reasoning**: Multi-step query decomposition for complex questions
- **Context-Aware**: Maintains conversation history for follow-up questions
- **Safety-First**: Automatic detection of emergency medical situations
- **Source Attribution**: Provides citations and confidence levels

### Intelligent Document Processing
- **Smart Chunking**: Semantic text splitting with overlap for better context
- **Metadata Extraction**: Automatic extraction of medication names and sections
- **Text Cleaning**: Medical text preprocessing and normalization
- **Section Detection**: Identifies side effects, warnings, dosage, etc.

### Advanced Retrieval System
- **Vector Search**: Semantic search using Google Gemini embeddings (768-dim)
- **Hybrid Retrieval**: Combines similarity search with metadata filtering
- **Re-ranking**: Boosts relevance based on multiple factors
- **Batch Processing**: Efficient embedding generation with retry logic

### Modern User Interface
- **Interactive UI**: Clean Streamlit interface with conversation history
- **Real-time Status**: Backend health monitoring and statistics
- **Source Display**: View retrieved documents and relevance scores
- **Confidence Indicators**: Visual confidence level badges
- **Emergency Alerts**: Prominent warnings for critical situations

## Architecture

```
┌─────────────────┐
│  Streamlit UI   │
│   (Frontend)    │
└────────┬────────┘
         │ HTTP/REST
         ▼
┌─────────────────┐
│   FastAPI       │
│  (Backend API)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│ Medical Agent   │◄────►│ Vector Store     │
│ (Agentic AI)    │      │ (ChromaDB)       │
└────────┬────────┘      └──────────────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│ Gemini LLM      │      │ Gemini Embeddings│
│ (2.0 Flash)     │      │ (text-embed-004) │
└─────────────────┘      └──────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10 or higher
- Google Gemini API key ([Get it here](https://aistudio.google.com/app/apikey))
- Git

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd medguide-ai
```

2. **Create and activate virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r backend/requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

5. **Prepare medical documents**
```bash
# Add your medical documents (.txt files) to data/sources/
# Sample documents are already included
```

6. **Ingest documents and create embeddings**
```bash
python scripts/ingest_data.py --reset
```

This will:
- Load all documents from `data/sources/`
- Clean and chunk the text intelligently
- Generate embeddings using Gemini
- Store in ChromaDB vector database

7. **Start the backend server**
```bash
cd backend
python -m uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`
- API Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

8. **Start the frontend (in a new terminal)**
```bash
streamlit run frontend/streamlit_app.py
```

The UI will open in your browser at `http://localhost:8501`

##  Testing

### Test the Agent
```bash
python scripts/test_agent.py
```

This runs a comprehensive test suite with various question types.

### Test Individual Components
```python
# Test embedding service
from app.services.embedding_service import get_embedding_service
service = get_embedding_service()
embedding = service.embed_text("What are the side effects of aspirin?")
print(f"Embedding dimension: {len(embedding)}")

# Test vector store
from app.services.vector_store import get_vector_store
store = get_vector_store()
results = store.retrieve("ibuprofen side effects", top_k=3)
print(f"Retrieved {len(results)} documents")
```

## Configuration

Edit `.env` file or `backend/app/config.py` for advanced configuration:

### Embedding Configuration
- `EMBEDDING_MODEL`: Gemini embedding model (default: `models/text-embedding-004`)
- `EMBEDDING_BATCH_SIZE`: Batch size for embeddings (default: 100)

### LLM Configuration
- `LLM_MODEL`: Gemini model for answers (default: `models/gemini-2.0-flash-exp`)
- `LLM_TEMPERATURE`: Response creativity (default: 0.1 for medical accuracy)
- `LLM_MAX_TOKENS`: Maximum response length (default: 2048)

### Document Processing
- `CHUNK_SIZE`: Characters per chunk (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)

### Retrieval
- `RETRIEVAL_TOP_K`: Documents to retrieve (default: 5)
- `SIMILARITY_THRESHOLD`: Minimum similarity score (default: 0.7)

##  Project Structure

```
medguide-ai/
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   │   └── medical_agent.py      # Agentic AI system
│   │   ├── api/
│   │   │   └── qa.py                 # FastAPI endpoints
│   │   ├── services/
│   │   │   ├── document_processor.py # Document chunking & cleaning
│   │   │   ├── embedding_service.py  # Embedding generation
│   │   │   └── vector_store.py       # ChromaDB interface
│   │   ├── config.py                 # Configuration management
│   │   └── main.py                   # FastAPI application
│   └── requirements.txt
├── data/
│   ├── sources/                      # Medical documents (.txt)
│   └── chroma_db/                    # Vector database
├── frontend/
│   └── streamlit_app.py              # Streamlit UI
├── scripts/
│   ├── ingest_data.py                # Data ingestion pipeline
│   └── test_agent.py                 # Testing script
├── .env.example                      # Environment template
└── README.md
```

##  Best Practices Implemented

### Agentic AI Patterns
- **Query Decomposition**: Breaks complex questions into sub-queries
- **Retrieval Augmentation**: Grounds answers in source documents
- **Self-Reflection**: Confidence scoring and source attribution
- **Safety Guardrails**: Emergency detection and appropriate routing

### Embedding Best Practices
- **Batch Processing**: Efficient embedding generation
- **Caching**: Reduces redundant API calls
- **Retry Logic**: Handles transient failures gracefully
- **Error Handling**: Comprehensive exception management

### RAG Best Practices
- **Semantic Chunking**: Context-aware text splitting
- **Metadata Enrichment**: Structured metadata for filtering
- **Hybrid Search**: Combines vector and metadata search
- **Re-ranking**: Boosts relevant results based on multiple signals

### Document Processing
- **Text Cleaning**: Preserves medical terminology while normalizing text
- **Section Extraction**: Identifies document structure
- **Overlap Strategy**: Maintains context across chunk boundaries
- **Metadata Preservation**: Tracks source, medication, section info

##  Safety Features

- **Emergency Detection**: Recognizes critical symptoms and advises immediate action
- **Confidence Scoring**: Indicates reliability of information
- **Source Attribution**: Shows which documents support the answer
- **Disclaimer**: Clear messaging about not replacing medical professionals

##  Performance

- **Embedding Speed**: ~100 texts per batch, <2s per batch
- **Query Latency**: ~2-4s for end-to-end question answering
- **Accuracy**: Grounded in source documents with confidence scoring
- **Scalability**: Supports thousands of documents efficiently

##  Development

### Adding New Documents

1. Add `.txt` files to `data/sources/`
2. Run ingestion: `python scripts/ingest_data.py`

### Customizing the Agent

Edit `backend/app/agents/medical_agent.py`:
- Modify `system_prompt` for different behavior
- Adjust `_decompose_query()` for query processing
- Customize `_build_context_string()` for context formatting

### Extending the API

Add endpoints in `backend/app/api/qa.py`:
```python
@router.post("/custom_endpoint")
async def custom_handler(request: CustomRequest):
    # Your logic here
    pass
```

##  Contributing

Contributions welcome! Areas for improvement:
- Additional document sources (PDFs, web scraping)
- Multi-modal support (images, charts)
- User authentication and personalization
- Advanced analytics and logging
- Production deployment configurations

## License

[Your License Here]

## Acknowledgments

- Google Gemini for powerful LLM and embeddings
- ChromaDB for efficient vector storage
- LangChain for text splitting utilities
- FastAPI and Streamlit for excellent frameworks

## Support

For issues or questions:
- Check the API docs: `http://localhost:8000/docs`
- Review logs for debugging
- Test components individually
- Verify API key configuration

---

**Medical Disclaimer**: This tool is for informational purposes only and does not replace professional medical advice, diagnosis, or treatment. Always seek the advice of qualified health providers with questions about medical conditions.
