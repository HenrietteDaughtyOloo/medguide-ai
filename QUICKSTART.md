# MedGuide AI - Quick Reference Guide

## Quick Commands

### Setup
```bash
# First time setup
python scripts/setup.py

# Or manually
cp .env.example .env
pip install -r backend/requirements.txt
python scripts/ingest_data.py --reset
```

### Running the Application
```bash
# Terminal 1: Backend
cd backend
python -m uvicorn app.main:app --reload

# Terminal 2: Frontend
streamlit run frontend/streamlit_app.py

# Or test the agent
python scripts/test_agent.py
```

### Data Management
```bash
# Ingest new documents
python scripts/ingest_data.py

# Reset and re-ingest everything
python scripts/ingest_data.py --reset

# Add new documents to data/sources/ then re-ingest
```

## Key Files

| File | Purpose |
|------|---------|
| `backend/app/config.py` | Configuration settings |
| `backend/app/agents/medical_agent.py` | Main AI agent logic |
| `backend/app/services/vector_store.py` | Vector database operations |
| `backend/app/services/embedding_service.py` | Embedding generation |
| `backend/app/services/document_processor.py` | Document processing |
| `backend/app/api/qa.py` | API endpoints |
| `frontend/streamlit_app.py` | User interface |
| `scripts/ingest_data.py` | Data ingestion pipeline |

##  Configuration

### Environment Variables (.env)
```bash
# Required
GEMINI_API_KEY=your_key_here

# Optional (with defaults)
LLM_MODEL=models/gemini-2.0-flash-exp
EMBEDDING_MODEL=models/text-embedding-004
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
RETRIEVAL_TOP_K=5
```

### Important Settings

**Chunking:**
- `CHUNK_SIZE`: 1000 (characters per chunk)
- `CHUNK_OVERLAP`: 200 (overlap for context)

**Retrieval:**
- `RETRIEVAL_TOP_K`: 5 (documents retrieved)
- `SIMILARITY_THRESHOLD`: 0.7 (minimum relevance)

**LLM:**
- `LLM_TEMPERATURE`: 0.1 (low for accuracy)
- `LLM_MAX_TOKENS`: 2048 (response length)

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Simple health check |
| `/api/qa/ask` | POST | Ask a question |
| `/api/qa/health` | GET | Detailed health check |
| `/api/qa/stats` | GET | Knowledge base stats |
| `/docs` | GET | Interactive API docs |

### Example API Call
```bash
curl -X POST http://localhost:8000/api/qa/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are ibuprofen side effects?"}'
```

```python
import requests

response = requests.post(
    "http://localhost:8000/api/qa/ask",
    json={"question": "What are ibuprofen side effects?"}
)
print(response.json())
```

## Testing

### Quick Test
```bash
python scripts/test_agent.py
```

### Test Individual Components
```python
# Test embeddings
from app.services.embedding_service import get_embedding_service
service = get_embedding_service()
emb = service.embed_text("test")
print(f"Dimension: {len(emb)}")

# Test vector store
from app.services.vector_store import get_vector_store
store = get_vector_store()
results = store.retrieve("ibuprofen", top_k=3)
print(f"Found {len(results)} results")

# Test agent
from app.agents.medical_agent import get_medical_agent
agent = get_medical_agent()
response = agent.answer_question("What are aspirin side effects?")
print(response["answer"])
```

##  Monitoring

### Check Backend Status
```bash
# Health check
curl http://localhost:8000/health

# Detailed status
curl http://localhost:8000/api/qa/health

# Statistics
curl http://localhost:8000/api/qa/stats
```

### View Logs
```bash
# Backend logs (if running in terminal)
# Already displayed in console

# System logs (if using systemd)
journalctl -u medguide-backend -f
journalctl -u medguide-frontend -f
```

##  Troubleshooting

### Backend Won't Start
```bash
# Check if port is in use
lsof -i :8000

# Verify API key
echo $GEMINI_API_KEY

# Check Python version
python --version  # Should be 3.10+

# Reinstall dependencies
pip install -r backend/requirements.txt --force-reinstall
```

### Frontend Issues
```bash
# Check backend connection
curl http://localhost:8000/health

# Verify backend URL in .env
echo $MEDGUIDE_BACKEND_URL

# Clear Streamlit cache
rm -rf ~/.streamlit/cache
```

### Vector Store Issues
```bash
# Check if data exists
ls -la data/chroma_db/

# Re-ingest data
python scripts/ingest_data.py --reset

# Verify documents
ls -la data/sources/
```

### API Key Issues
```bash
# Test API key
python -c "from google import genai; client = genai.Client(api_key='YOUR_KEY'); print(list(client.models.list())[:3])"

# Update .env file
nano .env  # or vim, code, etc.
```

##  Performance Tips

### Optimize Retrieval
```python
# In config.py or .env
RETRIEVAL_TOP_K=3  # Fewer docs = faster
SIMILARITY_THRESHOLD=0.75  # Higher = more selective
```

### Optimize Embeddings
```python
# Use batch processing for multiple queries
service = get_embedding_service()
embeddings = service.embed_batch(["query1", "query2", ...])
```

### Cache Responses
```python
# In frontend/streamlit_app.py
@st.cache_data(ttl=3600)  # Cache for 1 hour
def cached_ask(question):
    return ask_question(question)
```

##  Security Checklist

- [ ] API key not committed to git
- [ ] `.env` in `.gitignore`
- [ ] CORS configured for production
- [ ] HTTPS enabled (production)
- [ ] Rate limiting enabled
- [ ] Input validation active
- [ ] Logging configured
- [ ] Backups scheduled

##  Common Use Cases

### Adding New Documents
1. Add `.txt` files to `data/sources/`
2. Run `python scripts/ingest_data.py`
3. Restart backend

### Changing Models
1. Update `.env`:
   ```
   LLM_MODEL=models/gemini-pro-latest
   EMBEDDING_MODEL=models/text-embedding-004
   ```
2. Restart backend
3. Re-ingest if changing embedding model

### Adjusting Response Style
Edit `backend/app/agents/medical_agent.py`:
```python
self.system_prompt = """Your custom instructions here..."""
```

### Custom Endpoints
Add to `backend/app/api/qa.py`:
```python
@router.post("/custom")
async def custom_endpoint(request: CustomRequest):
    # Your logic
    return {"result": "..."}
```

## Best Practices

1. **Always test after changes:**
   ```bash
   python scripts/test_agent.py
   ```

2. **Keep embeddings in sync:**
   - Re-ingest after changing embedding model
   - Re-ingest after changing chunk size

3. **Monitor performance:**
   - Check response times
   - Monitor API usage
   - Track error rates

4. **Version control:**
   - Commit code changes
   - Don't commit `.env` or vector store
   - Tag releases

5. **Documentation:**
   - Document custom changes
   - Update README for modifications
   - Comment complex logic

##  Resources

- **Gemini API Docs:** https://ai.google.dev/docs
- **FastAPI Docs:** https://fastapi.tiangolo.com/
- **Streamlit Docs:** https://docs.streamlit.io/
- **ChromaDB Docs:** https://docs.trychroma.com/

##  Getting Help

1. Check API docs: `http://localhost:8000/docs`
2. Review logs for errors
3. Test components individually
4. Check configuration in `.env`
5. Verify API key is valid
6. Ensure all dependencies installed

---

**Quick Start in 3 Commands:**
```bash
python scripts/setup.py
cd backend && python -m uvicorn app.main:app --reload &
streamlit run frontend/streamlit_app.py
```
