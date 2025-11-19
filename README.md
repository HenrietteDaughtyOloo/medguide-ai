# MedGuide AI - Prototype

## Quick start (local)
1. Activate your python venv
2. Install requirements:
   pip install -r backend/requirements.txt
3. (Optional) copy backend/.env.example to backend/.env and fill OPENAI_API_KEY if you have it
4. Run backend:
   cd backend && uvicorn app.main:app --reload --port 8000
5. Run frontend (in another terminal):
   streamlit run frontend/streamlit_app.py

This skeleton uses a simple file-based retriever (data/sources) as a placeholder for a vector DB.
