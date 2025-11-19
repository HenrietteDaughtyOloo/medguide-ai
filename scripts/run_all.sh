#!/usr/bin/env bash
# Run backend and frontend in separate terminals (simple helper)
echo "Start backend (uvicorn)..."
cd backend
uvicorn app.main:app --reload --port 8000 &
sleep 2
echo "Start streamlit..."
cd ..
streamlit run frontend/streamlit_app.py
