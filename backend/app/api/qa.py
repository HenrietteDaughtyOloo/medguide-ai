# backend/app/api/qa.py
from fastapi import APIRouter
from pydantic import BaseModel
import os
from google import genai
from app.services.retrieve_from_chroma import retrieve_chunks
# from backend.app.services.retrieve_from_chroma import retrieve_chunks

router = APIRouter()

GEMINI_MODEL = "models/gemini-pro-latest"

class QueryRequest(BaseModel):
    question: str

def query_gemini(prompt_text: str) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt_text,
    )
    return response.text

@router.post("/ask")
def ask_question(request: QueryRequest):
    query = request.question
    chunks = retrieve_chunks(query)
    context_text = "\n\n".join([c["text"] for c in chunks])
    prompt = (
        f"You are a medical assistant. Answer the user's question using the following context:\n\n"
        f"{context_text}\n\nQuestion: {query}"
    )
    answer = query_gemini(prompt)
    # return {"answer": answer}
    return {
        "answer": answer,
        "sources": [{"id": c["source_file"], "snippet": c["text"]} for c in chunks]
    }
