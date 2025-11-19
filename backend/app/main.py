import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from app.api import qa

load_dotenv()

app = FastAPI(title="MedGuide AI - Prototype")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:3000"] for your frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the QA router
app.include_router(qa.router, prefix="/api/qa")

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "sources"

class ChatRequest(BaseModel):
    user_id: str | None = None
    message: str
    age: int | None = None

def simple_text_retriever(query: str, top_k: int = 3):
    """Very simple retriever: returns files whose text shares tokens with query.
    Replace with Chroma/FAISS later.
    """
    results = []
    q_tokens = set(query.lower().split())
    for f in DATA_DIR.glob("*"):
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue
        score = len(q_tokens.intersection(set(text.lower().split())))
        if score > 0:
            results.append({"id": f.name, "text": text[:200], "score": score, "path": str(f)})
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_k]

@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.message or len(req.message.strip()) == 0:
        raise HTTPException(status_code=400, detail="Empty message")
    # 1) quick safety triage (very small example)
    text = req.message.lower()
    red_flags = ["difficulty breathing", "shortness of breath", "swelling of face", "tongue swelling",
                 "loss of consciousness", "severe chest pain"]
    for rf in red_flags:
        if rf in text:
            return {
                "answer": "EMERGENCY: Your message contains red-flag symptoms. Please call emergency services immediately.",
                "risk_level": "high",
                "sources": [],
                "escalation": True
            }

    # 2) retrieve docs (stub)
    docs = simple_text_retriever(req.message, top_k=3)

    # 3) call OpenAI (optional). Here we mock if no API key configured
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        # a minimal call could be placed here using openai or LangChain
        # but to keep this skeleton dependency-light we'll produce a simple template answer
        answer = f"Mocked: Based on your message: '{req.message[:120]}'. Retrieved {len(docs)} documents."
    else:
        answer = f"Local mode (no OPENAI key). Found {len(docs)} relevant doc(s)."

    return {
        "answer": answer,
        "risk_level": "low",
        "sources": [{"id": d["id"], "snippet": d["text"]} for d in docs],
        "escalation": False
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
