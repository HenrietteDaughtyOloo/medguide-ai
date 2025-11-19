# scripts/retrieve_from_chroma.py
"""
Retrieve chunks from Chroma local DB using Google Gemini embeddings.

Usage:
    export GEMINI_API_KEY="your_key"
    python scripts/retrieve_from_chroma.py
"""

import os
from pathlib import Path
from google import genai
import chromadb

# Paths and collection
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # medguide-ai/
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "medguide_docs"
EMBEDDING_MODEL = "gemini-embedding-001"  # must match ingest

def embed_text(text):
    """Embed a single string using Google Gemini."""
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.embed_content(model=EMBEDDING_MODEL, contents=[text])
    if hasattr(resp, "embeddings"):
        return list(resp.embeddings[0].values)
    else:
        raise RuntimeError("Could not get embedding from Gemini API.")

def main():
    # Example query
    query = "What are common side effects of ibuprofen?"

    # Embed the query using the same model as ingestion
    query_embedding = embed_text(query)

    # Use the persistent Chroma client
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Get your collection
    try:
        col = client.get_collection(name=COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        print(f"Collection {COLLECTION_NAME} not found!")
        return

    # Query top 3 relevant chunks by embedding
    results = col.query(
        query_embeddings=[query_embedding],  # use the embedding here
        n_results=3
    )

    # Print retrieved chunks
    print("Retrieved chunks:")
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    for i, doc in enumerate(documents):
        print(f"\nChunk {i+1}:")
        print(doc[:500] + ("..." if len(doc) > 500 else ""))
        print("Metadata:", metadatas[i] if metadatas else {})

if __name__ == "__main__":
    main()
