# scripts/retrieve_from_chroma.py
"""
Retrieve chunks from Chroma local DB using Google Gemini embeddings.
"""

import os
from pathlib import Path
from google import genai
import chromadb

# Paths and collection
CHROMA_DIR = os.getenv("CHROMA_DB_PATH")
if not CHROMA_DIR:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]  # medguide-ai/
    CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "medguide_docs"
EMBEDDING_MODEL = "gemini-embedding-001"  # must match ingestion


def embed_text(text):
    """Embed a single string using Google Gemini."""
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.embed_content(model=EMBEDDING_MODEL, contents=[text])
    if hasattr(resp, "embeddings"):
        return list(resp.embeddings[0].values)
    else:
        raise RuntimeError("Could not get embedding from Gemini API.")


def retrieve_chunks(query, top_k=3):
    """Retrieve top K chunks from Chroma for a query."""
    # Embed the query
    query_embedding = embed_text(query)

    # Persistent Chroma client
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Get collection
    try:
        col = client.get_collection(name=COLLECTION_NAME)
    except chromadb.errors.NotFoundError:
        print(f"Collection {COLLECTION_NAME} not found!")
        return []

    # Query by embedding
    results = col.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    # Extract documents and metadata
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    chunks = []
    for doc, meta in zip(documents, metadatas):
        chunks.append({"text": doc, "metadata": meta})

    return chunks


def main():
    query = "What are common side effects of ibuprofen?"
    chunks = retrieve_chunks(query)
    print("Retrieved chunks:")
    for i, c in enumerate(chunks):
        print(f"\nChunk {i+1}:")
        print(c['text'][:500] + ("..." if len(c['text']) > 500 else ""))
        print("Metadata:", c['metadata'])


if __name__ == "__main__":
    main()
