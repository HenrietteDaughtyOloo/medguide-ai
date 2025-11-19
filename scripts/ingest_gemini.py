# scripts/ingest_gemini.py
"""
Ingest plain-text files into Chroma using Gemini (Google GenAI) embeddings.

Usage:
    export GEMINI_API_KEY="your_key"
    python scripts/ingest_gemini.py
"""

import os
import glob
import math
from pathlib import Path
from dotenv import load_dotenv

# Try to import the modern google genai client; fallback to older name if necessary
try:
    from google import genai
except Exception:
    # If this raises, you likely have a different package installed; raise a helpful message.
    raise RuntimeError("Please install the official Google GenAI Python client: pip install google-genai")

# Chroma
import chromadb
from chromadb.config import Settings

# LangChain text splitter (only for chunking)
from langchain.text_splitter import CharacterTextSplitter


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # medguide-ai/
SOURCE_DIR = PROJECT_ROOT / "data" / "sources"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "medguide_docs"

# Embedding model to use — you may change if new models are available
EMBEDDING_MODEL = "gemini-embedding-001"  # typical name; adjust if your account requires another name

# Batch size for embedding calls
BATCH_SIZE = 16

def load_source_files():
    files = sorted(glob.glob(f"{SOURCE_DIR}/*.txt"))
    docs = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            if text:
                docs.append({"filename": Path(path).name, "text": text, "path": path})
    return docs

def chunk_docs(docs, chunk_size=800, chunk_overlap=100):
    splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    length_function=len
)



    chunks = []
    for d in docs:
        pieces = splitter.split_text(d["text"])
        for i, p in enumerate(pieces):
            chunks.append({
                "id": f"{d['filename']}-{i}",
                "text": p,
                "source_file": d["filename"],
                "path": d["path"],
                "chunk_index": i
            })
    return chunks

def embed_batch_texts(client, texts):
    """
    Call Google GenAI to embed a batch of texts.
    Returns list of embedding vectors (list of floats).
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    resp = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts
    )

    # Extract embeddings from the modern response
    vectors = []
    if hasattr(resp, "embeddings"):
        for e in resp.embeddings:
            # e is a ContentEmbedding object; values are in e.values
            vectors.append(list(e.values))
    else:
        raise RuntimeError(
            "Could not find embeddings in response object. Check google-genai package version."
        )

    return vectors

def upsert_to_chroma(chunks, embeddings):
    # Use PersistentClient for local storage
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Check or create collection
    if COLLECTION_NAME in [c.name for c in chroma_client.list_collections()]:
        col = chroma_client.get_collection(COLLECTION_NAME)
    else:
        col = chroma_client.create_collection(name=COLLECTION_NAME)

    # Add embeddings
    ids = [c["id"] for c in chunks]
    docs = [c["text"] for c in chunks]
    metadatas = [
        {"source_file": c["source_file"], "path": c["path"], "chunk_index": c["chunk_index"]}
        for c in chunks
    ]
    col.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)

    # No need to call persist() — PersistentClient saves automatically
    print(f"Upserted {len(ids)} chunks into Chroma at {CHROMA_DIR}")

def main():
    print("Loading source files from", SOURCE_DIR)
    docs = load_source_files()
    if not docs:
        print("No documents found in", SOURCE_DIR)
        return
    print(f"Loaded {len(docs)} files")

    chunks = chunk_docs(docs)
    print(f"Created {len(chunks)} chunks")

    # batch embed
    all_embeddings = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i+BATCH_SIZE]
        texts = [b["text"] for b in batch]
        print(f"Embedding batch {i}..{i+len(texts)-1}")
        batch_embs = embed_batch_texts(genai, texts)
        if not batch_embs or len(batch_embs) != len(texts):
            raise RuntimeError("Embedding API returned unexpected result or wrong batch size")
        all_embeddings.extend(batch_embs)

    # upsert in one go
    upsert_to_chroma(chunks, all_embeddings)
    print("Ingestion complete.")

if __name__ == "__main__":
    main()
