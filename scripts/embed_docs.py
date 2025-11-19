# backend/app/services/embed_docs.py


import sys
sys.path.append("scripts")
from ingest_gemini import load_source_files, embed_batch_texts, chunk_docs

import chromadb
client = chromadb.PersistentClient(path="data/chroma_db")
collection = client.get_or_create_collection(name="medguide_docs")



# Load and chunk documents
docs = load_source_files()  # loads .txt files from data/sources
chunks = chunk_docs(docs)
embeddings = embed_batch_texts(None, [c['text'] for c in chunks])

for chunk, emb in zip(chunks, embeddings):
    collection.add(
        ids=[chunk['id']],
        documents=[chunk['text']],
        embeddings=[emb],
        metadatas=[{
            "source_file": chunk["source_file"],
            "path": chunk["path"],
            "chunk_index": chunk["chunk_index"]
        }]
    )

print("Collection medguide_docs created with", len(chunks), "chunks")
