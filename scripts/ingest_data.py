"""
Enhanced data ingestion pipeline for MedGuide AI.
Processes medical documents, creates embeddings, and stores in vector database.

Usage:
    python scripts/ingest_data.py [--reset]
"""
import sys
import argparse
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.config import get_settings
from app.services.document_processor import (
    load_and_process_documents,
    create_chunks_from_documents
)
from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store


def main():
    """Main ingestion pipeline"""
    parser = argparse.ArgumentParser(description="Ingest medical documents into vector store")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing collection and start fresh"
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("MedGuide AI - Data Ingestion Pipeline")
    print("=" * 60)
    
    # Get settings
    settings = get_settings()
    print(f"\nConfiguration:")
    print(f"  Source directory: {settings.source_dir}")
    print(f"  Vector store: {settings.chroma_dir}")
    print(f"  Collection: {settings.collection_name}")
    print(f"  Embedding model: {settings.embedding_model}")
    print(f"  Chunk size: {settings.chunk_size}")
    print(f"  Chunk overlap: {settings.chunk_overlap}")
    
    # Initialize services
    print("\n" + "=" * 60)
    print("Step 1: Initialize Services")
    print("=" * 60)
    
    embedding_service = get_embedding_service()
    vector_store = get_vector_store()
    
    # Reset if requested
    if args.reset:
        print("\n⚠️  Resetting vector store (deleting existing collection)...")
        vector_store.delete_collection()
    
    # Get or create collection
    vector_store.get_or_create_collection()
    
    # Load documents
    print("\n" + "=" * 60)
    print("Step 2: Load and Process Documents")
    print("=" * 60)
    
    documents = load_and_process_documents(settings.source_dir)
    
    if not documents:
        print("\n❌ No documents found in source directory!")
        print(f"   Please add .txt files to: {settings.source_dir}")
        return 1
    
    print(f"\n✓ Loaded {len(documents)} documents:")
    for doc in documents:
        print(f"  - {doc.source_file} ({doc.medication_name})")
    
    # Create chunks
    print("\n" + "=" * 60)
    print("Step 3: Create Document Chunks")
    print("=" * 60)
    
    chunks = create_chunks_from_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    
    print(f"\n✓ Created {len(chunks)} chunks")
    print(f"\nSample chunk:")
    print(f"  ID: {chunks[0]['id']}")
    print(f"  Medication: {chunks[0]['medication_name']}")
    print(f"  Section: {chunks[0]['section']}")
    print(f"  Text: {chunks[0]['text'][:150]}...")
    
    # Generate embeddings
    print("\n" + "=" * 60)
    print("Step 4: Generate Embeddings")
    print("=" * 60)
    
    chunk_texts = [chunk["text"] for chunk in chunks]
    
    print(f"\nEmbedding {len(chunk_texts)} chunks using {settings.embedding_model}...")
    embeddings = embedding_service.embed_batch(
        chunk_texts,
        show_progress=True,
        retry_on_error=True
    )
    
    print(f"\n✓ Generated {len(embeddings)} embeddings")
    print(f"  Embedding dimension: {len(embeddings[0])}")
    print(f"  Cache size: {embedding_service.get_cache_size()}")
    
    # Store in vector database
    print("\n" + "=" * 60)
    print("Step 5: Store in Vector Database")
    print("=" * 60)
    
    vector_store.add_documents(chunks, embeddings, batch_size=100)
    
    # Get final stats
    stats = vector_store.get_collection_stats()
    
    print("\n" + "=" * 60)
    print("✓ Ingestion Complete!")
    print("=" * 60)
    print(f"\nFinal Statistics:")
    print(f"  Collection: {stats['collection_name']}")
    print(f"  Total documents: {stats['document_count']}")
    print(f"  Storage path: {stats['path']}")
    
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("=" * 60)
    print("1. Start the backend: cd backend && python -m uvicorn app.main:app --reload")
    print("2. Start the frontend: streamlit run frontend/streamlit_app.py")
    print("3. Or test the agent: python scripts/test_agent.py")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
