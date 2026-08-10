"""
Enhanced vector store service using ChromaDB with advanced retrieval strategies.
"""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import get_settings
from app.services.embedding_service import get_embedding_service


class VectorStoreService:
    """
    Advanced vector store service for medical document retrieval.
    Implements hybrid search, re-ranking, and metadata filtering.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.embedding_service = get_embedding_service()
        
        # Initialize ChromaDB client
        self.chroma_path = str(self.settings.chroma_dir)
        os.makedirs(self.chroma_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=self.chroma_path)
        self.collection_name = self.settings.collection_name
        self.collection = None
    
    def get_or_create_collection(self):
        """Get existing collection or create new one"""
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Medical documents and medication information"}
            )
            print(f"Created new collection: {self.collection_name}")
        
        return self.collection
    
    def add_documents(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]],
        batch_size: int = 100
    ):
        """
        Add documents to the vector store in batches.
        
        Args:
            chunks: List of document chunks with metadata
            embeddings: Pre-computed embeddings for each chunk
            batch_size: Number of documents to add per batch
        """
        if self.collection is None:
            self.get_or_create_collection()
        
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch")
        
        total_batches = (len(chunks) + batch_size - 1) // batch_size
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            
            batch_num = i // batch_size + 1
            print(f"Adding batch {batch_num}/{total_batches} to vector store")
            
            ids = [chunk["id"] for chunk in batch_chunks]
            documents = [chunk["text"] for chunk in batch_chunks]
            metadatas = [chunk["metadata"] for chunk in batch_chunks]
            
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=batch_embeddings,
                metadatas=metadatas
            )
        
        print(f"Successfully added {len(chunks)} documents to {self.collection_name}")
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents using semantic search.
        
        Args:
            query: User query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            similarity_threshold: Minimum similarity score
            
        Returns:
            List of retrieved documents with metadata and scores
        """
        if self.collection is None:
            self.get_or_create_collection()
        
        if top_k is None:
            top_k = self.settings.retrieval_top_k
        
        if similarity_threshold is None:
            similarity_threshold = self.settings.similarity_threshold
        
        # Embed the query
        query_embedding = self.embedding_service.embed_text(query)
        
        # Build query parameters
        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": top_k * 2  # Get more results for filtering
        }
        
        if filter_metadata:
            query_params["where"] = filter_metadata
        
        # Query the collection
        results = self.collection.query(**query_params)
        
        # Process results
        retrieved_docs = []
        
        if results and results.get("documents"):
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]
            ids = results["ids"][0]
            
            for doc, meta, distance, doc_id in zip(documents, metadatas, distances, ids):
                # Convert distance to similarity (ChromaDB uses L2 distance)
                # For normalized embeddings: similarity ≈ 1 - (distance²/4)
                similarity = 1 - (distance ** 2 / 4)
                
                if similarity >= similarity_threshold:
                    retrieved_docs.append({
                        "id": doc_id,
                        "text": doc,
                        "metadata": meta,
                        "similarity": similarity,
                        "distance": distance,
                        "source_file": meta.get("source_file", "unknown"),
                        "medication_name": meta.get("medication_name", ""),
                        "section": meta.get("section", "")
                    })
        
        # Sort by similarity descending
        retrieved_docs.sort(key=lambda x: x["similarity"], reverse=True)
        
        # Return top_k results
        return retrieved_docs[:top_k]
    
    def retrieve_with_reranking(
        self,
        query: str,
        top_k: int = None,
        initial_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents with re-ranking for better relevance.
        
        Args:
            query: User query
            top_k: Final number of results
            initial_k: Initial retrieval count before re-ranking
            
        Returns:
            Re-ranked documents
        """
        # First retrieval pass
        initial_results = self.retrieve(query, top_k=initial_k, similarity_threshold=0.0)
        
        if not initial_results:
            return []
        
        # Re-rank based on multiple factors
        for doc in initial_results:
            # Base score is similarity
            score = doc["similarity"]
            
            # Boost if medication name appears in query
            query_lower = query.lower()
            if doc.get("medication_name") and doc["medication_name"].lower() in query_lower:
                score *= 1.2
            
            # Boost side effects section for side effect queries
            if "section" in doc and doc["section"] == "side effects":
                if any(kw in query_lower for kw in ["side effect", "adverse", "reaction"]):
                    score *= 1.15
            
            doc["reranked_score"] = score
        
        # Sort by re-ranked score
        initial_results.sort(key=lambda x: x["reranked_score"], reverse=True)
        
        if top_k is None:
            top_k = self.settings.retrieval_top_k
        
        return initial_results[:top_k]
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store collection"""
        if self.collection is None:
            self.get_or_create_collection()
        
        count = self.collection.count()
        
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "path": self.chroma_path
        }
    
    def delete_collection(self):
        """Delete the entire collection"""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = None
            print(f"Deleted collection: {self.collection_name}")
        except Exception as e:
            print(f"Error deleting collection: {e}")


# Singleton instance
_vector_store: Optional[VectorStoreService] = None


def get_vector_store() -> VectorStoreService:
    """Get or create singleton vector store instance"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreService()
    return _vector_store
