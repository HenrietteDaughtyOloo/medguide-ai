"""
Advanced embedding service with batching, caching, and error handling.
Uses Google Gemini embeddings with best practices.
"""
import os
import time
from typing import List, Dict, Any, Optional
import numpy as np
from google import genai
from app.config import get_settings, get_api_key


class EmbeddingService:
    """
    Service for creating and managing embeddings using Google Gemini.
    Implements batching, retry logic, and error handling.
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.api_key = get_api_key("gemini")
        self.client = genai.Client(api_key=self.api_key)
        self.model = self.settings.embedding_model
        self.batch_size = self.settings.embedding_batch_size
        self.embedding_cache: Dict[str, List[float]] = {}
    
    def embed_text(self, text: str, use_cache: bool = True) -> List[float]:
        """
        Embed a single text string.
        
        Args:
            text: Text to embed
            use_cache: Whether to use cached embeddings
            
        Returns:
            List of floats representing the embedding vector
        """
        if use_cache and text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            response = self.client.models.embed_content(
                model=self.model,
                contents=[text]
            )
            
            if hasattr(response, "embeddings") and len(response.embeddings) > 0:
                embedding = list(response.embeddings[0].values)
                
                if use_cache:
                    self.embedding_cache[text] = embedding
                
                return embedding
            else:
                raise RuntimeError("No embeddings returned from API")
                
        except Exception as e:
            print(f"Error embedding text: {e}")
            raise
    
    def embed_batch(
        self,
        texts: List[str],
        show_progress: bool = True,
        retry_on_error: bool = True,
        max_retries: int = 3
    ) -> List[List[float]]:
        """
        Embed a batch of texts with automatic batching and retry logic.
        
        Args:
            texts: List of texts to embed
            show_progress: Whether to show progress messages
            retry_on_error: Whether to retry on API errors
            max_retries: Maximum number of retries per batch
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        
        for batch_idx in range(0, len(texts), self.batch_size):
            batch_texts = texts[batch_idx:batch_idx + self.batch_size]
            batch_num = batch_idx // self.batch_size + 1
            
            if show_progress:
                print(f"Processing batch {batch_num}/{total_batches} ({len(batch_texts)} texts)")
            
            retries = 0
            while retries <= max_retries:
                try:
                    response = self.client.models.embed_content(
                        model=self.model,
                        contents=batch_texts
                    )
                    
                    if hasattr(response, "embeddings"):
                        batch_embeddings = [list(emb.values) for emb in response.embeddings]
                        
                        if len(batch_embeddings) != len(batch_texts):
                            raise RuntimeError(
                                f"Expected {len(batch_texts)} embeddings, got {len(batch_embeddings)}"
                            )
                        
                        all_embeddings.extend(batch_embeddings)
                        
                        # Cache embeddings
                        for text, emb in zip(batch_texts, batch_embeddings):
                            self.embedding_cache[text] = emb
                        
                        break  # Success, exit retry loop
                    else:
                        raise RuntimeError("No embeddings in response")
                        
                except Exception as e:
                    retries += 1
                    if retries > max_retries or not retry_on_error:
                        print(f"Failed to embed batch {batch_num} after {retries} retries: {e}")
                        raise
                    else:
                        wait_time = 2 ** retries  # Exponential backoff
                        print(f"Retry {retries}/{max_retries} for batch {batch_num} after {wait_time}s")
                        time.sleep(wait_time)
            
            # Rate limiting: small delay between batches
            if batch_idx + self.batch_size < len(texts):
                time.sleep(0.5)
        
        return all_embeddings
    
    def compute_similarity(
        self,
        embedding1: List[float],
        embedding2: List[float]
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0 to 1)
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self.embedding_cache.clear()
    
    def get_cache_size(self) -> int:
        """Get the number of cached embeddings"""
        return len(self.embedding_cache)


# Singleton instance
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Get or create the singleton embedding service instance"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
