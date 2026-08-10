"""
Configuration management for MedGuide AI
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # API Keys
    gemini_api_key: str = ""
    openai_api_key: str = ""
    
    # Project paths
    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = project_root / "data"
    source_dir: Path = data_dir / "sources"
    chroma_dir: Path = data_dir / "chroma_db"
    
    # Database settings
    collection_name: str = "medguide_docs"
    
    # Embedding settings
    embedding_model: str = "models/text-embedding-004"  # Latest Gemini embedding model
    embedding_batch_size: int = 100  # Gemini supports up to 100
    embedding_dimension: int = 768
    
    # LLM settings
    llm_model: str = "models/gemini-2.0-flash"  # Stable Gemini model with free tier
    llm_temperature: float = 0.1  # Low temperature for medical accuracy
    llm_max_tokens: int = 2048
    
    # Chunking settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Retrieval settings
    retrieval_top_k: int = 5
    similarity_threshold: float = 0.7
    
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True
    
    # Safety settings
    enable_safety_check: bool = True
    red_flag_keywords: list = [
        "difficulty breathing", "shortness of breath", "chest pain",
        "swelling of face", "tongue swelling", "throat closing",
        "loss of consciousness", "severe allergic reaction",
        "anaphylaxis", "severe chest pain", "heart attack",
        "stroke", "seizure", "suicide", "self harm"
    ]
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "allow"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


# Convenience function
def get_api_key(service: str = "gemini") -> str:
    """Get API key for specified service"""
    settings = get_settings()
    if service.lower() == "gemini":
        key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY")
    elif service.lower() == "openai":
        key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
    else:
        raise ValueError(f"Unknown service: {service}")
    
    if not key:
        raise ValueError(f"{service.upper()}_API_KEY not found in environment or settings")
    return key
