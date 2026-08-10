"""
MedGuide AI - Enhanced FastAPI Backend
Medical question answering system with AI agent and vector search.
"""
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
import logging

from app.api import qa
from app.config import get_settings

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize settings
settings = get_settings()

# Create FastAPI app
app = FastAPI(
    title="MedGuide AI",
    description="AI-powered medical information assistant for medication side effects and drug interactions",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(qa.router, prefix="/api/qa")


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting MedGuide AI backend...")
    logger.info(f"Using model: {settings.llm_model}")
    logger.info(f"Vector store path: {settings.chroma_dir}")
    
    # Ensure directories exist
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    settings.source_dir.mkdir(parents=True, exist_ok=True)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down MedGuide AI backend...")


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "name": "MedGuide AI",
        "version": "2.0.0",
        "description": "AI-powered medical information assistant",
        "endpoints": {
            "docs": "/docs",
            "qa": "/api/qa/ask",
            "health": "/api/qa/health",
            "stats": "/api/qa/stats"
        }
    }


@app.get("/health")
async def health():
    """Simple health check"""
    return {"status": "healthy", "service": "medguide-ai"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload
    )
