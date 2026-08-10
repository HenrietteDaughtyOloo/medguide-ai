"""
Enhanced QA API endpoints with validation, error handling, and logging.
"""
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
import logging
from datetime import datetime

from app.agents.medical_agent import get_medical_agent
from app.services.vector_store import get_vector_store

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter(tags=["Question Answering"])


class QueryRequest(BaseModel):
    """Request model for medical questions"""
    question: str = Field(..., min_length=3, max_length=1000, description="Medical question")
    use_decomposition: bool = Field(default=False, description="Use query decomposition for complex questions")
    conversation_history: Optional[List[Dict[str, str]]] = Field(default=None, description="Previous conversation turns")
    
    @validator('question')
    def validate_question(cls, v):
        if not v or not v.strip():
            raise ValueError("Question cannot be empty")
        return v.strip()


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    vector_store_status: Dict[str, Any]


class QueryResponse(BaseModel):
    """Response model for medical questions"""
    answer: str
    confidence: str
    sources: List[Dict[str, Any]]
    is_emergency: bool
    query: str
    sub_queries: Optional[List[str]] = None
    model: str
    timestamp: str


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint to verify service status.
    """
    try:
        vector_store = get_vector_store()
        stats = vector_store.get_collection_stats()
        
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "vector_store_status": stats
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unhealthy: {str(e)}"
        )


@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Ask a medical question and get an AI-powered answer.
    
    This endpoint:
    1. Checks for emergency situations
    2. Retrieves relevant medical context from the vector store
    3. Uses an AI agent to generate a comprehensive answer
    4. Returns sources and confidence levels
    """
    try:
        logger.info(f"Received question: {request.question[:100]}...")
        
        # Get the medical agent
        agent = get_medical_agent()
        
        # Process the question
        result = agent.answer_question(
            query=request.question,
            use_decomposition=request.use_decomposition,
            conversation_history=request.conversation_history
        )
        
        # Add timestamp
        result["timestamp"] = datetime.utcnow().isoformat()
        
        logger.info(f"Generated answer with confidence: {result['confidence']}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error processing question: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing your question: {str(e)}"
        )


@router.get("/stats")
async def get_statistics():
    """
    Get statistics about the medical knowledge base.
    """
    try:
        vector_store = get_vector_store()
        stats = vector_store.get_collection_stats()
        
        return {
            "status": "success",
            "statistics": stats,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving statistics: {str(e)}"
        )
