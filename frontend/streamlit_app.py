"""
MedGuide AI - Enhanced Streamlit Frontend
Modern UI for medical question answering with conversation history and visualizations.
"""
import streamlit as st
import requests
import os
from datetime import datetime
from typing import List, Dict, Any

# Configuration
BACKEND = os.getenv("MEDGUIDE_BACKEND_URL", "http://localhost:8000")
API_ENDPOINT = f"{BACKEND}/api/qa/ask"
HEALTH_ENDPOINT = f"{BACKEND}/api/qa/health"
STATS_ENDPOINT = f"{BACKEND}/api/qa/stats"

# Page config
st.set_page_config(
    page_title="MedGuide AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .emergency-box {
        background-color: #ff4444;
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-weight: bold;
        font-size: 1.1rem;
    }
    .answer-box {
        background-color: #f0f8ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #f9f9f9;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        border-left: 3px solid #888;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    .stat-card {
        background-color: #f0f0f0;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "backend_online" not in st.session_state:
    st.session_state.backend_online = None


def check_backend_health() -> Dict[str, Any]:
    """Check if backend is healthy"""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=5)
        if response.status_code == 200:
            st.session_state.backend_online = True
            return response.json()
        else:
            st.session_state.backend_online = False
            return None
    except Exception as e:
        st.session_state.backend_online = False
        return None


def get_stats() -> Dict[str, Any]:
    """Get knowledge base statistics"""
    try:
        response = requests.get(STATS_ENDPOINT, timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def display_confidence_badge(confidence: str):
    """Display confidence level with colored badge"""
    if confidence == "high":
        return '<span class="confidence-high">● High Confidence</span>'
    elif confidence == "medium":
        return '<span class="confidence-medium">● Medium Confidence</span>'
    else:
        return '<span class="confidence-low">● Low Confidence</span>'


def display_sources(sources: List[Dict[str, Any]]):
    """Display source documents"""
    if not sources:
        return
    
    st.markdown("### 📚 Sources")
    
    for i, source in enumerate(sources, 1):
        medication = source.get("medication", "Unknown")
        section = source.get("section", "general")
        similarity = source.get("similarity", 0.0)
        text = source.get("text", "")
        
        with st.expander(f"Source {i}: {medication} - {section} (Relevance: {similarity:.1%})"):
            st.markdown(f"**Medication:** {medication}")
            st.markdown(f"**Section:** {section.replace('_', ' ').title()}")
            st.markdown(f"**Relevance Score:** {similarity:.3f}")
            st.markdown("---")
            st.text(text)


def ask_question(question: str, use_decomposition: bool = False):
    """Send question to backend and get response"""
    payload = {
        "question": question,
        "use_decomposition": use_decomposition,
        "conversation_history": st.session_state.conversation_history[-3:] if st.session_state.conversation_history else None
    }
    
    try:
        with st.spinner("🤔 Analyzing your question..."):
            response = requests.post(API_ENDPOINT, json=payload, timeout=30)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.Timeout:
        st.error("Request timed out. Please try again.")
        return None
    except Exception as e:
        st.error(f"Request failed: {str(e)}")
        return None


# Main UI
def main():
    # Header
    st.markdown('<div class="main-header">MedGuide AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Medical Information Assistant</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## Settings")
        
        # Backend status
        health_data = check_backend_health()
        if st.session_state.backend_online:
            st.success("Backend Online")
            if health_data and "vector_store_status" in health_data:
                doc_count = health_data["vector_store_status"].get("document_count", 0)
                st.info(f"📊 {doc_count} documents in knowledge base")
        else:
            st.error("✗ Backend Offline")
            st.warning("Please start the backend server")
        
        st.markdown("---")
        
        # Settings
        st.markdown("### Query Options")
        use_decomposition = st.checkbox(
            "Use query decomposition",
            value=False,
            help="Break complex questions into simpler sub-questions"
        )
        
        st.markdown("---")
        
        # Statistics
        if st.button(" View Statistics"):
            stats = get_stats()
            if stats:
                st.json(stats)
        
        st.markdown("---")
        
        # Clear history
        if st.button("🗑️ Clear Conversation"):
            st.session_state.conversation_history = []
            st.success("Conversation cleared!")
        
        st.markdown("---")
        
        # Information
        st.markdown("###  About")
        st.markdown("""
        MedGuide AI helps you understand:
        - Medication side effects
        - Drug interactions
        - Safety precautions
        - When to seek medical help
        
        **⚠️ Disclaimer:** This tool provides information only. Always consult healthcare professionals for medical advice.
        """)
    
    # Main content
    if not st.session_state.backend_online:
        st.warning("⚠️ Please start the backend server to use MedGuide AI")
        st.code("cd backend && python -m uvicorn app.main:app --reload", language="bash")
        return
    
    # Question input
    st.markdown("### 💬 Ask Your Question")
    
    # Quick examples
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔍 Example: Side Effects"):
            st.session_state.example_query = "What are the common side effects of ibuprofen?"
    with col2:
        if st.button("🔍 Example: Interactions"):
            st.session_state.example_query = "Can I take aspirin with other medications?"
    with col3:
        if st.button("🔍 Example: Allergies"):
            st.session_state.example_query = "What should I do if I'm allergic to penicillin?"
    
    # Text input
    default_text = st.session_state.get("example_query", "")
    question = st.text_area(
        "Enter your medical question:",
        height=100,
        placeholder="Example: What are the side effects of aspirin?",
        value=default_text
    )
    
    # Clear example query after using it
    if "example_query" in st.session_state:
        del st.session_state.example_query
    
    # Submit button
    col1, col2 = st.columns([1, 4])
    with col1:
        submit = st.button("Ask MedGuide", type="primary", use_container_width=True)
    
    # Process question
    if submit and question:
        result = ask_question(question, use_decomposition)
        
        if result:
            # Check for emergency
            if result.get("is_emergency"):
                st.markdown(f'<div class="emergency-box">{result["answer"]}</div>', unsafe_allow_html=True)
                
                if result.get("detected_flags"):
                    st.error(f"⚠️ Detected emergency keywords: {', '.join(result['detected_flags'])}")
            else:
                # Display answer
                st.markdown("### 🤖 MedGuide Response")
                
                # Confidence badge
                confidence = result.get("confidence", "low")
                st.markdown(display_confidence_badge(confidence), unsafe_allow_html=True)
                
                # Answer text
                st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)
                
                # Sub-queries if any
                if result.get("sub_queries"):
                    with st.expander("🔍 Query Analysis"):
                        st.markdown("**Your question was broken down into:**")
                        for i, sq in enumerate(result["sub_queries"], 1):
                            st.markdown(f"{i}. {sq}")
                
                # Display sources
                if result.get("sources"):
                    display_sources(result["sources"])
                
                # Metadata
                with st.expander("ℹ️ Response Details"):
                    st.markdown(f"**Model:** {result.get('model', 'Unknown')}")
                    st.markdown(f"**Timestamp:** {result.get('timestamp', 'N/A')}")
                    st.markdown(f"**Confidence:** {confidence}")
                    st.markdown(f"**Sources Retrieved:** {len(result.get('sources', []))}")
            
            # Add to conversation history
            st.session_state.conversation_history.append({
                "query": question,
                "answer": result["answer"],
                "timestamp": datetime.now().isoformat()
            })
    
    # Conversation history
    if st.session_state.conversation_history:
        st.markdown("---")
        st.markdown("### 📜 Conversation History")
        
        for i, turn in enumerate(reversed(st.session_state.conversation_history[-5:]), 1):
            with st.expander(f"Q{len(st.session_state.conversation_history) - i + 1}: {turn['query'][:60]}..."):
                st.markdown(f"**Question:** {turn['query']}")
                st.markdown(f"**Answer:** {turn['answer'][:300]}...")
                st.caption(f"Time: {turn['timestamp']}")


if __name__ == "__main__":
    main()

