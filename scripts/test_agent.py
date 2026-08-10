"""
Test script for the Medical Agent.
Tests the agent's capabilities with various questions.
"""
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.agents.medical_agent import get_medical_agent
from app.services.vector_store import get_vector_store


def print_divider(char="=", length=70):
    print(char * length)


def test_question(agent, question: str, use_decomposition: bool = False):
    """Test a single question"""
    print_divider()
    print(f"QUESTION: {question}")
    print_divider()
    
    result = agent.answer_question(question, use_decomposition=use_decomposition)
    
    if result.get("is_emergency"):
        print("\n⚠️  EMERGENCY DETECTED ⚠️")
        print(result["answer"])
        return
    
    print(f"\n Confidence: {result['confidence'].upper()}")
    
    if result.get("sub_queries"):
        print(f"\n Query Decomposition:")
        for i, sq in enumerate(result["sub_queries"], 1):
            print(f"   {i}. {sq}")
    
    print(f"\n ANSWER:")
    print(result["answer"])
    
    print(f"\n📚 SOURCES ({len(result['sources'])} retrieved):")
    for i, source in enumerate(result["sources"], 1):
        med = source.get("medication", "Unknown")
        sec = source.get("section", "general")
        sim = source.get("similarity", 0.0)
        print(f"   {i}. {med} - {sec} (similarity: {sim:.3f})")
    
    print()


def main():
    print_divider("=")
    print("MedGuide AI - Agent Testing")
    print_divider("=")
    
    # Check vector store
    print("\n1. Checking Vector Store...")
    vector_store = get_vector_store()
    stats = vector_store.get_collection_stats()
    print(f"   ✓ Collection: {stats['collection_name']}")
    print(f"   ✓ Documents: {stats['document_count']}")
    
    if stats['document_count'] == 0:
        print("\n No documents in vector store!")
        print("   Run: python scripts/ingest_data.py")
        return 1
    
    # Initialize agent
    print("\n2. Initializing Medical Agent...")
    agent = get_medical_agent()
    print(f"   ✓ Model: {agent.model}")
    
    # Test questions
    print("\n3. Running Test Questions...")
    print_divider("=")
    
    test_cases = [
        {
            "question": "What are the common side effects of ibuprofen?",
            "decompose": False
        },
        {
            "question": "Can I take aspirin if I have stomach problems?",
            "decompose": False
        },
        {
            "question": "What should I know about metformin side effects and when to contact my doctor?",
            "decompose": True
        },
        {
            "question": "I'm allergic to penicillin, what medications should I avoid?",
            "decompose": False
        },
        {
            "question": "I'm having difficulty breathing after taking medication",
            "decompose": False
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n\nTest Case {i}/{len(test_cases)}")
        test_question(agent, test_case["question"], test_case["decompose"])
        
        if i < len(test_cases):
            input("\nPress Enter to continue to next test...")
    
    print_divider("=")
    print("✓ All tests completed!")
    print_divider("=")
    
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
