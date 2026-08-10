"""
Quick start script to set up and run MedGuide AI.
"""
import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def print_header(text):
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def check_env_file():
    """Check if .env file exists"""
    env_file = PROJECT_ROOT / ".env"
    env_example = PROJECT_ROOT / ".env.example"
    
    if not env_file.exists():
        print("\n⚠️  No .env file found!")
        if env_example.exists():
            print("\nCreating .env from .env.example...")
            import shutil
            shutil.copy(env_example, env_file)
            print("✓ Created .env file")
            print("\n⚠️  IMPORTANT: Edit .env and add your GEMINI_API_KEY!")
            print("   Get your API key from: https://aistudio.google.com/app/apikey")
            return False
        else:
            print("❌ No .env.example found!")
            return False
    return True


def check_api_key():
    """Check if API key is configured"""
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        print("\n❌ GEMINI_API_KEY not configured in .env file!")
        print("   Get your API key from: https://aistudio.google.com/app/apikey")
        return False
    return True


def check_vector_store():
    """Check if vector store has data"""
    chroma_dir = PROJECT_ROOT / "data" / "chroma_db"
    if not chroma_dir.exists() or not list(chroma_dir.iterdir()):
        print("\n⚠️  Vector store is empty!")
        return False
    return True


def run_command(cmd, cwd=None):
    """Run a command and return success status"""
    try:
        subprocess.run(cmd, shell=True, check=True, cwd=cwd)
        return True
    except subprocess.CalledProcessError:
        return False


def main():
    print_header("MedGuide AI - Quick Start Setup")
    
    # Step 1: Check environment
    print("\n📋 Step 1: Checking environment...")
    
    if not check_env_file():
        print("\n❌ Setup incomplete. Please configure .env file and run again.")
        return 1
    
    if not check_api_key():
        print("\n❌ Setup incomplete. Please add your API key to .env file.")
        return 1
    
    print("✓ Environment configured")
    
    # Step 2: Check dependencies
    print("\n📦 Step 2: Checking dependencies...")
    try:
        import fastapi
        import streamlit
        import chromadb
        from google import genai
        print("✓ All dependencies installed")
    except ImportError as e:
        print(f"\n❌ Missing dependency: {e}")
        print("\nInstalling dependencies...")
        if not run_command("pip install -r backend/requirements.txt"):
            print("❌ Failed to install dependencies")
            return 1
        print("✓ Dependencies installed")
    
    # Step 3: Check vector store
    print("\n🗄️  Step 3: Checking vector store...")
    
    if not check_vector_store():
        print("\nRunning data ingestion...")
        if not run_command("python scripts/ingest_data.py --reset"):
            print("❌ Data ingestion failed")
            return 1
        print("✓ Vector store populated")
    else:
        print("✓ Vector store ready")
    
    # Step 4: Ready to run
    print_header("✓ Setup Complete!")
    
    print("\n🚀 To start MedGuide AI:\n")
    print("1. Start the backend (in this terminal):")
    print("   cd backend && python -m uvicorn app.main:app --reload\n")
    print("2. Start the frontend (in a new terminal):")
    print("   streamlit run frontend/streamlit_app.py\n")
    print("3. Or test the agent:")
    print("   python scripts/test_agent.py\n")
    
    print("=" * 70)
    
    # Ask if user wants to start now
    try:
        response = input("\nStart backend now? (y/n): ").lower().strip()
        if response == 'y':
            print("\n🚀 Starting backend server...")
            print("   Press Ctrl+C to stop\n")
            backend_dir = PROJECT_ROOT / "backend"
            subprocess.run(
                "python -m uvicorn app.main:app --reload",
                shell=True,
                cwd=backend_dir
            )
    except KeyboardInterrupt:
        print("\n\nShutdown requested")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
