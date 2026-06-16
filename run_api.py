"""
Run the FastAPI server for the Churn Prediction API.

This script starts the FastAPI application using uvicorn.
The model must be trained first using train_model.py.
"""

import sys
import subprocess
from pathlib import Path

# Add root to path
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"

def main():
    """Start the FastAPI server."""
    # Check if model exists
    if not MODEL_PATH.exists():
        print("❌ Model not found! Please train the model first.")
        print("Run: python train_model.py")
        sys.exit(1)
    
    print("✅ Model found!")
    print("🚀 Starting FastAPI server...")
    print("📖 API Documentation will be available at: http://127.0.0.1:8000/docs")
    print("Press Ctrl+C to stop the server.\n")
    
    # Start uvicorn server
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--reload",
            ],
            cwd=str(ROOT),
        )
    except KeyboardInterrupt:
        print("\n\n⛔ Server stopped.")
        sys.exit(0)

if __name__ == "__main__":
    main()
