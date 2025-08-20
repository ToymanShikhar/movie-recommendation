#!/usr/bin/env python3
"""
Setup script for the Movie Recommendation Chatbot.
"""
import os
import sys
import subprocess
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True


def get_python_command():
    """Get the correct Python command to use."""
    # Try python3 first, then python
    for cmd in ['python3', 'python']:
        try:
            result = subprocess.run([cmd, '--version'], capture_output=True, text=True)
            if result.returncode == 0:
                return cmd
        except FileNotFoundError:
            continue
    return None

def install_dependencies():
    """Install Python dependencies."""
    # Activate virtual environment and install dependencies
    if os.name != 'nt':  # Unix/Linux/Mac
        activate_script = "source venv/bin/activate && pip install -r requirements.txt"
        return run_command(activate_script, "Installing dependencies")
    else:  # Windows
        activate_script = "venv\\Scripts\\activate && pip install -r requirements.txt"
        return run_command(activate_script, "Installing dependencies")

def main():
    """Main setup function."""
    print("🚀 Setting up Movie Recommendation Chatbot...")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create virtual environment if not exists
    venv_path = Path("venv")
    if not venv_path.exists():
        print("📦 Creating virtual environment...")
        python_cmd = get_python_command()
        if not python_cmd:
            print("❌ Python command not found. Please install Python 3.8+")
            sys.exit(1)
        
        if not run_command(f"{python_cmd} -m venv venv", "Creating virtual environment"):
            sys.exit(1)
        print("✅ Virtual environment created")
    else:
        print("✅ Virtual environment already exists")
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed!")
    print("\n1. Start the application:")
    print("   source venv/bin/activate && python -m uvicorn app.main:app --reload")
    print("\n2. Access the application:")
    print("   - API Documentation: http://localhost:8000/docs")
    print("   - Chat Interface: http://localhost:8000/chat-interface")
    print("   - Health Check: http://localhost:8000/health")

if __name__ == "__main__":
    main()
