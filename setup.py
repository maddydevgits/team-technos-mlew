#!/usr/bin/env python3
"""
Setup script for AR Glasses Object Recognition System
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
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
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_dependencies():
    """Install required dependencies"""
    print("\n📦 Installing dependencies...")
    
    # Upgrade pip first
    if not run_command(f"{sys.executable} -m pip install --upgrade pip", "Upgrading pip"):
        return False
    
    # Install requirements
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing requirements"):
        return False
    
    return True

def test_installation():
    """Test if the installation works"""
    print("\n🧪 Testing installation...")
    
    # Test imports
    try:
        import cv2
        import numpy as np
        import pyttsx3
        from ultralytics import YOLO
        print("✅ All required packages imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    # Test camera access
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✅ Camera access test passed")
            cap.release()
        else:
            print("⚠️  Camera not detected - make sure your camera is connected")
    except Exception as e:
        print(f"⚠️  Camera test failed: {e}")
    
    # Test TTS
    try:
        engine = pyttsx3.init()
        print("✅ Text-to-speech engine initialized successfully")
    except Exception as e:
        print(f"⚠️  TTS test failed: {e}")
    
    return True

def main():
    """Main setup function"""
    print("🚀 AR Glasses Object Recognition System Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Setup failed during dependency installation")
        sys.exit(1)
    
    # Test installation
    if not test_installation():
        print("\n⚠️  Setup completed with warnings")
    else:
        print("\n✅ Setup completed successfully!")
    
    print("\n🎉 You can now run the system with:")
    print("   python object_recognition.py")
    print("\n📖 For more information, see README.md")

if __name__ == "__main__":
    main()
