#!/usr/bin/env python3
"""
Demo script for AR Glasses Object Recognition System
This script provides a simple way to test the system with sample images
"""

import cv2
import numpy as np
import pyttsx3
from ultralytics import YOLO
import os
import sys

def create_sample_image():
    """Create a sample image with basic shapes for testing"""
    # Create a white background
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Draw some basic shapes to simulate objects
    # Rectangle (simulating a laptop)
    cv2.rectangle(img, (100, 150), (300, 250), (0, 0, 255), -1)
    cv2.putText(img, "Laptop", (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Circle (simulating a ball)
    cv2.circle(img, (450, 200), 50, (0, 255, 0), -1)
    cv2.putText(img, "Ball", (420, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Rectangle (simulating a bottle)
    cv2.rectangle(img, (200, 300), (250, 400), (255, 0, 0), -1)
    cv2.putText(img, "Bottle", (180, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    return img

def test_yolo_detection():
    """Test YOLO object detection"""
    print("🧪 Testing YOLO object detection...")
    
    try:
        # Load YOLO model
        model = YOLO('yolov8n.pt')
        print("✅ YOLO model loaded successfully")
        
        # Create sample image
        sample_img = create_sample_image()
        
        # Run detection
        results = model(sample_img, conf=0.5)
        
        # Process results
        detected_objects = {}
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    # Get class name (simplified for demo)
                    class_names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
                                 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
                                 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
                                 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
                                 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                                 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
                                 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
                                 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                                 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                                 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']
                    
                    if class_id < len(class_names):
                        object_name = class_names[class_id]
                        if object_name not in detected_objects:
                            detected_objects[object_name] = 0
                        detected_objects[object_name] += 1
        
        print(f"✅ Detection completed. Found {len(detected_objects)} object types:")
        for obj, count in detected_objects.items():
            print(f"   - {obj}: {count}")
        
        return detected_objects
        
    except Exception as e:
        print(f"❌ YOLO detection test failed: {e}")
        return {}

def test_text_to_speech():
    """Test text-to-speech functionality"""
    print("\n🔊 Testing text-to-speech...")
    
    try:
        engine = pyttsx3.init()
        
        # Configure TTS settings
        voices = engine.getProperty('voices')
        if voices:
            for voice in voices:
                if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
        
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 0.9)
        
        # Test speech
        test_message = "Hello! This is a test of the text-to-speech system for AR glasses."
        print(f"Speaking: {test_message}")
        
        engine.say(test_message)
        engine.runAndWait()
        
        print("✅ Text-to-speech test completed")
        return True
        
    except Exception as e:
        print(f"❌ Text-to-speech test failed: {e}")
        return False

def test_camera_access():
    """Test camera access"""
    print("\n📷 Testing camera access...")
    
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print("✅ Camera access test passed")
                print(f"   Frame size: {frame.shape[1]}x{frame.shape[0]}")
                cap.release()
                return True
            else:
                print("❌ Could not read frame from camera")
                cap.release()
                return False
        else:
            print("❌ Could not open camera")
            return False
            
    except Exception as e:
        print(f"❌ Camera test failed: {e}")
        return False

def main():
    """Main demo function"""
    print("🎯 AR Glasses Object Recognition System - Demo")
    print("=" * 50)
    
    # Test YOLO detection
    detected_objects = test_yolo_detection()
    
    # Test text-to-speech
    tts_success = test_text_to_speech()
    
    # Test camera access
    camera_success = test_camera_access()
    
    # Summary
    print("\n📊 Demo Summary:")
    print(f"   YOLO Detection: {'✅ Pass' if detected_objects else '❌ Fail'}")
    print(f"   Text-to-Speech: {'✅ Pass' if tts_success else '❌ Fail'}")
    print(f"   Camera Access: {'✅ Pass' if camera_success else '❌ Fail'}")
    
    if detected_objects and tts_success and camera_success:
        print("\n🎉 All tests passed! The system is ready to use.")
        print("   Run 'python object_recognition.py' to start the full system.")
    else:
        print("\n⚠️  Some tests failed. Please check the error messages above.")
        print("   You may still be able to use the system with limited functionality.")

if __name__ == "__main__":
    main()
