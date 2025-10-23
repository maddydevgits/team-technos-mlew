#!/usr/bin/env python3
"""
Enhanced AR Glasses Object Recognition System with Depth Camera Support
Uses YOLO for object detection, depth cameras for accurate distance measurement,
and text-to-speech for audio feedback
"""

import cv2
import numpy as np
import pyttsx3
import time
import threading
from ultralytics import YOLO
from collections import defaultdict
import argparse
import sys
import math
from typing import Dict, List, Tuple, Optional

class EnhancedARGlassesObjectRecognition:
    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.5, announcement_delay=2.0, 
                 continuous_mode=True, enable_distance=True, use_depth_camera=False):
        """
        Initialize the Enhanced AR Glasses Object Recognition System
        
        Args:
            model_path (str): Path to YOLO model file
            confidence_threshold (float): Minimum confidence for object detection
            announcement_delay (float): Delay between announcements in seconds
            continuous_mode (bool): Run continuously without user interaction
            enable_distance (bool): Enable distance estimation for objects
            use_depth_camera (bool): Use depth camera for accurate distance measurement
        """
        self.confidence_threshold = confidence_threshold
        self.announcement_delay = announcement_delay
        self.last_announcement_time = 0
        self.detected_objects = defaultdict(int)
        self.continuous_mode = continuous_mode
        self.enable_distance = enable_distance
        self.use_depth_camera = use_depth_camera
        self.running = True
        
        # Distance estimation parameters
        self.camera_focal_length = 525.0  # Approximate focal length for typical webcam
        self.known_object_sizes = {
            'person': 1.7,  # Average height in meters
            'car': 4.5,     # Average length in meters
            'bicycle': 1.8, # Average length in meters
            'motorcycle': 2.0,
            'bus': 12.0,
            'truck': 8.0,
            'chair': 0.9,
            'table': 1.2,
            'laptop': 0.35,
            'cell phone': 0.15,
            'bottle': 0.25,
            'cup': 0.12,
            'book': 0.25,
            'tv': 1.0,
            'refrigerator': 1.8,
            'microwave': 0.5,
            'oven': 0.6,
            'sink': 0.8,
            'toilet': 0.7,
            'bed': 2.0,
            'couch': 2.1,
            'dining table': 1.5,
            'potted plant': 0.8,
            'clock': 0.3,
            'vase': 0.25,
            'scissors': 0.15,
            'teddy bear': 0.3,
            'hair drier': 0.25,
            'toothbrush': 0.2
        }
        
        # Initialize YOLO model
        print("Loading YOLO model...")
        try:
            self.model = YOLO(model_path)
            print(f"YOLO model loaded successfully: {model_path}")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("Downloading default YOLOv8n model...")
            self.model = YOLO('yolov8n.pt')
        
        # Initialize text-to-speech engine
        print("Initializing text-to-speech engine...")
        self.tts_engine = pyttsx3.init()
        
        # Configure TTS settings
        voices = self.tts_engine.getProperty('voices')
        if voices:
            # Try to use a female voice if available
            for voice in voices:
                if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
        
        # Set speech rate and volume
        self.tts_engine.setProperty('rate', 150)  # Speed of speech
        self.tts_engine.setProperty('volume', 0.9)  # Volume level (0.0 to 1.0)
        
        # Initialize cameras
        self.rgb_cap = None
        self.depth_cap = None
        self.setup_cameras()
        
        # COCO class names for better object descriptions
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
            'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        print("Enhanced AR Glasses Object Recognition System initialized successfully!")
    
    def setup_cameras(self):
        """Setup RGB and depth cameras for AR glasses"""
        print("Setting up cameras...")
        
        # Setup RGB camera
        for camera_index in range(5):
            cap = cv2.VideoCapture(camera_index)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    self.rgb_cap = cap
                    print(f"RGB camera found at index {camera_index}")
                    break
                cap.release()
        
        if self.rgb_cap is None:
            print("No RGB camera found. Please check your camera connection.")
            sys.exit(1)
        
        # Setup depth camera if requested
        if self.use_depth_camera:
            print("Attempting to setup depth camera...")
            # Try Intel RealSense or similar depth cameras
            try:
                import pyrealsense2 as rs
                self.pipeline = rs.pipeline()
                config = rs.config()
                config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                self.pipeline.start(config)
                print("Intel RealSense depth camera initialized successfully")
            except ImportError:
                print("pyrealsense2 not available. Using monocular depth estimation instead.")
                self.use_depth_camera = False
            except Exception as e:
                print(f"Depth camera setup failed: {e}")
                print("Falling back to monocular distance estimation")
                self.use_depth_camera = False
        
        # Set camera properties for better performance
        self.rgb_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.rgb_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.rgb_cap.set(cv2.CAP_PROP_FPS, 30)
    
    def get_depth_distance(self, x1: int, y1: int, x2: int, y2: int) -> Optional[float]:
        """Get distance from depth camera"""
        if not self.use_depth_camera:
            return None
        
        try:
            import pyrealsense2 as rs
            frames = self.pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            
            if not depth_frame:
                return None
            
            # Get center point of bounding box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Get depth value at center point
            depth_value = depth_frame.get_distance(center_x, center_y)
            
            if depth_value > 0:
                return depth_value
            
        except Exception as e:
            print(f"Depth camera error: {e}")
        
        return None
    
    def estimate_distance(self, object_name: str, bbox_height: float, image_height: float, 
                         bbox_coords: Tuple[int, int, int, int] = None) -> Optional[float]:
        """
        Estimate distance to an object using bounding box size or depth camera
        
        Args:
            object_name (str): Name of the detected object
            bbox_height (float): Height of bounding box in pixels
            image_height (float): Height of the image in pixels
            bbox_coords (Tuple): Bounding box coordinates (x1, y1, x2, y2)
            
        Returns:
            Optional[float]: Estimated distance in meters, or None if unknown
        """
        if not self.enable_distance:
            return None
        
        # Try depth camera first if available
        if self.use_depth_camera and bbox_coords is not None:
            depth_distance = self.get_depth_distance(*bbox_coords)
            if depth_distance is not None:
                return depth_distance
        
        # Fall back to monocular estimation
        if object_name not in self.known_object_sizes:
            return None
        
        # Get known size of the object
        known_size = self.known_object_sizes[object_name]
        
        # Calculate distance using similar triangles
        # Distance = (Known Size * Focal Length) / (Pixel Size)
        pixel_size = bbox_height
        distance = (known_size * self.camera_focal_length) / pixel_size
        
        # Apply reasonable bounds (0.5m to 50m)
        distance = max(0.5, min(50.0, distance))
        
        return distance
    
    def format_distance(self, distance: float) -> str:
        """Format distance for speech output"""
        if distance < 1.0:
            return f"{int(distance * 100)} centimeters"
        elif distance < 10.0:
            return f"{distance:.1f} meters"
        else:
            return f"{int(distance)} meters"
    
    def speak_objects(self, objects_info: Dict[str, Dict]) -> None:
        """Convert detected objects to speech with distance information"""
        if not objects_info:
            return
        
        # Create a natural language description
        descriptions = []
        for obj_name, obj_data in objects_info.items():
            count = obj_data.get('count', 1)
            distance = obj_data.get('distance')
            
            if count == 1:
                obj_desc = f"one {obj_name}"
            else:
                obj_desc = f"{count} {obj_name}s"
            
            # Add distance information if available
            if distance is not None:
                distance_str = self.format_distance(distance)
                obj_desc += f" at {distance_str}"
            
            descriptions.append(obj_desc)
        
        if len(descriptions) == 1:
            message = f"I can see {descriptions[0]}"
        elif len(descriptions) == 2:
            message = f"I can see {descriptions[0]} and {descriptions[1]}"
        else:
            message = f"I can see {', '.join(descriptions[:-1])}, and {descriptions[-1]}"
        
        print(f"Speaking: {message}")
        
        # Use threading to avoid blocking the main loop
        def speak():
            self.tts_engine.say(message)
            self.tts_engine.runAndWait()
        
        speech_thread = threading.Thread(target=speak)
        speech_thread.daemon = True
        speech_thread.start()
    
    def process_frame(self, frame):
        """Process a single frame for object detection with distance estimation"""
        # Run YOLO detection
        results = self.model(frame, conf=self.confidence_threshold)
        
        # Extract detected objects with distance information
        current_objects = defaultdict(lambda: {'count': 0, 'distances': []})
        image_height = frame.shape[0]
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get class ID and confidence
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    if confidence >= self.confidence_threshold:
                        # Get class name
                        if class_id < len(self.class_names):
                            object_name = self.class_names[class_id]
                            
                            # Get bounding box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            bbox_height = y2 - y1
                            bbox_coords = (int(x1), int(y1), int(x2), int(y2))
                            
                            # Estimate distance
                            distance = self.estimate_distance(object_name, bbox_height, image_height, bbox_coords)
                            
                            # Update object data
                            current_objects[object_name]['count'] += 1
                            if distance is not None:
                                current_objects[object_name]['distances'].append(distance)
        
        # Calculate average distance for each object type
        processed_objects = {}
        for obj_name, obj_data in current_objects.items():
            distances = obj_data['distances']
            avg_distance = sum(distances) / len(distances) if distances else None
            processed_objects[obj_name] = {
                'count': obj_data['count'],
                'distance': avg_distance
            }
        
        return processed_objects, results
    
    def draw_detections(self, frame, results, objects_info=None):
        """Draw bounding boxes and labels on frame with distance information"""
        annotated_frame = frame.copy()
        image_height = frame.shape[0]
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # Get class ID and confidence
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    if confidence >= self.confidence_threshold:
                        # Get class name
                        if class_id < len(self.class_names):
                            object_name = self.class_names[class_id]
                            
                            # Calculate distance for this specific detection
                            bbox_height = y2 - y1
                            bbox_coords = (x1, y1, x2, y2)
                            distance = self.estimate_distance(object_name, bbox_height, image_height, bbox_coords)
                            
                            # Draw bounding box
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            
                            # Create label with distance information
                            label = f"{object_name}: {confidence:.2f}"
                            if distance is not None:
                                distance_str = self.format_distance(distance)
                                label += f" ({distance_str})"
                            
                            # Draw label background
                            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                                        (x1 + label_size[0], y1), (0, 255, 0), -1)
                            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return annotated_frame
    
    def run(self, show_video=True):
        """Main application loop with continuous operation"""
        print("Starting Enhanced AR Glasses Object Recognition System...")
        if self.continuous_mode:
            print("Running in continuous mode - system will run automatically")
            print("Press 'q' to quit, 's' to speak current objects, 'r' to reset detection history")
        else:
            print("Press 'q' to quit, 's' to speak current objects, 'r' to reset detection history")
        
        print("Additional controls:")
        print("  'd' - Toggle distance estimation")
        print("  'c' - Toggle continuous mode")
        
        try:
            while self.running:
                # Get frame from RGB camera
                ret, frame = self.rgb_cap.read()
                if not ret:
                    print("Failed to read frame from RGB camera")
                    break
                
                # Process frame for object detection
                current_objects, results = self.process_frame(frame)
                
                # Update detected objects history (simplified for continuous mode)
                if not self.continuous_mode:
                    for obj_name, obj_data in current_objects.items():
                        self.detected_objects[obj_name] += obj_data['count']
                
                # Check if it's time to announce objects
                current_time = time.time()
                if current_time - self.last_announcement_time >= self.announcement_delay:
                    if current_objects:
                        self.speak_objects(current_objects)
                        self.last_announcement_time = current_time
                
                # Draw detections on frame
                if show_video:
                    annotated_frame = self.draw_detections(frame, results, current_objects)
                    
                    # Add status information
                    status_text = f"Objects detected: {len(current_objects)}"
                    if self.enable_distance:
                        distance_method = "Depth Camera" if self.use_depth_camera else "Monocular"
                        status_text += f" | Distance: {distance_method}"
                    cv2.putText(annotated_frame, status_text, (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Add mode information
                    mode_text = "Continuous Mode" if self.continuous_mode else "Interactive Mode"
                    cv2.putText(annotated_frame, mode_text, (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Show frame
                    cv2.imshow('Enhanced AR Glasses Object Recognition', annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                    break
                elif key == ord('s'):
                    # Speak current objects immediately
                    if current_objects:
                        self.speak_objects(current_objects)
                    else:
                        print("No objects detected currently")
                elif key == ord('r'):
                    # Reset detection history
                    self.detected_objects.clear()
                    print("Detection history reset")
                elif key == ord('d'):
                    # Toggle distance estimation
                    self.enable_distance = not self.enable_distance
                    status = "ON" if self.enable_distance else "OFF"
                    print(f"Distance estimation {status}")
                elif key == ord('c'):
                    # Toggle continuous mode
                    self.continuous_mode = not self.continuous_mode
                    status = "ON" if self.continuous_mode else "OFF"
                    print(f"Continuous mode {status}")
        
        except KeyboardInterrupt:
            print("\nShutting down...")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.rgb_cap:
            self.rgb_cap.release()
        
        if self.use_depth_camera:
            try:
                import pyrealsense2 as rs
                self.pipeline.stop()
            except:
                pass
        
        cv2.destroyAllWindows()
        print("Cleanup completed")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Enhanced AR Glasses Object Recognition System')
    parser.add_argument('--model', default='yolov8n.pt', 
                       help='Path to YOLO model file (default: yolov8n.pt)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for object detection (default: 0.5)')
    parser.add_argument('--delay', type=float, default=2.0,
                       help='Delay between announcements in seconds (default: 2.0)')
    parser.add_argument('--no-video', action='store_true',
                       help='Run without showing video window')
    parser.add_argument('--no-continuous', action='store_true',
                       help='Disable continuous mode (default: continuous mode enabled)')
    parser.add_argument('--no-distance', action='store_true',
                       help='Disable distance estimation (default: distance estimation enabled)')
    parser.add_argument('--depth-camera', action='store_true',
                       help='Enable depth camera for accurate distance measurement')
    
    args = parser.parse_args()
    
    # Create and run the Enhanced AR Glasses system
    ar_system = EnhancedARGlassesObjectRecognition(
        model_path=args.model,
        confidence_threshold=args.confidence,
        announcement_delay=args.delay,
        continuous_mode=not args.no_continuous,
        enable_distance=not args.no_distance,
        use_depth_camera=args.depth_camera
    )
    
    ar_system.run(show_video=not args.no_video)

if __name__ == "__main__":
    main()
