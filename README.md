# AR Glasses Object Recognition System

An intelligent object recognition system designed for AR glasses to assist blind users by detecting objects in their environment and providing audio feedback through text-to-speech.

## Features

- **Real-time Object Detection**: Uses YOLOv8 for fast and accurate object detection
- **Audio Feedback**: Converts detected objects to speech using text-to-speech
- **AR Glasses Compatible**: Designed to work with camera-equipped AR glasses
- **Distance Estimation**: Provides distance information for detected objects
- **Depth Camera Support**: Optional Intel RealSense integration for accurate distance measurement
- **Continuous Operation**: Runs continuously without user interaction
- **Customizable Settings**: Adjustable confidence thresholds and announcement delays
- **Multiple Camera Support**: Automatically detects available cameras
- **Natural Language Descriptions**: Provides human-friendly object descriptions with distance info

## Requirements

- Python 3.8 or higher
- Camera (built-in or external)
- Audio output device (speakers or headphones)
- Internet connection (for initial YOLO model download)

## Installation

1. **Clone or download this project**
   ```bash
   cd /path/to/your/project
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```bash
   python object_recognition.py --help
   ```

## Usage

### Basic Usage
```bash
# Standard version with monocular distance estimation
python object_recognition.py

# Enhanced version with depth camera support
python enhanced_object_recognition.py
```

### Advanced Usage
```bash
# Use a different YOLO model
python object_recognition.py --model yolov8s.pt

# Adjust confidence threshold (0.0 to 1.0)
python object_recognition.py --confidence 0.7

# Change announcement delay (in seconds)
python object_recognition.py --delay 3.0

# Run without video window (for headless operation)
python object_recognition.py --no-video

# Disable continuous mode (interactive mode)
python object_recognition.py --no-continuous

# Disable distance estimation
python object_recognition.py --no-distance

# Enable depth camera for accurate distance measurement
python enhanced_object_recognition.py --depth-camera
```

### Keyboard Controls
- **'q'**: Quit the application
- **'s'**: Speak current detected objects immediately
- **'r'**: Reset detection history
- **'d'**: Toggle distance estimation on/off
- **'c'**: Toggle continuous mode on/off (enhanced version only)

## How It Works

1. **Camera Capture**: The system captures video from your RGB camera (and depth camera if available)
2. **Object Detection**: YOLO analyzes each frame to detect objects with confidence scores
3. **Distance Estimation**: Calculates distance to objects using:
   - Depth camera data (if Intel RealSense is available)
   - Monocular depth estimation using known object sizes
4. **Audio Processing**: Detected objects are converted to natural language with distance information
5. **Speech Output**: Text-to-speech engine announces objects like "I can see one person at 2.5 meters and two chairs at 1.8 meters"
6. **Continuous Operation**: Runs automatically, providing regular updates about the environment

## Supported Objects

The system can detect 80 different object categories including:
- People and animals (person, dog, cat, etc.)
- Vehicles (car, bicycle, motorcycle, etc.)
- Furniture (chair, table, bed, etc.)
- Electronics (laptop, phone, TV, etc.)
- Food items (apple, banana, pizza, etc.)
- And many more!

## Customization

### Adjusting Speech Settings
You can modify the text-to-speech settings in the `ARGlassesObjectRecognition` class:

```python
# Change speech rate (words per minute)
self.tts_engine.setProperty('rate', 150)

# Change volume (0.0 to 1.0)
self.tts_engine.setProperty('volume', 0.9)
```

### Adding Custom Object Descriptions
Modify the `class_names` list to provide more descriptive names for detected objects.

## Troubleshooting

### Camera Issues
- **No camera detected**: Make sure your camera is connected and not being used by other applications
- **Poor video quality**: Adjust camera settings or lighting conditions

### Audio Issues
- **No speech output**: Check your audio device settings and volume
- **Speech too fast/slow**: Adjust the `rate` property in the TTS engine

### Performance Issues
- **Slow detection**: Try using a smaller YOLO model (yolov8n.pt) or reduce video resolution
- **High CPU usage**: Close other applications or reduce the confidence threshold

## Technical Details

- **YOLO Model**: Uses Ultralytics YOLOv8 for object detection
- **Text-to-Speech**: Uses pyttsx3 for cross-platform speech synthesis
- **Camera**: Uses OpenCV for video capture
- **Performance**: Optimized for real-time processing on standard hardware

## Safety Considerations

- **Audio Volume**: Ensure audio output is at a comfortable level for the user
- **Battery Life**: Continuous camera and processing usage will drain battery quickly
- **Privacy**: The system processes video locally and does not send data to external servers

## Future Enhancements

- Distance estimation for detected objects
- Obstacle detection and warnings
- Integration with GPS for location-based assistance
- Custom object training for specific environments
- Voice commands for system control

## License

This project is open source and available under the MIT License.

## Support

For issues or questions, please check the troubleshooting section or create an issue in the project repository.
