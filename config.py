import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
SNAPSHOTS_DIR = os.path.join(OUTPUTS_DIR, "snapshots")
CSV_LOG_PATH = os.path.join(OUTPUTS_DIR, "events.csv")

# Ensure output directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

# YOLOv8 Configuration (Detection)
# Standard COCO yolov8n.pt is often bad at detecting small weapons. 
# We'll use a slightly larger model or a specialized model if provided.
MODEL_NAME = "yolov8m.pt" # Upgrading from nano to medium for MUCH better object/weapon accuracy
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_NAME)
CONFIDENCE_THRESHOLD = 0.30 # Lower threshold slightly to catch partially obscured weapons

# Advanced Behavior / Violence Configuration
# We will use a lightweight MobileNetV2 based model for video sequence violence detection
ACTION_MODEL_NAME = "mobilenet_violence.h5" 
ACTION_MODEL_PATH = os.path.join(MODELS_DIR, ACTION_MODEL_NAME)
VIOLENCE_CONF_THRESHOLD = 0.75 # Confidence required to trigger a violence alert (0 to 1)
SEQUENCE_LENGTH = 16 # Number of frames to analyze at once for the action model

# Tracking Configuration (ByteTrack)
TRACKER_CONF_THRES = 0.25 # Threshold to keep track
TRACKER_IOU_THRES = 0.45

# Behavior Analysis Thresholds
LOITERING_TIME_THRESHOLD = 10.0 # Seconds a person needs to stay in ROI to be flagged as loitering
OVERCROWDING_THRESHOLD = 50     # Max number of people allowed in ROI
ABNORMAL_SPEED_THRESHOLD = 150 # Pixels per second (needs adjustment based on camera angle/depth)

# Video sources
# Set to 0 for webcam or provide an RTSP link or video file path
VIDEO_SOURCE = "videoplayback.mp4" 

# Colors (BGR for OpenCV)
COLOR_BBOX = (0, 255, 0)
COLOR_BBOX_ALERT = (0, 0, 255)
COLOR_TEXT = (255, 255, 255)
COLOR_ROI = (255, 0, 0) # Blue ROI polygon
