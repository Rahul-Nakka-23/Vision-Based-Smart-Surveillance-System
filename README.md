# Vision Based Autonomous Surveillance System using Deep Learning

A complete end-to-end Python pipeline using PyTorch, YOLOv8, and OpenCV for real-time human detection, object tracking, advanced behavior analytics, weapon detection, and a Streamlit dashboard.

## Features

1. **Human Detection & Tracking**: Uses Ultralytics YOLOv8 (Medium model) for detection and ByteTrack tracing to maintain identities across frames.
2. **Behavior Analytics**:
   * **Intrusion**: Detects people crossing into user-drawn Regions of Interest (ROI).
   * **Loitering**: Flags individuals staying inside the ROI over a configurable threshold.
   * **Speeding (Abnormal Motion)**: Highlights individuals moving faster than threshold limits.
   * **Overcrowding**: Signals when the number of people inside the ROI exceeds limits.
3. **Advanced Detection**:
   * **Violence & Fight Recognition**: An optical heuristic engine (`action_recognizer.py`) flags explosive, chaotic frame-sequence movements indicating a struggle or fight.
   * **Weapon Detection**: Scans and isolates potential threats (like knives and scissors) using COCO dataset mappings.
4. **Alert Dashboard**: Logs events to CSV alongside snapshot captures, browsable via a Streamlit web interface.
5. **Interactive ROI**: Draw monitoring polygons directly onto the livestream feed using Mouse Clicks.

## Project Structure

```text
smart_surveillance/
│── main.py              # Main application loop, OpenCV visualization
│── detector.py          # YOLOv8 setup & human/weapon filtering
│── tracker.py           # Track histories & coordinates trail maintenance
│── behavior.py          # Geometric math for ROI & time/speed calculations
│── action_recognizer.py # Optical queue heuristic for sequence violence detection
│── alerts.py            # CSV logging, snapshots, sound alerts
│── config.py            # Global thresholds, model strings, and paths
│── dashboard/         
│   └── app.py           # Streamlit visualizer for alerts/events
│── models/              # Target path for YOLO .pt weights
│── outputs/             # Where events.csv and snapshots/ are saved
│── requirements.txt   
│── README.md          
```

## Setup & Installation Instructions

This project requires Python 3.8+ and optionally Nvidia CUDA if you want GPU acceleration.

1. **Clone/Navigate to Project:**
   ```bash
   cd "smart survelliance"
   ```

2. **Install Dependencies:**
   Install requirements via pip.
   ```bash
   pip install -r requirements.txt
   ```

3. **Provide a Video Source:**
   Place any `.mp4` video (e.g., `videoplayback.mp4`) into the main project directory.

## Step-by-Step Execution Guide

### 1. Configure the system
Open `config.py` in your editor. Ensure `VIDEO_SOURCE` is set to your preferred input:
- `0` for webcam
- `"videoplayback.mp4"` for local file
- `"rtsp://admin:pass@ip..."` for IP Camera.

You can also adjust advanced thresholds like `LOITERING_TIME_THRESHOLD`, `OVERCROWDING_THRESHOLD`, and `VIOLENCE_CONF_THRESHOLD`.

### 2. Start the Application Feed
Run the detection pipeline script:
```bash
python main.py
```
*(Note: On the first run, the system will download the YOLOv8m weights which may take a few seconds).*

### 3. Draw the Region of Interest (ROI)
When the window opens, the video will be paused on the very first frame.
- **Left Click** sequentially to place dots mapping the corners of your monitored zone.
- **Right Click** to finish the polygon and start the video engine.
- **Middle Click** to clear dots if you mess up.

**Note**: You can press `q` on your keyboard at any time while the window is focused to exit.

### 4. Open the Dashboard
Open a new terminal tab (leave the `main.py` pipeline running).
Navigate to the project and start Streamlit:
```bash
streamlit run dashboard/app.py
```
This will open a local webserver (typically `http://localhost:8501`) where you can see the captured KPI events (including Violences and Intrusions) and associated alert image snapshots updating live.
