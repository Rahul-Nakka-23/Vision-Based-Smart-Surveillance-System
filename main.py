import cv2
import numpy as np
import time
import argparse

import config
from detector import PersonDetector
from tracker import PersonTracker
from behavior import BehaviorAnalyzer
from alerts import AlertManager
from action_recognizer import ActionRecognizer

# --- Global variables for OpenCV Mouse Callback ---
drawing_roi = False
roi_points = []
done_drawing_roi = False

def draw_roi_callback(event, x, y, flags, param):
    global drawing_roi, roi_points, done_drawing_roi
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing_roi = True
        roi_points.append((x, y))
        print(f"ROI Point Added: ({x}, {y})")
        
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Finish drawing
        done_drawing_roi = True
        drawing_roi = False
        print("Finished drawing ROI.")
        
    elif event == cv2.EVENT_MBUTTONDOWN:
        # Clear ROI
        roi_points.clear()
        done_drawing_roi = False
        print("Cleared ROI.")

def process_stream(source):
    global roi_points, done_drawing_roi
    
    # Initialize Core Modules
    detector = PersonDetector()
    tracker_history = PersonTracker()
    behavior = BehaviorAnalyzer()
    alert_mgr = AlertManager()
    action_recognizer = ActionRecognizer()
    
    # Initialize Video Capture
    # If source is a digit, open webcam
    if str(source).isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
        
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    # Create resizable window for ROI drawing
    window_name = "Autonomous Surveillance System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, draw_roi_callback)
    
    # Let user draw ROI on first frame
    ret, initial_frame = cap.read()
    if not ret:
        print("Error: Could not read first frame.")
        return

    print("--- Instruction ---")
    print("Left Click to add points to the Region of Interest (ROI) polygon.")
    print("Right Click to complete the polygon and start the system.")
    print("Middle Click to clear the polygon.")
    print("Press 'q' at any time to exit.")
    
    while not done_drawing_roi:
        temp_frame = initial_frame.copy()
        
        # Display instructions
        cv2.putText(temp_frame, "Draw ROI: Left-Click to add points, Right-Click to finish.", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw current points
        if len(roi_points) > 0:
            pts = np.array(roi_points, np.int32).reshape((-1, 1, 2))
            # Just lines for ongoing drawing
            cv2.polylines(temp_frame, [pts], isClosed=False, color=config.COLOR_ROI, thickness=2)
            for p in roi_points:
                cv2.circle(temp_frame, p, 4, (0, 255, 0), -1)
                
        cv2.imshow(window_name, temp_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return
            
    roi_polygon = np.array(roi_points, np.int32).reshape((-1, 1, 2)) if len(roi_points) >= 3 else None
    
    # Reset video to start (for video files)
    if not str(source).isdigit() and hasattr(cv2, 'CAP_PROP_POS_FRAMES'):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # FPS Calculation Variables
    prev_time = time.time()
    frame_count = 0
    last_annotated_frame = None
    
    print("Starting Main Loop...")
    
    # Pre-compute ROI scaling for Optimization 2 (Frame Resizing)
    if roi_polygon is not None:
        orig_h, orig_w = initial_frame.shape[:2]
        new_w, new_h = config.RESIZE_DIM
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h
        
        # Scale the ROI coordinates down so they match the resized frame
        roi_polygon_scaled = roi_polygon.copy()
        for pt in roi_polygon_scaled:
            pt[0][0] = int(pt[0][0] * scale_x)
            pt[0][1] = int(pt[0][1] * scale_y)
    else:
        roi_polygon_scaled = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream.")
            break
            
        # Optimization 2: Resize frame before processing
        frame = cv2.resize(frame, config.RESIZE_DIM)
        frame_count += 1
        
        # Optimization 1: Frame Skipping
        if config.FRAME_SKIP > 1 and frame_count % config.FRAME_SKIP != 0:
            if last_annotated_frame is not None:
                cv2.imshow(window_name, last_annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            continue
            
        # 1. Detection & Tracking using YOLOv8 built-in tracking module 
        # Classes: 0 (Person), 43 (Knife), 76 (Scissors)
        results = detector.model.track(frame, persist=True, classes=[0, 43, 76], conf=config.CONFIDENCE_THRESHOLD, verbose=False)
        
        # Current frame FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        annotated_frame = frame.copy()
        current_ids = []
        center_ids = []
        
        # Parse Tracking Results
        if results and results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.int().cpu().numpy() # Get class IDs
            
            for box, track_id, conf, class_id in zip(boxes, track_ids, confs, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # If it's a weapon (43=Knife, 76=Scissors)
                if class_id in [43, 76]:
                    label = "Knife" if class_id == 43 else "Scissors/Weapon"
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(annotated_frame, f"THREAT: {label}", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    alert_mgr.log_event(frame, "Weapon_Detected", track_id, f"Found {label}")
                    continue # Don't track weapons like people
                
                # Only run behavior tracking on people (class 0)
                if class_id == 0:
                    tracker_history.update_history(track_id, cx, cy)
                    current_ids.append(track_id)
                    center_ids.append((track_id, cx, cy))
                    
                    # Draw Box and ID
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), config.COLOR_BBOX, 2)
                    cv2.putText(annotated_frame, f"ID: {track_id}", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_TEXT, 2)

                    # Draw trail
                    trail_points = tracker_history.track_history[track_id]
                    for i in range(1, len(trail_points)):
                        cv2.line(annotated_frame, trail_points[i - 1], trail_points[i], (0, 255, 255), 2)

        tracker_history.clean_old_tracks(current_ids)

        # 2a. Violence & Action Recognition
        # We pass the full frame to the sequence analyzer
        action_recognizer.update(frame)
        is_violent, violence_score = action_recognizer.check_violence()

        # 2b. Behavior Analytics
        # Pass the SCALED roi_polygon so it matches YOLO's resized coordinate system
        inside_count, inside_ids = behavior.check_intrusion(center_ids, roi_polygon_scaled)
        loitering_ids = behavior.check_loitering(inside_ids)
        fast_ids = behavior.check_speed(tracker_history, fps)
        
        # 3. Handle Alerts & Visualizations
        alert_y_offset = 60
        
        # Overcrowding
        if inside_count > config.OVERCROWDING_THRESHOLD:
            cv2.putText(annotated_frame, f"ALERT: Overcrowding ({inside_count} > {config.OVERCROWDING_THRESHOLD})", 
                        (20, alert_y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_BBOX_ALERT, 2)
            alert_y_offset += 30
            alert_mgr.log_event(frame, "Overcrowding", -1, f"Count {inside_count}")
            
        # Loitering
        for tid in loitering_ids:
            cv2.putText(annotated_frame, f"ALERT: Loitering ID {tid}", (20, alert_y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_BBOX_ALERT, 2)
            alert_y_offset += 30
            alert_mgr.log_event(frame, "Loitering", tid, f"> {config.LOITERING_TIME_THRESHOLD}s")
            
        # Intrusion (Any presence in ROI that isn't already handled, optional to define exact bounds)
        # For this setup, we just log if they enter.
        for tid in inside_ids:
            # We log intrusion once per entry (handled inherently by cooldowns in alert_mgr, though we can be spammy if not careful)
            # Intrusion is just being in the ROI.
            alert_mgr.log_event(frame, "Intrusion", tid, "Entered ROI")
            
        # Abnormal Speed
        for tid in fast_ids:
            cv2.putText(annotated_frame, f"ALERT: Fast Movement ID {tid}", (20, alert_y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_BBOX_ALERT, 2)
            alert_y_offset += 30
            alert_mgr.log_event(frame, "Abnormal_Speed", tid, "Speed exceeded threshold")

        # Violence Alert
        if is_violent:
            # Flash the screen border red
            cv2.rectangle(annotated_frame, (0, 0), (annotated_frame.shape[1], annotated_frame.shape[0]), (0, 0, 255), 10)
            cv2.putText(annotated_frame, f"🛑 CRITICAL ALERT: POTENTIAL VIOLENCE DETECTED (Score: {violence_score:.1f})", 
                        (20, alert_y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            alert_y_offset += 40
            alert_mgr.log_event(frame, "Violence_Detected", -1, f"High optical chaotic movement, Score: {violence_score:.1f}")

        # 4. Draw overlays
        if roi_polygon_scaled is not None:
            # Draw semi-transparent ROI using the scaled polygon
            overlay = annotated_frame.copy()
            cv2.fillPoly(overlay, [roi_polygon_scaled], config.COLOR_ROI)
            cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)
            # Draw ROI border
            cv2.polylines(annotated_frame, [roi_polygon_scaled], True, config.COLOR_ROI, 2)

        # Draw Stats
        cv2.rectangle(annotated_frame, (0, 0), (350, 40), (0, 0, 0), -1)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f} | Tracking: {len(current_ids)} | In ROI: {inside_count}", 
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_TEXT, 2)

        # Show Output
        last_annotated_frame = annotated_frame
        cv2.imshow(window_name, annotated_frame)
        
        # Handle Keypress
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("System Shutdown.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous Surveillance System")
    parser.add_argument("--source", type=str, default=config.VIDEO_SOURCE, help="Video source (e.g., 0, video.mp4, rtsp://...)")
    args = parser.parse_args()
    
    process_stream(args.source)
