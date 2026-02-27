import os
import cv2
import csv
from datetime import datetime
import config
import threading

# Fallback sound option (winsound for Windows)
try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

class AlertManager:
    def __init__(self):
        """
        Handles saving alert logs to a CSV and capturing frames.
        Initializes CSV headers if the file does not exist.
        """
        # Ensure CSV exists with headers
        if not os.path.exists(config.CSV_LOG_PATH):
            with open(config.CSV_LOG_PATH, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Event_Type", "Track_ID", "Details", "Image_Path"])

        # To prevent spamming, we will keep a cooldown dict per (event_type, track_id)
        # Dictionary format: {(event_type, track_id): last_alert_time}
        self.alert_cooldowns = {}
        self.COOLDOWN_SECONDS = 5.0 # Wait 5 seconds before reporting the exact same event/id again

    def _play_alarm(self):
        if HAS_WINSOUND:
            # Play frequency 1000hz for 500ms asynchronously
            threading.Thread(target=winsound.Beep, args=(1000, 500)).start()
        else:
            print("[ALARM SOUND]")

    def log_event(self, frame, event_type, track_id, details=""):
        """
        Log event to CSV and save a snapshot if cooldown allows it.
        """
        current_time = datetime.now()
        current_timestamp = current_time.timestamp()
        
        key = (event_type, track_id)
        if key in self.alert_cooldowns:
            if (current_timestamp - self.alert_cooldowns[key]) < self.COOLDOWN_SECONDS:
                return # Skip logging, still in cooldown
                
        # Register new cooldown
        self.alert_cooldowns[key] = current_timestamp
        
        # Save snapshot
        timestamp_str = current_time.strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{event_type}_{timestamp_str}.jpg"
        filepath = os.path.join(config.SNAPSHOTS_DIR, filename)
        
        # We can annotate the frame slightly here if desired before saving
        cv2.imwrite(filepath, frame)
        
        # Write to CSV
        with open(config.CSV_LOG_PATH, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                current_time.strftime("%Y-%m-%d %H:%M:%S"),
                event_type,
                str(track_id),
                details,
                filepath
            ])
            
        # Console output
        print(f"🚨 ALERT! [{event_type}] ID:{track_id} | {details}")
        
        # Optional Alarm Trigger
        self._play_alarm()
