import numpy as np

# A very lightweight tracker based on centroid distance if ByteTrack dependencies fail,
# or we can use Ultralytics built-in tracking for extreme simplicity.
# We will use Ultralytics built-in ByteTrack wrapper because it is highly robust and requires minimal setup.

class PersonTracker:
    def __init__(self):
        """
        Initializes the tracking module.
        Since Ultralytics YOLOv8 has built-in tracking (like ByteTrack/DeepSORT),
        we can leverage their Tracker engine, but for full modular control, 
        we will maintain a history dictionary here to track states across frames.
        """
        # Dictionary to keep history of tracked IDs: {track_id: [(x, y), (x, y), ...]}
        self.track_history = {}

    def update_history(self, track_id, center_x, center_y, max_history=30):
        """
        Maintains a trailing history of coordinates for each tracked person.
        Useful for calculating speed, drawing trails, and loitering.
        """
        if track_id not in self.track_history:
            self.track_history[track_id] = []
            
        self.track_history[track_id].append((center_x, center_y))
        
        # Keep only the latest `max_history` points
        if len(self.track_history[track_id]) > max_history:
            self.track_history[track_id].pop(0)

    def clean_old_tracks(self, active_track_ids):
        """
        Removes IDs from history if they are no longer in the active frame 
        to prevent memory leaks.
        """
        inactive_ids = [tid for tid in self.track_history.keys() if tid not in active_track_ids]
        for tid in inactive_ids:
            del self.track_history[tid]
