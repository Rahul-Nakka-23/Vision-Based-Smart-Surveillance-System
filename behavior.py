import cv2
import math
import time
import config

class BehaviorAnalyzer:
    def __init__(self):
        # track_id : timestamp (float)
        self.roi_entry_times = {}

    def is_inside_roi(self, x, y, roi_polygon):
        """
        Check if a point (x,y) is inside a given polygon using ray casting algorithm (OpenCV pointPolygonTest).
        roi_polygon should be a numpy array of shape (N, 1, 2).
        If roi_polygon is None or empty, assume we are not checking ROI.
        """
        if roi_polygon is None or len(roi_polygon) < 3:
            return False
            
        # Returns +1 if inside, -1 if outside, 0 if on edge
        result = cv2.pointPolygonTest(roi_polygon, (float(x), float(y)), measureDist=False)
        return result >= 0

    def check_intrusion(self, center_id_list, roi_polygon):
        """
        center_id_list: list of tuples (track_id, center_x, center_y)
        Returns: integer count of people currently inside the ROI
        """
        inside_count = 0
        inside_ids = []
        for track_id, cx, cy in center_id_list:
            if self.is_inside_roi(cx, cy, roi_polygon):
                inside_count += 1
                inside_ids.append(track_id)
        
        return inside_count, inside_ids

    def check_loitering(self, inside_ids):
        """
        inside_ids: list of int track_ids that are currently inside the ROI
        Returns list of track_ids that have been inside longer than LOITERING_TIME_THRESHOLD.
        """
        current_time = time.time()
        loitering_ids = []
        
        # Record newly entered IDs
        for tid in inside_ids:
            if tid not in self.roi_entry_times:
                self.roi_entry_times[tid] = current_time
            else:
                elapsed_time = current_time - self.roi_entry_times[tid]
                if elapsed_time > config.LOITERING_TIME_THRESHOLD:
                    loitering_ids.append(tid)

        # Cleanup left IDs
        keys_to_remove = [k for k in self.roi_entry_times.keys() if k not in inside_ids]
        for k in keys_to_remove:
            del self.roi_entry_times[k]

        return loitering_ids

    def check_speed(self, history_tracker, fps):
        """
        history_tracker: tracker.PersonTracker instance
        fps: estimated current frames per second (for time delta calculation)
        Returns list of track_ids that are moving faster than threshold.
        """
        if fps <= 0:
            return []
            
        fast_ids = []
        for track_id, points in history_tracker.track_history.items():
            if len(points) >= 5: # Need enough points to gauge speed accurately
                p1 = points[-5]  # Point 5 frames ago
                p2 = points[-1]  # Latest point
                
                # Euclidean distance in pixels
                distance = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                
                # Distance over 5 frames. Time elapsed = 5 / fps
                time_elapsed = 5.0 / (fps + 1e-5)
                speed_px_per_sec = distance / time_elapsed
                
                if speed_px_per_sec > config.ABNORMAL_SPEED_THRESHOLD:
                    fast_ids.append(track_id)
                    
        return fast_ids
