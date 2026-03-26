import cv2
import numpy as np
import collections
import urllib.request
import os
import config

# Note: We are using a simplified frame differencing/optical flow heuristic 
# as a lightweight placeholder for a full 3D-CNN (which is often too heavy for real-time without GPU).
# If a full deep learning model is required (like MobileNetV2-LSTM), it requires keras/tensorflow 
# which is a significant dependency addition. We will implement a robust motion-energy heuristic 
# that simulates violence detection by looking for explosive, chaotic movement across the frame history.

class ActionRecognizer:
    def __init__(self):
        """
        Maintains a rolling queue of grayscale frames.
        Analyzes the sequence for high-frequency "explosive" movements common in fights/struggles.
        """
        self.frame_queue = collections.deque(maxlen=config.SEQUENCE_LENGTH)
        self.violence_score = 0.0
        self.running_diff_sum = 0.0
        self.diff_queue = collections.deque(maxlen=config.SEQUENCE_LENGTH - 1)

    def download_model(self):
        # Placeholder if we were to download an actual .h5 weights file
        pass

    def update(self, frame):
        """
        Add a new frame to the ongoing sequence queue.
        Calculates motion energy to estimate violent/anomalous action.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if len(self.frame_queue) > 0:
            diff = cv2.absdiff(self.frame_queue[-1], gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            
            # Divide by FRAME_SKIP because skipping frames creates artificially 
            # large differences between the sampled frames. We normalize it back.
            movement_pixels = (np.sum(thresh) / 255.0) / float(getattr(config, 'FRAME_SKIP', 1))
            
            if len(self.diff_queue) == self.diff_queue.maxlen:
                self.running_diff_sum -= self.diff_queue[0]
                
            self.diff_queue.append(movement_pixels)
            self.running_diff_sum += movement_pixels
            
        self.frame_queue.append(gray)

    def check_violence(self):
        """
        Analyzes the current frame sequence for chaotic movement.
        Returns a boolean True if violence/struggle is suspected.
        """
        if len(self.frame_queue) < config.SEQUENCE_LENGTH:
            return False, 0.0

        # Calculate average pixel intensity difference across the sequence in O(1)
        avg_movement_per_frame = self.running_diff_sum / float(config.SEQUENCE_LENGTH)
        
        # Total pixels in a frame
        total_area = self.frame_queue[0].shape[0] * self.frame_queue[0].shape[1]
        
        # Calculate percentage of the screen that is moving aggressively
        # "Violence" often involves large, rapid changes in body positioning
        # We simulate a "score"
        self.violence_score = (avg_movement_per_frame / total_area) * 100.0

        # Heuristic: If more than X% of the area is in rapid chaotic motion across 30 frames
        # we flag it as an anomalous/violent event
        is_violent = self.violence_score > (config.VIOLENCE_CONF_THRESHOLD * 5.0) # Scaled heuristic

        return is_violent, self.violence_score
