import cv2
import torch
from ultralytics import YOLO
import config

class PersonDetector:
    def __init__(self):
        """
        Initializes the YOLOv8 model for person detection.
        Downloads the model weights if they are not present locally.
        """
        print(f"Loading YOLO model from {config.MODEL_PATH}...")
        self.model = YOLO(config.MODEL_PATH)
        
        # Determine device (CPU vs CUDA)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if not config.MODEL_PATH.endswith('.onnx'):
            self.model.to(self.device)
        print(f"Model loaded on device: {self.device}")

    def detect(self, frame):
        """
        Runs inference on the provided frame.
        Filters out non-person/non-weapon objects.
        COCO Classes: 
        0: person
        43: knife
        47: apple (placeholder proxy if using base COCO to test)
        76: scissors
        For true weapon tracking, a custom YOLO model should replace yolov8n.pt.
        """
        results = self.model(frame, verbose=False)[0]
        
        detections = []
        # Target classes (0=person, 43=knife)
        target_classes = [0, 43, 76]

        for box in results.boxes:
            class_id = int(box.cls[0].item())
            
            if class_id in target_classes:
                conf = box.conf[0].item()
                if conf >= config.CONFIDENCE_THRESHOLD:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    detections.append((x1, y1, x2, y2, conf, class_id))
                    
        return detections
