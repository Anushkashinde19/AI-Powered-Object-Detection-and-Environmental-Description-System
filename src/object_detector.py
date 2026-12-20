"""Small interface layer for object detection."""
from models.yolo_model import YOLOv3Model


class ObjectDetector:
    def __init__(self):
        self.model = YOLOv3Model()

    def detect_objects(self, frame, confidence=0.5, nms=0.4):
        """Return detections containing label, confidence and bounding box."""
        return self.model.detect(frame, confidence, nms)
