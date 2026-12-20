"""YOLOv3 inference wrapper using OpenCV DNN.

Place yolov3.cfg, yolov3.weights and coco.names in this folder.
The model files are external and are not included in this repository.
"""
from pathlib import Path
import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent


class YOLOv3Model:
    def __init__(self, cfg=None, weights=None, names=None, input_size=(416, 416)):
        cfg = Path(cfg) if cfg else MODEL_DIR / "yolov3.cfg"
        weights = Path(weights) if weights else MODEL_DIR / "yolov3.weights"
        names = Path(names) if names else MODEL_DIR / "coco.names"
        missing = [str(p) for p in (cfg, weights, names) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Required YOLOv3 files are missing: " + ", ".join(missing)
                + ". Add cfg, weights and class-name files to models/."
            )
        self.labels = [line.strip() for line in names.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers().flatten()]
        self.input_size = input_size

    def detect(self, frame, confidence_threshold=0.5, nms_threshold=0.4):
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, self.input_size, swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        boxes, scores, class_ids = [], [], []

        for output in outputs:
            for row in output:
                class_scores = row[5:]
                class_id = int(np.argmax(class_scores))
                score = float(class_scores[class_id])
                if score < confidence_threshold:
                    continue
                cx, cy = int(row[0] * width), int(row[1] * height)
                bw, bh = int(row[2] * width), int(row[3] * height)
                boxes.append([int(cx - bw / 2), int(cy - bh / 2), bw, bh])
                scores.append(score)
                class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, scores, confidence_threshold, nms_threshold)
        detections = []
        if len(indices):
            for i in np.array(indices).flatten():
                class_id = class_ids[i]
                label = self.labels[class_id] if class_id < len(self.labels) else f"class_{class_id}"
                detections.append({
                    "label": label,
                    "confidence": scores[i],
                    "box": boxes[i]
                })
        return detections

    @staticmethod
    def draw_detections(frame, detections):
        for item in detections:
            x, y, w, h = item["box"]
            text = f'{item["label"]} {item["confidence"]:.2f}'
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(frame, text, (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
        return frame
