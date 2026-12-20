import argparse
import cv2
from models.yolo_model import YOLOv3Model
from src.speech_output import SpeechOutput
from src.description_builder import build_description


def main():
    parser = argparse.ArgumentParser(description="YOLOv3 object detection and audio description")
    parser.add_argument("--source", default="0", help="Webcam index or image path")
    parser.add_argument("--speak", action="store_true", help="Enable text-to-speech")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--nms", type=float, default=0.4)
    args = parser.parse_args()

    model = YOLOv3Model()
    speaker = SpeechOutput(enabled=args.speak)

    if args.source.isdigit():
        camera = cv2.VideoCapture(int(args.source))
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam. Check camera permissions.")
        last_labels = set()
        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break
                detections = model.detect(frame, args.confidence, args.nms)
                model.draw_detections(frame, detections)
                labels = {d["label"] for d in detections}
                new_labels = labels - last_labels
                if new_labels:
                    speaker.say(build_description(sorted(new_labels)))
                last_labels = labels
                cv2.imshow("Object Detection - press q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()
    else:
        frame = cv2.imread(args.source)
        if frame is None:
            raise FileNotFoundError(f"Unable to read image: {args.source}")
        detections = model.detect(frame, args.confidence, args.nms)
        model.draw_detections(frame, detections)
        labels = sorted({d["label"] for d in detections})
        description = build_description(labels)
        print(description)
        speaker.say(description)
        cv2.imshow("Object Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
