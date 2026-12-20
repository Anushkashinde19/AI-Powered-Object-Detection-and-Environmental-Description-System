# AI-Powered Object Detection and Environmental Description System

## Project overview
This project is an assistive computer-vision prototype intended to help visually impaired users become more aware of objects in their surroundings. It uses YOLOv3 for object detection, OpenCV for image/video processing, and Text-to-Speech (TTS) to announce detected object labels.

## Main workflow
Camera or image input → OpenCV frame processing → YOLOv3 object detection → object labels → text description → spoken audio.

## Repository structure
```text
AI-Object-Detection-GitHub-Project/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
├── src/
│   ├── __init__.py
│   ├── object_detector.py
│   ├── speech_output.py
│   └── description_builder.py
├── models/
│   └── yolo_model.py
└── dataset/
    └── validate_dataset.py
```

## Technologies
- Python
- YOLOv3
- OpenCV
- NumPy
- Text-to-Speech using pyttsx3

## Setup
Install Python 3.9–3.11, then install the required packages:

```bash
pip install -r requirements.txt
```

## YOLOv3 files required
The detector expects these files inside `models/`:
- `yolov3.cfg`
- `yolov3.weights`
- `coco.names`

These external model files are not included. Download them only from a trusted source and check the licence/usage terms. Standard pretrained COCO weights recognise the categories listed in `coco.names`; this repository does not claim to train YOLOv3 from scratch.

## Run the application

For an image:
```bash
python main.py --source path/to/image.jpg --speak
```

For a webcam:
```bash
python main.py --source 0 --speak
```

Press `q` to close the webcam window. Remove `--speak` to disable voice output.

## Dataset
No dataset is bundled. The current code is an inference prototype that uses external pretrained YOLOv3 files. If a custom dataset is added later, use `dataset/validate_dataset.py` to check a YOLO-format folder structure. Document the dataset source and licence before sharing it.

## Limitations
- This is an assistive object-awareness prototype, not a certified navigation system.
- Bounding boxes do not by themselves provide reliable real-world distance or collision warnings.
- Detection may fail due to poor lighting, occlusion, blur or unfamiliar objects.
- It must not replace a cane, guide dog, human assistance or other established mobility aids.
- The code in this repository is a newly prepared reference implementation based on the project description, not recovered original college source code. Verify it against your actual project work before presenting it as the exact original implementation.
