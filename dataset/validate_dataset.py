"""Check a YOLO-format dataset directory without modifying its contents.

Expected layout:
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/

Each image should have a matching .txt label file. Each label row should be:
class_id x_center y_center width height
with normalized coordinates between 0 and 1.
"""
from pathlib import Path
import argparse

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_split(images_dir, labels_dir):
    images = [p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    problems = []
    for image in images:
        label = labels_dir / (image.stem + ".txt")
        if not label.exists():
            problems.append(f"Missing label file for {image.name}")
            continue
        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if len(parts) != 5:
                problems.append(f"{label.name}:{line_no}: expected 5 values")
                continue
            try:
                class_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
                if class_id < 0 or any(v < 0 or v > 1 for v in coords):
                    problems.append(f"{label.name}:{line_no}: invalid class id or normalized coordinate")
            except ValueError:
                problems.append(f"{label.name}:{line_no}: non-numeric label value")
    return len(images), problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="dataset", help="Dataset root directory")
    args = parser.parse_args()
    root = Path(args.root)
    total = 0
    all_problems = []
    for split in ("train", "val"):
        count, problems = validate_split(root / "images" / split, root / "labels" / split)
        total += count
        all_problems.extend(problems)
        print(f"{split}: {count} image(s)")
    if all_problems:
        print("\nIssues:")
        print("\n".join(all_problems))
    else:
        print("No missing image-label pairs or basic label-format issues found.")
    print(f"Total images checked: {total}")


if __name__ == "__main__":
    main()
