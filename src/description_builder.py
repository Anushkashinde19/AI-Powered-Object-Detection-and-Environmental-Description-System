"""Convert detected object labels into a simple spoken description."""
def build_description(labels):
    unique_labels = sorted(set(labels))
    if not unique_labels:
        return "No known objects detected."
    if len(unique_labels) == 1:
        return f"Detected {unique_labels[0]}."
    return "Detected objects: " + ", ".join(unique_labels) + "."
