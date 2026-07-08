"""
hog_detector.py — Pedestrian detection using Histogram of Oriented Gradients
(HOG) feature descriptor + a linear SVM classifier (Dalal-Triggs method,
1 the classic and still widely-used approach for real-time pedestrian
detection before deep-learning detectors like YOLO became standard).

Works on any image or video frame — this script demonstrates it on a
generated test scene, but the same function runs on real photos/video.
"""
import cv2
import numpy as np
import time

def build_detector():
    """Builds the HOG descriptor with OpenCV's pre-trained pedestrian SVM."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog

def non_max_suppression(boxes, overlap_thresh=0.4):
    """Removes duplicate/overlapping bounding boxes (standard NMS)."""
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes, dtype=float)
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(y2)

    keep = []
    while len(order) > 0:
        i = order[-1]
        keep.append(i)
        order = order[:-1]
        if len(order) == 0:
            break
        xx1 = np.maximum(x1[i], x1[order])
        yy1 = np.maximum(y1[i], y1[order])
        xx2 = np.minimum(x2[i], x2[order])
        yy2 = np.minimum(y2[i], y2[order])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        overlap = (w * h) / areas[order]
        order = order[overlap <= overlap_thresh]
    return boxes[keep].astype(int).tolist()

def detect_pedestrians_array(img_bgr, win_stride=(8, 8), padding=(16, 16), scale=1.05,
                              draw_boxes=True):
    """
    Same detection logic as detect_pedestrians(), but works directly on an
    in-memory image array (numpy BGR array) instead of a file path. This is
    what powers the Streamlit app, since uploaded/camera images arrive as
    in-memory arrays, not files on disk.
    """
    hog = build_detector()
    img = img_bgr.copy()

    start = time.time()
    boxes, weights = hog.detectMultiScale(
        img, winStride=win_stride, padding=padding, scale=scale
    )
    inference_time = time.time() - start

    boxes = non_max_suppression(boxes.tolist() if len(boxes) else [])

    if draw_boxes:
        for (x, y, w, h) in boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, "Pedestrian", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 2)

    return {
        "annotated_image": img,
        "detections": len(boxes),
        "boxes": boxes,
        "inference_time_sec": round(inference_time, 4),
    }


def detect_pedestrians(image_path, output_path, win_stride=(8, 8), padding=(16, 16), scale=1.05):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    result = detect_pedestrians_array(img, win_stride, padding, scale)
    cv2.imwrite(output_path, result["annotated_image"])

    return {
        "detections": result["detections"],
        "boxes": result["boxes"],
        "inference_time_sec": result["inference_time_sec"],
    }

if __name__ == "__main__":
    result = detect_pedestrians(
        "/home/claude/PedestrianDetection/data/street_scene.png",
        "/home/claude/PedestrianDetection/output/detected_scene.png",
    )
    print(f"Detections: {result['detections']}")
    print(f"Inference time: {result['inference_time_sec']}s")
    print(f"Boxes: {result['boxes']}")
