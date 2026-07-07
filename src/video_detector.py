"""
video_detector.py — real-time pedestrian detection on a video file or webcam
feed. Same HOG+SVM pipeline as hog_detector.py, applied frame-by-frame.

Usage:
    python video_detector.py --source 0                # webcam
    python video_detector.py --source path/to/video.mp4
"""
import cv2
import argparse
import time
from hog_detector import build_detector, non_max_suppression

def run(source=0, resize_width=640, display=True, output_path=None):
    hog = build_detector()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    writer = None
    frame_count, total_detections, total_time = 0, 0, 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        scale = resize_width / w
        frame = cv2.resize(frame, (resize_width, int(h * scale)))

        start = time.time()
        boxes, weights = hog.detectMultiScale(frame, winStride=(8, 8), padding=(16, 16), scale=1.05)
        elapsed = time.time() - start
        boxes = non_max_suppression(boxes.tolist() if len(boxes) else [])

        for (x, y, bw, bh) in boxes:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        fps = 1.0 / elapsed if elapsed > 0 else 0
        cv2.putText(frame, f"Pedestrians: {len(boxes)} | FPS: {fps:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        frame_count += 1
        total_detections += len(boxes)
        total_time += elapsed

        if output_path:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(output_path, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
            writer.write(frame)

        if display:
            cv2.imshow("Pedestrian Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()

    avg_fps = frame_count / total_time if total_time > 0 else 0
    print(f"Processed {frame_count} frames | Avg detections/frame: {total_detections/max(frame_count,1):.2f} | Avg FPS: {avg_fps:.1f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0, help="0 for webcam, or path to video file")
    parser.add_argument("--output", default=None, help="Optional path to save annotated video")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    run(source=source, display=not args.no_display, output_path=args.output)
