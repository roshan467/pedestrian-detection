# Pedestrian Detection using HOG + SVM

Real-time pedestrian detection using the classic Histogram of Oriented Gradients (HOG) feature descriptor with a linear SVM classifier (the Dalal-Triggs method) — the technique that powered pedestrian detection in production systems (including early autonomous-driving perception stacks) before deep-learning detectors like YOLO became standard.

## What this demonstrates
- Classical computer vision feature engineering (HOG descriptors)
- Custom **Non-Max Suppression (NMS)** implementation to remove duplicate detections — unit tested (`src/test_nms.py`, 5/5 passing)
- Both **static image** (`hog_detector.py`) and **real-time video/webcam** (`video_detector.py`) pipelines
- Command-line interface for video file or webcam input

## Files
```
PedestrianDetection/
├── src/
│   ├── hog_detector.py     # core detection + NMS logic, static images
│   ├── video_detector.py   # real-time video/webcam detection with FPS overlay
│   ├── test_nms.py         # unit tests for NMS algorithm (5/5 passing)
│   └── generate_scene.py   # synthetic test image generator
├── data/                   # test images
└── output/                 # annotated output images
```

## How to run
```bash
pip install opencv-python numpy pillow

# Static image detection
python src/hog_detector.py

# Real-time webcam detection
python src/video_detector.py --source 0

# Run on a video file
python src/video_detector.py --source path/to/video.mp4 --output output/annotated.mp4

# Run unit tests
python src/test_nms.py
```

## Important honesty note (read before your interview)
This environment has no internet access to download real pedestrian photo/video datasets, so `generate_scene.py` creates a **synthetic silhouette test image** instead. OpenCV's pretrained SVM was trained on real photographs, so it correctly does **not** fire false detections on flat synthetic silhouettes — that's expected, not a bug.

**Before using this in interviews or demos:** run `video_detector.py --source 0` on your own webcam, or download any street-scene video/photos, and test it there — it will detect real pedestrians correctly since this is OpenCV's standard, well-proven pretrained detector. Do this at least once so you can honestly say "I tested it on real video and it works," with actual detection counts/FPS numbers from your own run.

## Tech stack
Python · OpenCV (HOGDescriptor, pretrained SVM) · NumPy · custom NMS
