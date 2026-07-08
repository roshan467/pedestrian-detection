"""
app.py — Streamlit web app for the Pedestrian Detection project.
Deployable to Streamlit Cloud: this is the file to set as the "main file
path" when creating the app on share.streamlit.io.

Unlike hog_detector.py (static image) and video_detector.py (local webcam
only), this app works entirely in-browser via st.camera_input and
st.file_uploader — both work on Streamlit Cloud's servers since the image
capture happens in the visitor's browser, not on the server.
"""
import streamlit as st
import cv2
import numpy as np
import sys
import os
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from hog_detector import detect_pedestrians_array

st.set_page_config(page_title="Pedestrian Detection", page_icon="🚶", layout="centered")

st.title("🚶 Pedestrian Detection — HOG + SVM")
st.caption("Classical computer vision: Histogram of Oriented Gradients + Linear SVM (Dalal-Triggs method)")

st.info(
    "This uses OpenCV's pretrained HOG+SVM people detector — trained on real "
    "photographs. It works best on real photos of people (webcam, upload), "
    "not on drawings or synthetic silhouettes."
)

tab1, tab2, tab3 = st.tabs(["📷 Use Camera", "📁 Upload Image", "🖼️ Try Sample Scene"])

def run_detection_and_display(img_bgr, source_label):
    with st.spinner("Running HOG + SVM detection..."):
        result = detect_pedestrians_array(img_bgr)

    annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
    st.image(annotated_rgb, caption=f"Detections: {result['detections']}", use_container_width=True)

    c1, c2 = st.columns(2)
    c1.metric("Pedestrians Detected", result["detections"])
    c2.metric("Inference Time", f"{result['inference_time_sec']*1000:.1f} ms")

    if result["detections"] == 0:
        st.warning(
            "No pedestrians detected. This detector works best on clear, "
            "well-lit photos where people are reasonably large in frame. "
            "Try a different photo or distance."
        )

with tab1:
    st.write("Take a photo with your camera — this runs live in your browser.")
    camera_img = st.camera_input("Take a picture")
    if camera_img:
        img = Image.open(camera_img).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        run_detection_and_display(img_bgr, "camera")

with tab2:
    st.write("Upload a photo containing people.")
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        run_detection_and_display(img_bgr, "upload")

with tab3:
    st.write("A synthetic test scene (generated silhouettes, not real photos).")
    st.caption(
        "⚠️ Note: OpenCV's pretrained detector was trained on real photographs, "
        "so it correctly detects 0 pedestrians here — flat silhouettes don't "
        "match real photographic features. This tab exists to show the pipeline "
        "runs end-to-end; use the Camera or Upload tabs for real detections."
    )
    sample_path = os.path.join(os.path.dirname(__file__), "data", "street_scene.png")
    if os.path.exists(sample_path):
        img_bgr = cv2.imread(sample_path)
        run_detection_and_display(img_bgr, "sample")
    else:
        st.error("Sample scene not found.")

st.divider()
st.caption("Built with Python, OpenCV (HOGDescriptor + pretrained SVM), custom Non-Max Suppression, Streamlit")
