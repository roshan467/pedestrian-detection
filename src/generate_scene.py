"""
generate_scene.py — creates a synthetic street-scene test image with
human-like silhouettes (since no internet access is available to download
real pedestrian photo datasets in this environment). The detection pipeline
itself (hog_detector.py) is written generically and works identically on
real photos or video frames.
"""
from PIL import Image, ImageDraw
import random
import numpy as np

random.seed(3)

def draw_person(draw, x, y, height, color=(40, 40, 40)):
    """Draws a simple human silhouette (head + torso + legs)."""
    head_r = height * 0.09
    body_w = height * 0.22
    # head
    draw.ellipse([x - head_r, y, x + head_r, y + 2 * head_r], fill=color)
    # torso
    torso_top = y + 2 * head_r
    torso_bottom = torso_top + height * 0.45
    draw.rectangle([x - body_w / 2, torso_top, x + body_w / 2, torso_bottom], fill=color)
    # legs
    leg_bottom = torso_bottom + height * 0.4
    draw.rectangle([x - body_w / 2, torso_bottom, x - 2, leg_bottom], fill=color)
    draw.rectangle([x + 2, torso_bottom, x + body_w / 2, leg_bottom], fill=color)

def generate_scene(width=640, height=480, n_people=5):
    img = Image.new("RGB", (width, height), (200, 205, 210))  # sidewalk-gray background
    draw = ImageDraw.Draw(img)

    # ground line
    draw.rectangle([0, int(height * 0.75), width, height], fill=(120, 120, 125))

    positions = []
    for i in range(n_people):
        person_height = random.randint(110, 160)
        x = random.randint(60, width - 60)
        y = int(height * 0.75) - person_height - random.randint(0, 15)
        draw_person(draw, x, y, person_height)
        positions.append((x - person_height * 0.15, y, x + person_height * 0.15, y + person_height))

    return img, positions

if __name__ == "__main__":
    img, positions = generate_scene()
    img.save("/home/claude/PedestrianDetection/data/street_scene.png")
    print(f"Generated scene with {len(positions)} pedestrians")
    print("Ground-truth boxes:", positions)
