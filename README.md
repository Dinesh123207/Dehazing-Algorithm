<p align="center">
  <img src="./assets/readme-hero.svg" width="100%" alt="Dehazing-Algorithm — Project Banner" />
</p>

# 360° Dehazing & People Detection with Audio Alerts

## Detailed Summary

Computer-vision safety system combining a custom-trained **YOLOv8** people detection model (`best.pt`, trained on 500+ custom images across varied postures and weather conditions) with **360° camera** feeds (`camera_360.py`) to detect people beyond normal forward field-of-vision and emit directional audio alerts (`left.mp3`, `right.mp3`). Includes `normal_camera.py` for baseline comparison. **Project Video:** [Watch Demo](https://drive.google.com/file/d/1eCYnvHReuRdkymBJpMJQVNkQZkzI6PMI/view).

## Architecture / Flow Diagram

```mermaid
flowchart LR
  CAM360["360° Camera Feed (camera_360.py)"] --> YOLO["YOLOv8 People Detector (best.pt)"]
  NORM["Standard Camera Baseline (normal_camera.py)"] -.-> YOLO
  YOLO --> POS["Left / Right Sector Check"]
  POS --> AUDIO["Directional Audio Alert (left.mp3 / right.mp3)"]
```

## Process Flow

```mermaid
flowchart TD
  A["1. Capture frame from 360° camera"] --> B["2. Run YOLOv8 inference using custom best.pt weights"]
  B --> C["3. Determine bounding-box position relative to blind-spot sectors"]
  C --> D["4. Play left.mp3 or right.mp3 alert when person detected"]
```

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Vision / Detection** | Python, YOLOv8 (`best.pt` custom weights) |
| **Scripts** | `camera_360.py` (main), `normal_camera.py` (baseline) |
| **Audio Feedback** | `left.mp3`, `right.mp3` directional cues |

## Getting Started

Run `python camera_360.py` (main 360° pipeline) or `python normal_camera.py` (comparison baseline) with Python & Ultralytics/OpenCV installed.
