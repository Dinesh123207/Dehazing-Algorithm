import os
import time

import cv2
import numpy as np
from playsound import playsound
from ultralytics import YOLO

from dehaze_core import compute_blind_spot_sectors, dehaze, normalize_heatmap, rescale

THRESHOLD = 0.75
ALERT_COOLDOWN_SEC = 1.5


def play_direction_alert(side: str, last_alert: dict[str, float]) -> None:
    now = time.monotonic()
    if now - last_alert.get(side, 0.0) >= ALERT_COOLDOWN_SEC:
        print(side)
        audio_path = f"{side}.mp3"
        if os.path.exists(audio_path):
            playsound(audio_path)
        last_alert[side] = now


def main(video_source=0) -> None:
    model_path = os.path.join(".", "best.pt")
    model = YOLO(model_path)

    cap = cv2.VideoCapture(video_source)
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        raise RuntimeError(f"Failed to read initial frame from video source {video_source!r}")

    frame = rescale(frame)
    h, w = frame.shape[:2]
    x1_bound, x2_bound = compute_blind_spot_sectors(w)
    heatmap_acc = np.zeros((h, w), dtype=np.float32)
    last_alert: dict[str, float] = {}
    mode = 0

    try:
        while True:
            deh = dehaze(frame)
            cv2.imshow("Dehazed", cv2.resize(deh, (750, 600)))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                mode = 1
            elif key == ord("h"):
                mode = 2
            elif key == ord("q"):
                break

            if mode == 1:
                results = model(deh)[0]
                for bx1, by1, bx2, by2, score, _cls in results.boxes.data.tolist():
                    if score > THRESHOLD:
                        if bx2 < x1_bound:
                            play_direction_alert("left", last_alert)
                        elif bx1 > x2_bound:
                            play_direction_alert("right", last_alert)
                        cv2.rectangle(deh, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 0, 255), 4)
                center = deh[:, x1_bound:x2_bound]
                if center.size:
                    cv2.imshow("Center View", cv2.resize(center, (750, 600)))
            elif mode == 2:
                results = model(deh)[0]
                for bx1, by1, bx2, by2, score, _cls in results.boxes.data.tolist():
                    if score > THRESHOLD:
                        heatmap_acc[int(by1):int(by2), int(bx1):int(bx2)] += 1.0
                norm = normalize_heatmap(heatmap_acc)
                heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(heatmap, 0.5, deh, 0.5, 0)
                cv2.imshow("Heatmap", cv2.resize(overlay, (750, 600)))

            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame = rescale(frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
