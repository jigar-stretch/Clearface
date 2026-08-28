import numpy as np
import cv2
from livepass.livepass_core.utils.liveness import liveness_from_frames


def test_liveness_basic_blink_and_turn():
    # Create synthetic frames: center band intensity drop indicates blink; shift edges for turn
    h, w = 240, 320
    frames = []
    for i in range(10):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # head turn: move a bright square horizontally
        x = 60 + i*10
        cv2.rectangle(img, (x, 80), (x+40, 120), (255, 255, 255), -1)
        # eye band intensity: introduce a darker frame in the middle
        if i == 5:
            cv2.rectangle(img, (int(w*0.3), int(h*0.35)), (int(w*0.7), int(h*0.5)), (0, 0, 0), -1)
        frames.append(img)

    res = liveness_from_frames(frames, yaw_threshold_deg=5.0)
    assert res["blink"] is True
    assert res["head_turn"] is True
    assert 0.0 <= res["live_score"] <= 1.0
