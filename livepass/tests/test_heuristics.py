import numpy as np
import cv2
from livepass.livepass_core.utils.heuristics import sharpness_score, edge_density, risk_level


def test_blur_reduces_sharpness_and_increases_risk():
    # Create a synthetic sharp image (checkerboard)
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[::2, ::2] = 255
    img[1::2, 1::2] = 255

    sharp = sharpness_score(img)
    edges = edge_density(img)

    blurred = cv2.GaussianBlur(img, (21, 21), 5)
    sharp_blur = sharpness_score(blurred)
    edges_blur = edge_density(blurred)

    assert sharp_blur < sharp

    risk_sharp = risk_level(True, sharp, edges, {"sharp_low": sharp*0.5, "edge_low": 0.0, "edge_high": 1.0})
    risk_blur = risk_level(False, sharp_blur, edges_blur, {"sharp_low": sharp*0.5, "edge_low": 0.0, "edge_high": 1.0})

    assert risk_blur in ("medium", "high")
