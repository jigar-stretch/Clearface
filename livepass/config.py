import os
FACE_MATCH_THRESHOLD = float(os.environ.get("LP_FACE_MATCH_THRESHOLD", "0.6"))
MIN_SHARPNESS_PASSPORT = 40.0
LIVENESS_MIN_YAW_DELTA_DEG = 12.0
LIVENESS_REQUIRE_BLINK = True

AI_FORGERY_THRESHOLDS = {
    "sharp_low": 40.0,
    "edge_low": 0.01,
    "edge_high": 0.2,
}

USE_PADDLE_OCR = os.environ.get("LP_USE_PADDLE", "0") == "1"
MAX_UPLOAD_BYTES = int(os.environ.get("LP_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
OUTPUT_ROOT = os.environ.get("LP_OUTPUT_ROOT", "outputs")
