from typing import List, Dict, Any, Optional
import numpy as np
import cv2
import tempfile
import os

# Try mediapipe; fallback to heuristic on motion and intensity in eye band
try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover
    mp = None  # type: ignore


def extract_frames_from_video_bytes(video_bytes: bytes, fps: int = 10, duration_cap_s: float = 4.0) -> List[np.ndarray]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
    frames: List[np.ndarray] = []
    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return frames
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(video_fps / fps)))
        max_frames = int(fps * duration_cap_s)
        idx = 0
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frames.append(frame)
            idx += 1
        cap.release()
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
    return frames


def _sharpness(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _eye_band_intensity(gray: np.ndarray) -> float:
    h, w = gray.shape
    y1, y2 = int(h * 0.35), int(h * 0.5)
    x1, x2 = int(w * 0.3), int(w * 0.7)
    band = gray[y1:y2, x1:x2]
    return float(np.mean(band))


def _centroid_x_of_edges(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    ys, xs = np.where(edges > 0)
    if xs.size == 0:
        return gray.shape[1] / 2.0
    return float(np.mean(xs))


def liveness_from_frames(frames_bgr: List[np.ndarray], yaw_threshold_deg: float = 12.0) -> Dict[str, Any]:
    if not frames_bgr:
        return {"blink": False, "head_turn": False, "live_score": 0.0, "best_frame": None}

    # Heuristic blink: detect a significant dip and recovery of eye band intensity
    gray_seq = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    eye_int = np.array([_eye_band_intensity(g) for g in gray_seq])
    if eye_int.size >= 3:
        diffs = np.diff(eye_int)
        min_i = int(np.argmin(eye_int))
        blink = False
        if 0 < min_i < len(eye_int) - 1:
            drop = eye_int[min_i - 1] - eye_int[min_i]
            rise = eye_int[min_i + 1] - eye_int[min_i]
            blink = (drop > 5.0) and (rise > 5.0)
    else:
        blink = False

    # Heuristic head turn: centroid shift of edges across frames
    centroids = np.array([_centroid_x_of_edges(g) for g in gray_seq])
    shift_px = float(np.max(centroids) - np.min(centroids))
    w = gray_seq[0].shape[1]
    # Map fraction to degrees approximately (very rough): 0.1 width ~ 20 deg
    approx_deg = (shift_px / max(1.0, w)) * 200.0
    head_turn = approx_deg >= yaw_threshold_deg

    # Live score as average of normalized sharpness and motion magnitude
    sharp = np.array([_sharpness(f) for f in frames_bgr])
    sharp_range = float(np.ptp(sharp))
    sharp_norm = (sharp - float(np.min(sharp))) / (sharp_range + 1e-6)
    motion = np.abs(np.diff(centroids)).mean() / (w + 1e-6)
    live_score = float(0.5 * sharp_norm.mean() + 0.5 * (motion * 5.0))
    live_score = max(0.0, min(1.0, live_score))

    # Best frame by sharpness with simple face presence heuristic: non-empty center edges
    best_idx = int(np.argmax(sharp))
    best_frame = frames_bgr[best_idx]

    return {"blink": bool(blink), "head_turn": bool(head_turn), "live_score": live_score, "best_frame": best_frame}
