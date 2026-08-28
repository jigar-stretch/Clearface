from typing import Optional, Dict, Any, List
import os
import cv2
import numpy as np
from PIL import Image

from .utils.image_ops import find_document_quadrilateral, warp_perspective, sharpness_score, edge_density
from .utils.mrz import read_mrz_with_passporteye, validate_mrz
from .utils.ocr import extract_visual_fields
from .utils.face import crop_passport_face, embedding_facenet, cosine
from .utils.liveness import extract_frames_from_video_bytes, liveness_from_frames
from .utils.heuristics import exif_present, risk_level
from .utils.logging_utils import get_logger
from ..config import FACE_MATCH_THRESHOLD, LIVENESS_MIN_YAW_DELTA_DEG, AI_FORGERY_THRESHOLDS
from .fusion import fuse_decision

logger = get_logger()


def _pil_to_bgr(im: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def rectify_passport(passport_im: Image.Image) -> Dict[str, Any]:
    bgr = _pil_to_bgr(passport_im)
    quad = find_document_quadrilateral(bgr)
    if quad is not None:
        rectified = warp_perspective(bgr, quad, out_size=(1200, 800))
        conf = 0.9
    else:
        rectified = bgr
        conf = 0.3
    sharp = sharpness_score(rectified)
    edge = edge_density(rectified)
    return {"image_bgr": rectified, "confidence": conf, "sharpness": sharp, "edge_density": edge}


def run_verification(
    passport_image_pil: Image.Image,
    selfie_video_bytes: Optional[bytes],
    selfie_frames_pil: Optional[List[Image.Image]],
    output_dir: str,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    # 1) Rectify passport
    rect = rectify_passport(passport_image_pil)
    rect_bgr = rect["image_bgr"]
    rect_path = os.path.join(output_dir, "rectified_passport.jpg")
    cv2.imwrite(rect_path, rect_bgr)

    # 2) MRZ and visual OCR
    mrz_fields = read_mrz_with_passporteye(rect_bgr) or {}
    mrz_ok = validate_mrz(mrz_fields) if mrz_fields else False
    visual_fields = extract_visual_fields(rect_bgr)
    # Collect mismatches for overlapping fields
    mismatches = []
    name_v = visual_fields.get("name", "").strip()
    if name_v and (mrz_fields.get("surname") or mrz_fields.get("given_names")):
        # simplistic: ensure at least one word overlaps
        full = (mrz_fields.get("surname", "") + " " + mrz_fields.get("given_names", "")).strip()
        if full and not any(w in full for w in name_v.split()):
            mismatches.append("name")
    for key in ["dob", "expiry", "passport_no"]:
        v = visual_fields.get(key, "")
        m = mrz_fields.get(key, "")
        if v and m and (v != m):
            mismatches.append(key)

    # 3) Passport face crop and embedding
    face_crop_bgr = crop_passport_face(rect_bgr)
    face_crop_path = None
    if face_crop_bgr is not None:
        face_crop_path = os.path.join(output_dir, "passport_face.jpg")
        cv2.imwrite(face_crop_path, face_crop_bgr)
        emb_passport = embedding_facenet(face_crop_bgr)
    else:
        emb_passport = None

    # 4) Selfie frames and liveness
    frames_bgr: List[np.ndarray] = []
    if selfie_video_bytes is not None:
        frames_bgr = extract_frames_from_video_bytes(selfie_video_bytes)
    elif selfie_frames_pil:
        for im in selfie_frames_pil:
            frames_bgr.append(_pil_to_bgr(im))

    liveness = liveness_from_frames(frames_bgr, yaw_threshold_deg=LIVENESS_MIN_YAW_DELTA_DEG)
    best_frame = liveness.get("best_frame")
    best_frame_path = None
    if isinstance(best_frame, np.ndarray):
        best_frame_path = os.path.join(output_dir, "selfie_best.jpg")
        cv2.imwrite(best_frame_path, best_frame)

    # 5) Selfie embedding and face match
    if best_frame is not None and emb_passport is not None:
        emb_selfie = embedding_facenet(best_frame)
        similarity = cosine(emb_passport, emb_selfie)
    else:
        similarity = 0.0

    face_match = {
        "similarity": float(similarity),
        "threshold": float(FACE_MATCH_THRESHOLD),
        "match": bool(similarity >= FACE_MATCH_THRESHOLD),
    }

    # 6) AI-forgery heuristics
    # EXIF is lost after OpenCV writes the rectified image; inspect the upload.
    exif = exif_present(passport_image_pil)
    sharp = float(rect.get("sharpness", 0.0))
    edge_d = float(rect.get("edge_density", 0.0))
    risk = risk_level(exif, sharp, edge_d, AI_FORGERY_THRESHOLDS)

    # 7) Fusion
    decision, reasons = fuse_decision(
        mrz_ok=mrz_ok,
        mismatch_count=len(mismatches),
        live_score=float(liveness.get("live_score", 0.0)),
        blink=bool(liveness.get("blink", False)),
        head_turn=bool(liveness.get("head_turn", False)),
        similarity=float(similarity),
        ai_risk=risk,
    )

    response = {
        "mrz_valid": bool(mrz_ok),
        "fields": {
            "name": visual_fields.get("name", ""),
            "dob": mrz_fields.get("dob", ""),
            "expiry": mrz_fields.get("expiry", ""),
            "passport_no": mrz_fields.get("passport_no", ""),
        },
        "visual_mismatch": mismatches,
        "liveness": {k: liveness[k] for k in ["blink", "head_turn", "live_score"]},
        "face_match": face_match,
        "ai_forgery": {
            "exif_present": bool(exif),
            "sharpness": float(sharp),
            "edge_density": float(edge_d),
            "risk": risk,
        },
        "decision": decision,
        "reasons": reasons,
        "artifacts": {
            "rectified_passport": rect_path,
            "passport_face_crop": face_crop_path or "",
            "selfie_best_frame": best_frame_path or "",
        },
    }

    return response
