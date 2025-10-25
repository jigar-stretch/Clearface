from typing import Any, Dict, Union
from PIL import Image, ExifTags
import numpy as np
import cv2

from .image_ops import sharpness_score as sharpness_cv
from .image_ops import edge_density as edge_density_cv


def exif_present(path_or_img: Union[str, Image.Image]) -> bool:
    try:
        if isinstance(path_or_img, str):
            with Image.open(path_or_img) as im:
                return bool(im.getexif())
        else:
            return bool(path_or_img.getexif())
    except Exception:
        return False


def sharpness_score(image_bgr: np.ndarray) -> float:
    return float(sharpness_cv(image_bgr))


def edge_density(image_bgr: np.ndarray) -> float:
    return float(edge_density_cv(image_bgr))


def risk_level(
    exif: bool,
    sharpness: float,
    edge_dens: float,
    thresholds: Dict[str, float],
) -> str:
    risk_points = 0
    if not exif and sharpness < thresholds.get("sharp_low", 40.0):
        risk_points += 1
    if edge_dens < thresholds.get("edge_low", 0.01):
        risk_points += 1
    if edge_dens > thresholds.get("edge_high", 0.2):
        risk_points += 1

    if risk_points >= 2:
        return "high"
    if risk_points == 1:
        return "medium"
    return "low"
