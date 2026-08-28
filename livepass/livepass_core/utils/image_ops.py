from typing import Optional, Tuple
import numpy as np
import cv2


def find_document_quadrilateral(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best_quad = None
    best_area = 0
    h, w = gray.shape
    image_area = h * w

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx)
            if area > best_area and area > 0.1 * image_area:
                best_area = area
                best_quad = approx.reshape(4, 2)

    if best_quad is None:
        return None

    # Order points: top-left, top-right, bottom-right, bottom-left
    return _order_quad_points(best_quad)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_perspective(image_bgr: np.ndarray, quad: np.ndarray, out_size: Tuple[int, int] = (1200, 800)) -> np.ndarray:
    dst = np.array(
        [
            [0, 0],
            [out_size[0] - 1, 0],
            [out_size[0] - 1, out_size[1] - 1],
            [0, out_size[1] - 1],
        ],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(quad.astype("float32"), dst)
    warped = cv2.warpPerspective(image_bgr, M, out_size)
    return warped


def sharpness_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_density(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return float(np.mean(edges > 0))
