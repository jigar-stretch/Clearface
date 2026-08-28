from typing import List, Optional, Tuple
import numpy as np
import cv2

# Try facenet-pytorch; otherwise fallback to lightweight embedding
try:
    from facenet_pytorch import MTCNN, InceptionResnetV1  # type: ignore
    import torch  # type: ignore
except Exception:  # pragma: no cover
    MTCNN = None  # type: ignore
    InceptionResnetV1 = None  # type: ignore
    torch = None  # type: ignore


_mtcnn = None
_resnet = None


def _get_mtcnn():
    global _mtcnn
    if _mtcnn is None and MTCNN is not None:
        _mtcnn = MTCNN(keep_all=True, device='cpu')
    return _mtcnn


def _get_resnet():
    global _resnet
    if _resnet is None and InceptionResnetV1 is not None:
        _resnet = InceptionResnetV1(pretrained='vggface2').eval()
    return _resnet


def detect_faces_mtcnn(image_rgb: np.ndarray) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
    mtcnn = _get_mtcnn()
    if mtcnn is None:
        return []
    try:
        boxes, probs, landmarks = mtcnn.detect(image_rgb, landmarks=True)
        results = []
        if boxes is not None:
            for i, box in enumerate(boxes):
                lm = None
                if landmarks is not None:
                    lm = landmarks[i]
                results.append((box.astype(int), lm))
        return results
    except Exception:
        return []


def crop_passport_face(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    # Prefer right half (portrait zone), otherwise largest face anywhere
    h, w, _ = image_bgr.shape
    right = image_bgr[:, w // 2 :]
    rgb = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
    detections = detect_faces_mtcnn(rgb)

    if not detections:
        rgb_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        detections = detect_faces_mtcnn(rgb_full)
        offset_x = 0
    else:
        offset_x = w // 2

    if detections:
        # largest box
        areas = [max(0, (box[2]-box[0])) * max(0, (box[3]-box[1])) for box, _ in detections]
        idx = int(np.argmax(areas))
        box, _ = detections[idx]
        x1, y1, x2, y2 = box
        x1 = max(0, x1 + offset_x)
        x2 = max(0, x2 + offset_x)
        y1 = max(0, y1)
        y2 = max(0, y2)
        face = image_bgr[y1:y2, x1:x2]
        if face.size > 0:
            return face

    # Fallback: central crop on right side
    x1 = int(w * 0.6)
    x2 = int(w * 0.95)
    y1 = int(h * 0.2)
    y2 = int(h * 0.8)
    face = image_bgr[y1:y2, x1:x2]
    if face.size > 0:
        return face
    return None


def _fallback_embedding(image_bgr: np.ndarray, length: int = 512) -> np.ndarray:
    # Simple color histogram + resized grayscale DCT-like vector for deterministic embedding
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    v1 = small.astype(np.float32).flatten()
    v1 = (v1 - v1.mean()) / (v1.std() + 1e-6)

    hist_b = cv2.calcHist([image_bgr], [0], None, [32], [0, 256]).flatten()
    hist_g = cv2.calcHist([image_bgr], [1], None, [32], [0, 256]).flatten()
    hist_r = cv2.calcHist([image_bgr], [2], None, [32], [0, 256]).flatten()
    v2 = np.concatenate([hist_b, hist_g, hist_r]).astype(np.float32)
    v2 = (v2 - v2.mean()) / (v2.std() + 1e-6)

    v = np.concatenate([v1, v2])
    if v.size < length:
        v = np.pad(v, (0, length - v.size))
    else:
        v = v[:length]
    return v


def embedding_facenet(image_bgr: np.ndarray) -> np.ndarray:
    resnet = _get_resnet()
    if resnet is None or torch is None:
        return _fallback_embedding(image_bgr)
    try:
        import torch
        from PIL import Image
        from torchvision import transforms  # type: ignore

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(image_rgb)
        preprocess = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        tensor = preprocess(pil).unsqueeze(0)
        with torch.no_grad():
            emb = resnet(tensor).squeeze(0).numpy()
        # Normalize
        norm = np.linalg.norm(emb) + 1e-6
        return emb / norm
    except Exception:
        return _fallback_embedding(image_bgr)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return float(np.dot(a, b) / denom)
