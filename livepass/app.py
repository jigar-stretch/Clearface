from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from typing import List, Optional
import os
import uuid
import io
from PIL import Image
from .config import MAX_UPLOAD_BYTES, OUTPUT_ROOT
from .livepass_core.pipeline import run_verification
from .livepass_core.io_schemas import VerificationResponse

app = FastAPI(title="LivePass", version="0.1.0")


async def _read_limited(upload: UploadFile, label: str) -> bytes:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{label} exceeds upload limit")
    if not data:
        raise HTTPException(status_code=400, detail=f"{label} is empty")
    return data

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/verify", response_model=VerificationResponse)
async def verify(
    passport_image: UploadFile = File(...),
    selfie_video: Optional[UploadFile] = File(None),
    selfie_frames: Optional[List[UploadFile]] = File(None),
    user_id: Optional[str] = Form(None),
):
    session_id = str(uuid.uuid4())
    if (selfie_video is None) == (not selfie_frames):
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of selfie_video or selfie_frames",
        )
    output_dir = os.path.join(OUTPUT_ROOT, session_id)

    try:
        if passport_image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=415, detail="Unsupported passport image type")
        passport_bytes = await _read_limited(passport_image, "passport_image")
        passport_img = Image.open(io.BytesIO(passport_bytes)).convert("RGB")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid passport image: {e}")

    video_bytes = None
    frames_imgs = None
    if selfie_video is not None:
        if selfie_video.content_type not in {"video/mp4", "video/quicktime", "application/octet-stream"}:
            raise HTTPException(status_code=415, detail="Unsupported selfie video type")
        video_bytes = await _read_limited(selfie_video, "selfie_video")
    elif selfie_frames:
        frames_imgs = []
        for f in selfie_frames:
            if f.content_type not in {"image/jpeg", "image/png", "image/webp"}:
                raise HTTPException(status_code=415, detail="Unsupported selfie frame type")
            b = await _read_limited(f, "selfie_frame")
            try:
                frames_imgs.append(Image.open(io.BytesIO(b)).convert("RGB"))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid selfie frame: {e}")
    try:
        return run_verification(passport_img, video_bytes, frames_imgs, output_dir, user_id)
    except Exception:
        raise HTTPException(status_code=500, detail="Verification could not be completed")
