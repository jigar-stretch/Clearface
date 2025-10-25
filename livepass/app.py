from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import List, Optional
import os
import uuid
import io
from PIL import Image
import numpy as np

from livepass_core.pipeline import run_verification

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/verify")
async def verify(
    passport_image: UploadFile = File(...),
    selfie_video: Optional[UploadFile] = File(None),
    selfie_frames: Optional[List[UploadFile]] = File(None),
    user_id: Optional[str] = Form(None),
):
    session_id = str(uuid.uuid4())
    output_dir = os.path.join("outputs", session_id)
    os.makedirs(output_dir, exist_ok=True)

    try:
        passport_bytes = await passport_image.read()
        passport_img = Image.open(io.BytesIO(passport_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid passport image: {e}")

    video_bytes = None
    frames_imgs = None
    if selfie_video is not None:
        video_bytes = await selfie_video.read()
    elif selfie_frames:
        frames_imgs = []
        for f in selfie_frames:
            b = await f.read()
            try:
                frames_imgs.append(Image.open(io.BytesIO(b)).convert("RGB"))
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid selfie frame: {e}")
    else:
        raise HTTPException(status_code=400, detail="Provide selfie_video or selfie_frames[]")

    result = run_verification(passport_img, video_bytes, frames_imgs, output_dir, user_id)

    return JSONResponse(result)
