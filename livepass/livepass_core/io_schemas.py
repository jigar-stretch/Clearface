from typing import Optional, List, Dict, Any
from pydantic import BaseModel


class LivenessResult(BaseModel):
    blink: bool
    head_turn: bool
    live_score: float


class FaceMatchResult(BaseModel):
    similarity: float
    threshold: float
    match: bool


class AIForgeryResult(BaseModel):
    exif_present: bool
    sharpness: float
    edge_density: float
    risk: str


class VerificationResponse(BaseModel):
    mrz_valid: bool
    fields: Dict[str, Any]
    visual_mismatch: List[str]
    liveness: LivenessResult
    face_match: FaceMatchResult
    ai_forgery: AIForgeryResult
    decision: str
    reasons: List[str]
    artifacts: Dict[str, str]
