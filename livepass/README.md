# LivePass - Minimal Identity Verification Service

LivePass provides a small identity verification pipeline with passport rectification + OCR + MRZ validation, face match, liveness (blink + head yaw), and simple AI-forgery heuristics. Designed to run on CPU.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

## Usage

Run the API:

```bash
uvicorn app:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Verification (example via script):

```bash
python scripts/demo_verify.py
```

Artifacts are saved under `outputs/{session_id}/`.

## Notes
- Models auto-download for `facenet-pytorch` (MTCNN + InceptionResnetV1).
- EasyOCR can be heavy; optionally switch to PaddleOCR by setting env `LP_USE_PADDLE=1`.
- CPU-only; runs ~15s on sample inputs.

## Known limitations
- Heuristics are simple and may be bypassed.
- Liveness is basic (blink + yaw only).
- OCR ROIs are generic; tune per document type for production.
