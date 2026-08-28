# LivePass - Identity Verification Prototype

LivePass is an experimental identity-verification pipeline with passport rectification, OCR/MRZ checks, face comparison, motion heuristics, and image-quality signals. It is a prototype, not a production identity-proofing or anti-spoofing system.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn livepass.app:app --reload
```

## Usage

Run the API:

```bash
uvicorn livepass.app:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Verification (example via script):

```bash
python -m livepass.scripts.demo_verify /path/to/passport.jpg /path/to/selfie.mp4
```

Artifacts are saved under `outputs/{session_id}/`.

## Notes
- Heavy ML integrations are optional in the current prototype. Without them, lightweight fallbacks are used and results must not be treated as identity proof.
- Uploaded identity images and derived face crops are stored under `outputs/`; define retention and encryption controls before any real-user deployment.

## Known limitations
- Heuristics are simple and may be bypassed.
- Liveness is basic (blink + yaw only).
- OCR ROIs are generic; tune per document type for production.
- There is no authentication, rate limiting, encrypted object storage, retention job, audit trail, or vendor/model validation.
