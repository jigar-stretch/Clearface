from typing import Dict
import re
import numpy as np

try:
    import easyocr  # type: ignore
except Exception:  # pragma: no cover
    easyocr = None  # type: ignore


# Very lightweight visual OCR via EasyOCR if available; otherwise regex over nothing
# In real use, define ROIs and parse fields. Here we provide a minimal placeholder.

def extract_visual_fields(image_bgr: np.ndarray) -> Dict[str, str]:
    fields = {"name": "", "dob": "", "expiry": "", "passport_no": ""}
    if easyocr is None:
        return fields
    try:
        reader = easyocr.Reader(["en"], gpu=False)
        results = reader.readtext(image_bgr)
        texts = " ".join([t[1] for t in results])
        # Naive regex for YYMMDD dates
        dates = re.findall(r"\b(\d{2}[01]\d[0-3]\d)\b", texts)
        m_pass = re.search(r"\b([A-Z0-9]{6,9})\b", texts)
        if dates:
            fields["dob"] = dates[0]
        if len(dates) > 1:
            fields["expiry"] = dates[1]
        if m_pass:
            fields["passport_no"] = m_pass.group(1)
        # Name heuristic: words in all-caps separated by spaces
        m_name = re.findall(r"\b[A-Z]{2,}\b", texts)
        if m_name:
            fields["name"] = " ".join(m_name[:3])
    except Exception:
        pass
    return fields
