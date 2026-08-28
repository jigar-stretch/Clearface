from typing import Optional, Dict, Any
import re

try:
    from passporteye import read_mrz
except Exception:  # pragma: no cover
    read_mrz = None  # type: ignore


CHAR_MAP = {**{str(i): i for i in range(10)}, **{chr(ord('A')+i): 10+i for i in range(26)}, '<': 0}
WEIGHTS = [7, 3, 1]


def compute_check_digit(field: str) -> str:
    total = 0
    for idx, ch in enumerate(field):
        v = CHAR_MAP.get(ch, 0)
        total += v * WEIGHTS[idx % 3]
    return str(total % 10)


def read_mrz_with_passporteye(image_bgr) -> Optional[Dict[str, Any]]:
    if read_mrz is None:
        return None
    try:
        res = read_mrz(image_bgr)
        if res is None:
            return None
        mrz = res.to_dict()  # type: ignore[union-attr]
        # Normalize fields
        fields = {
            "surname": mrz.get("surname") or mrz.get("name") or "",
            "given_names": mrz.get("given_names") or "",
            "dob": mrz.get("date_of_birth") or mrz.get("birth_date") or "",
            "expiry": mrz.get("expiration_date") or mrz.get("expiry_date") or "",
            "passport_no": (mrz.get("number") or "").replace(" ", ""),
            "mrz1": mrz.get("mrz1") or "",
            "mrz2": mrz.get("mrz2") or "",
            "valid_number": mrz.get("valid_number"),
            "valid_date_of_birth": mrz.get("valid_date_of_birth"),
            "valid_expiration_date": mrz.get("valid_expiration_date"),
        }
        return fields
    except Exception:
        return None


def validate_mrz(fields: Dict[str, Any]) -> bool:
    # Validate check digits according to MRZ TD3 (passport) if strings present
    try:
        number = re.sub(r"[^A-Z0-9<]", "", fields.get("passport_no", ""))
        dob = re.sub(r"[^0-9<]", "", fields.get("dob", ""))
        expiry = re.sub(r"[^0-9<]", "", fields.get("expiry", ""))

        if not (6 <= len(number) <= 9 and len(dob) == 6 and len(expiry) == 6):
            return False

        parser_flags = [
            fields.get("valid_number"),
            fields.get("valid_date_of_birth"),
            fields.get("valid_expiration_date"),
        ]
        if any(flag is False for flag in parser_flags):
            return False

        number_cd = fields.get("number_check") or compute_check_digit(number)
        dob_cd = fields.get("dob_check") or compute_check_digit(dob)
        expiry_cd = fields.get("expiry_check") or compute_check_digit(expiry)

        # If MRZ strings exist, verify against embedded digits if present
        mrz2 = fields.get("mrz2", "")
        ok_number = True
        ok_dob = True
        ok_expiry = True
        if mrz2:
            # TD3: positions: number(1-9), number_cd(10), dob(14-19), dob_cd(20), expiry(22-27), expiry_cd(28)
            # We will search digits where plausible
            if len(mrz2) >= 10:
                ok_number = (mrz2[9].isdigit() and mrz2[9] == number_cd)
            if len(mrz2) >= 20:
                ok_dob = (mrz2[19].isdigit() and mrz2[19] == dob_cd)
            if len(mrz2) >= 28:
                ok_expiry = (mrz2[27].isdigit() and mrz2[27] == expiry_cd)
        # Never accept values merely because we computed their expected digits.
        has_evidence = bool(mrz2) or all(flag is True for flag in parser_flags)
        return bool(has_evidence and ok_number and ok_dob and ok_expiry)
    except Exception:
        return False
