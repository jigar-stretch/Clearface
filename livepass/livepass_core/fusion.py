from typing import List, Tuple


def fuse_decision(
    mrz_ok: bool,
    mismatch_count: int,
    live_score: float,
    blink: bool,
    head_turn: bool,
    similarity: float,
    ai_risk: str,
) -> Tuple[str, List[str]]:
    reasons: List[str] = []

    if mrz_ok:
        reasons.append("mrz_valid")

    if similarity >= 0.6:
        reasons.append("match_ok")

    if blink or head_turn:
        reasons.append("liveness_ok")

    # Hard fails
    if not mrz_ok:
        return "FAIL", [r for r in reasons if r != "mrz_valid"] + ["mrz_invalid"]
    if similarity < 0.5:
        return "FAIL", [r for r in reasons if r != "match_ok"] + ["match_low"]
    if (not blink) and (not head_turn):
        return "FAIL", [r for r in reasons if r != "liveness_ok"] + ["no_liveness"]

    # Review conditions
    if ai_risk == "high" or mismatch_count > 0 or (0.5 <= similarity < 0.6):
        extra = []
        if ai_risk == "high":
            extra.append("ai_risk_high")
        if mismatch_count > 0:
            extra.append("visual_mismatch")
        if 0.5 <= similarity < 0.6:
            extra.append("match_borderline")
        return "REVIEW", reasons + extra

    return "PASS", reasons
