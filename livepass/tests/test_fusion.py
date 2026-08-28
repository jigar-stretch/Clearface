from livepass.livepass_core.fusion import fuse_decision


def test_liveness_requires_blink_and_head_turn():
    decision, reasons = fuse_decision(True, 0, 1.0, True, False, 0.9, "low")
    assert decision == "FAIL"
    assert "no_liveness" in reasons
