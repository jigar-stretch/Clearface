from livepass_core.utils.mrz import compute_check_digit


def test_compute_check_digit_examples():
    # ICAO examples: Number "L898902C3" -> check digit 6 (per standard example)
    assert compute_check_digit("L898902C3") == "6"

    # Another: "123456789" weights 7,3,1 repeated
    assert compute_check_digit("123456789") == str((1*7+2*3+3*1+4*7+5*3+6*1+7*7+8*3+9*1) % 10)
