import cv2
import numpy as np
import pytest

from pyFPI.calibration import calibrate_from_marker, calibrate_from_points
from pyFPI.cli import main


def test_calibrate_from_points_horizontal_and_diagonal():
    cal = calibrate_from_points((100.0, 200.0), (250.0, 200.0), known_mm=15.0)
    assert cal.pixels_per_mm == pytest.approx(10.0)
    assert cal.mm_per_pixel == pytest.approx(0.1)
    assert cal.method == "two_point_ruler"

    with pytest.raises(ValueError, match="known_mm"):
        calibrate_from_points((0, 0), (10, 0), known_mm=0)

    with pytest.raises(ValueError, match="distinct"):
        calibrate_from_points((5, 5), (5, 5), known_mm=10.0)


def test_calibrate_from_marker_detects_white_reference_patch():
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    # Draw a 100x40 px white calibration sticker representing a 10.0 mm gauge block
    cv2.rectangle(frame, (50, 50), (149, 89), (255, 255, 255), thickness=-1)

    cal = calibrate_from_marker(frame, known_marker_mm=10.0)
    assert cal.pixels_per_mm == pytest.approx(10.0, abs=0.2)
    assert cal.method == "reference_marker"


def test_cli_calibrate_points(capsys):
    rc = main(["calibrate", "--known-mm", "10.0", "--p1", "0", "0", "--p2", "120", "0"])
    assert rc == 0
    assert "Scale: 12.0 px/mm" in capsys.readouterr().out
