import numpy as np
import pytest

from pyFPI import ImageFileSource, analyze_fpi_frame, generate_fpi_plate


def test_analyze_synthetic_plate_detects_linear_and_rounded(tmp_path):
    img_path = tmp_path / "plate.png"
    _, expected = generate_fpi_plate(pixels_per_mm=10.0, save_path=img_path)

    with ImageFileSource(img_path) as src:
        frame = src.read()

    annotated, detected = analyze_fpi_frame(frame, pixels_per_mm=10.0)
    assert annotated.shape == frame.shape
    assert [d.kind for d in detected] == [e.kind for e in expected]

    linear, rounded = detected
    assert linear.length_mm == pytest.approx(6.0, abs=1.0)
    assert rounded.length_mm == pytest.approx(1.8, abs=0.5)


def test_analyze_invalid_inputs():
    with pytest.raises(ValueError, match="pixels_per_mm"):
        analyze_fpi_frame(np.zeros((10, 10, 3), dtype=np.uint8), pixels_per_mm=0)
