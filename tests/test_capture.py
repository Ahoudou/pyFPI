import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from pyFPI.capture import GigECameraSource, ImageFileSource, USBCameraSource
from pyFPI.synthetic import generate_fpi_plate


def test_image_file_source_single_and_directory(tmp_path):
    img_a = tmp_path / "plate_01.png"
    img_b = tmp_path / "plate_02.png"
    generate_fpi_plate(width_px=320, height_px=240, seed=1, save_path=img_a)
    generate_fpi_plate(width_px=320, height_px=240, seed=2, save_path=img_b)

    # Single file mode
    with ImageFileSource(img_a) as src:
        frame = src.read()
        assert frame.shape == (240, 320, 3)
        assert frame.dtype == np.uint8

    # Directory cycling mode
    with ImageFileSource(tmp_path) as src:
        f1 = src.read()
        f2 = src.read()
        f3 = src.read()  # wraps back to plate_01.png
        assert np.array_equal(f1, f3)
        assert not np.array_equal(f1, f2)


def test_image_file_source_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImageFileSource(tmp_path / "does_not_exist.png").open()


def test_usb_camera_source_mocked(monkeypatch):
    fake_frame, _ = generate_fpi_plate(width_px=320, height_px=240)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, fake_frame)
    monkeypatch.setattr("cv2.VideoCapture", lambda idx: mock_cap)

    with USBCameraSource(device_index=0, width=320, height=240) as cam:
        frame = cam.read()
        assert frame.shape == (240, 320, 3)
    mock_cap.release.assert_called_once()


def test_gige_camera_source_normalizes_16bit_mono(monkeypatch):
    mono_16bit = np.linspace(0, 4095, 240 * 320, dtype=np.uint16).reshape(240, 320)
    fake_cam = MagicMock()
    fake_cam.grab.return_value = mono_16bit
    fake_mod = SimpleNamespace(Camera=lambda ip=None: fake_cam)
    monkeypatch.setitem(sys.modules, "pyGigEVision", fake_mod)

    with GigECameraSource(ip="169.254.1.20") as cam:
        frame = cam.read()
        assert frame.shape == (240, 320, 3)
        assert frame.dtype == np.uint8
    fake_cam.connect.assert_called_once()
    fake_cam.disconnect.assert_called_once()
