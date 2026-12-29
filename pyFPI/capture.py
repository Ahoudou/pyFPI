"""Camera and image acquisition backends for Fluorescent Penetrant Inspection (FPI)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class FrameSource(Protocol):
    """Common interface for offline photos, USB cameras, and GigE Vision cameras."""

    def open(self) -> None: ...
    def read(self) -> np.ndarray: ...
    def close(self) -> None: ...
    def __enter__(self) -> FrameSource: ...
    def __exit__(self, *args) -> None: ...


class _BaseSource:
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()


class ImageFileSource(_BaseSource):
    """Offline source reading a single image or cycling through a folder of FPI photos."""

    _EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._files: list[Path] = []
        self._index = 0

    def open(self) -> None:
        if self.path.is_file():
            self._files = [self.path]
        elif self.path.is_dir():
            self._files = sorted(
                p for p in self.path.iterdir() if p.suffix.lower() in self._EXTS
            )
        else:
            raise FileNotFoundError(f"Image path not found: {self.path}")

        if not self._files:
            raise ValueError(f"No supported image files found in {self.path}")
        self._index = 0

    def read(self) -> np.ndarray:
        if not self._files:
            raise RuntimeError("Source is not open; call open() or use 'with'.")
        img_path = self._files[self._index % len(self._files)]
        self._index += 1
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"Failed to decode image: {img_path}")
        return frame

    def close(self) -> None:
        self._files = []


class USBCameraSource(_BaseSource):
    """Local USB / UVC camera backend via OpenCV."""

    def __init__(self, device_index: int = 0, width: int | None = None, height: int | None = None) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open USB camera index {self.device_index}")
        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError("USB camera is not open.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from USB camera.")
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class GigECameraSource(_BaseSource):
    """Industrial GigE Vision camera backend via pyGigEVision (for FPI booth cameras)."""

    def __init__(self, ip: str | None = None, timeout: float = 2.0) -> None:
        self.ip = ip
        self.timeout = timeout
        self._cam = None

    def open(self) -> None:
        try:
            from pyGigEVision import Camera as GigECamera
        except ImportError as exc:
            raise ImportError(
                "pyGigEVision is required for GigE cameras. Install with: pip install pyGigEVision"
            ) from exc

        self._cam = GigECamera(ip=self.ip) if self.ip else GigECamera()
        self._cam.connect()

    def read(self) -> np.ndarray:
        if self._cam is None:
            raise RuntimeError("GigE camera is not connected.")
        frame = self._cam.grab(timeout=self.timeout)
        # Normalize monochrome GigE frames to 3-channel BGR so downstream HSV logic works identically
        if frame.ndim == 2:
            if frame.dtype != np.uint8:
                frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return frame

    def close(self) -> None:
        if self._cam is not None:
            self._cam.disconnect()
            self._cam = None
