"""UV-A fluorescence segmentation and millimeter indication sizing for FPI."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Indication:
    """Detected fluorescent indication measured in millimeters."""

    id: int
    kind: str  # "LINEAR" or "ROUNDED"
    length_mm: float
    width_mm: float
    aspect_ratio: float
    center_px: tuple[int, int]
    bbox_px: tuple[int, int, int, int]


def segment_fluorescence(
    frame_bgr: np.ndarray,
    hsv_lower: tuple[int, int, int] = (25, 80, 120),
    hsv_upper: tuple[int, int, int] = (95, 255, 255),
) -> np.ndarray:
    """Return a binary mask (0 or 255) of yellow-green fluorescent bleed-out."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def analyze_fpi_frame(
    frame_bgr: np.ndarray,
    pixels_per_mm: float = 10.0,
    min_length_mm: float = 0.5,
    linear_ratio_threshold: float = 3.0,
) -> tuple[np.ndarray, list[Indication]]:
    """Detect, classify, and annotate fluorescent PT indications on *frame_bgr*.

    Per ISO 3452 / ASTM E1417 geometry rules, an indication with
    ``length > 3 * width`` is classified as ``"LINEAR"``; otherwise ``"ROUNDED"``.
    """
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")

    mask = segment_fluorescence(frame_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort left-to-right so indication IDs are deterministic
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])

    annotated = frame_bgr.copy()
    indications: list[Indication] = []

    for cnt in contours:
        (cx, cy), (w_px, h_px), _ = cv2.minAreaRect(cnt)
        major_px = max(w_px, h_px)
        minor_px = max(min(w_px, h_px), 1.0)

        length_mm = major_px / pixels_per_mm
        width_mm = minor_px / pixels_per_mm
        if length_mm < min_length_mm:
            continue

        aspect_ratio = length_mm / width_mm
        kind = "LINEAR" if aspect_ratio > linear_ratio_threshold else "ROUNDED"
        x, y, bw, bh = cv2.boundingRect(cnt)
        idx = len(indications) + 1

        indications.append(
            Indication(
                id=idx,
                kind=kind,
                length_mm=round(length_mm, 2),
                width_mm=round(width_mm, 2),
                aspect_ratio=round(aspect_ratio, 2),
                center_px=(int(round(cx)), int(round(cy))),
                bbox_px=(x, y, bw, bh),
            )
        )

        color = (0, 0, 255) if kind == "LINEAR" else (0, 255, 255)
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(
            annotated,
            f"#{idx} {kind} {length_mm:.1f}mm",
            (x, max(y - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return annotated, indications