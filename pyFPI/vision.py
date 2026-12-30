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


def check_ambient_darkness(
    frame_bgr: np.ndarray,
    max_median_value: float = 110.0,
) -> tuple[bool, float, str | None]:
    """Check whether *frame_bgr* has a dark UV-A booth background.

    Per ISO 3452 / ASTM E1417, fluorescent penetrant inspection requires a darkened
    inspection area (< 20 lux visible ambient light). High median HSV brightness
    indicates a brightly lit scene that may cause false-positive color detections.

    Returns ``(is_dark_enough, median_v, warning_message_or_None)``.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    median_v = float(np.median(hsv[:, :, 2]))
    if median_v > max_median_value:
        return (
            False,
            round(median_v, 1),
            (
                f"High ambient scene brightness (median V={median_v:.1f} > {max_median_value:.0f}); "
                "image may be taken under bright visible light rather than a darkened 365 nm UV-A booth."
            ),
        )
    return True, round(median_v, 1), None


def segment_fluorescence(
    frame_bgr: np.ndarray,
    hsv_lower: tuple[int, int, int] = (25, 30, 110),
    hsv_upper: tuple[int, int, int] = (105, 255, 255),
    morph_open: bool = False,
) -> np.ndarray:
    """Return a binary mask (0 or 255) of fluorescent bleed-out under UV-A light."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    if morph_open:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def analyze_fpi_frame(
    frame_bgr: np.ndarray,
    pixels_per_mm: float = 10.0,
    min_length_mm: float = 0.5,
    linear_ratio_threshold: float = 3.0,
    hsv_lower: tuple[int, int, int] = (25, 30, 110),
    hsv_upper: tuple[int, int, int] = (105, 255, 255),
    morph_open: bool = False,
) -> tuple[np.ndarray, list[Indication]]:
    """Detect, classify, and annotate fluorescent PT indications on *frame_bgr*.

    Per ISO 3452 / ASTM E1417 geometry rules, an indication with
    ``length > 3 * width`` is classified as ``"LINEAR"``; otherwise ``"ROUNDED"``.
    """
    if pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")

    mask = segment_fluorescence(
        frame_bgr,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        morph_open=morph_open,
    )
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
