"""Pixel-to-millimeter spatial calibration helpers for FPI images."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ScaleCalibration:
    """Spatial calibration result converting image pixels to millimeters."""

    pixels_per_mm: float
    mm_per_pixel: float
    reference_px: float
    known_mm: float
    method: str


def calibrate_from_points(
    pt1_px: tuple[float, float],
    pt2_px: tuple[float, float],
    known_mm: float,
) -> ScaleCalibration:
    """Compute ``pixels_per_mm`` from two pixel endpoints spanning *known_mm* (e.g., on a ruler)."""
    if known_mm <= 0:
        raise ValueError("known_mm must be positive.")
    dist_px = math.hypot(pt2_px[0] - pt1_px[0], pt2_px[1] - pt1_px[1])
    if dist_px <= 0:
        raise ValueError("pt1_px and pt2_px must be distinct points.")
    ppm = dist_px / known_mm
    return ScaleCalibration(
        pixels_per_mm=round(ppm, 4),
        mm_per_pixel=round(1.0 / ppm, 6),
        reference_px=round(dist_px, 2),
        known_mm=known_mm,
        method="two_point_ruler",
    )


def calibrate_from_marker(
    frame_bgr: np.ndarray,
    known_marker_mm: float,
    hsv_lower: tuple[int, int, int] = (0, 0, 200),
    hsv_upper: tuple[int, int, int] = (180, 60, 255),
) -> ScaleCalibration:
    """Detect the largest high-contrast reference marker in *frame_bgr* and compute scale.

    Useful when placing a white calibration sticker or gauge block of known width
    (in millimeters) next to the inspected area.
    """
    if known_marker_mm <= 0:
        raise ValueError("known_marker_mm must be positive.")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array(hsv_lower, dtype=np.uint8),
        np.array(hsv_upper, dtype=np.uint8),
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No calibration marker detected in frame.")

    largest = max(contours, key=cv2.contourArea)
    (_, _), (w_px, h_px), _ = cv2.minAreaRect(largest)
    major_px = max(w_px, h_px)
    if major_px <= 0:
        raise ValueError("Detected marker has zero width.")

    ppm = major_px / known_marker_mm
    return ScaleCalibration(
        pixels_per_mm=round(ppm, 4),
        mm_per_pixel=round(1.0 / ppm, 6),
        reference_px=round(major_px, 2),
        known_mm=known_marker_mm,
        method="reference_marker",
    )
