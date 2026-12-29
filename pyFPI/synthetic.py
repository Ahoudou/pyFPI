"""Synthetic UV-A Fluorescent Penetrant Inspection (FPI) image generator for offline testing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class SyntheticDefect:
    """Ground-truth defect placed on a synthetic test panel."""

    kind: str  # "LINEAR" or "ROUNDED"
    length_mm: float
    width_mm: float
    center_px: tuple[int, int]


def generate_fpi_plate(
    width_px: int = 640,
    height_px: int = 480,
    pixels_per_mm: float = 10.0,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> tuple[np.ndarray, list[SyntheticDefect]]:
    """Generate a synthetic UV-A FPI image with known linear and rounded indications.

    Returns ``(frame_bgr, ground_truth_defects)``.
    """
    rng = np.random.default_rng(seed)

    # Dark purple-blue background simulating 365 nm UV-A reflection on bare metal
    frame = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    frame[:, :, 0] = 45  # Blue channel
    frame[:, :, 2] = 18  # Slight red tint (UV-A purple)

    # Subtle sensor read noise
    noise = rng.integers(-4, 5, size=frame.shape, dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Fluorescent yellow-green dye color in BGR (B=30, G=245, R=210)
    fluo_bgr = (30, 245, 210)
    defects: list[SyntheticDefect] = []

    # 1. Linear indication (e.g., 6.0 mm x 0.6 mm crack -> aspect ratio 10:1)
    lin_len_mm, lin_wid_mm = 6.0, 0.6
    lin_len_px = int(round(lin_len_mm * pixels_per_mm))
    lin_wid_px = max(2, int(round(lin_wid_mm * pixels_per_mm)))
    c1 = (width_px // 3, height_px // 2)
    pt1 = (c1[0] - lin_len_px // 2, c1[1] - 8)
    pt2 = (c1[0] + lin_len_px // 2, c1[1] + 8)
    cv2.line(frame, pt1, pt2, fluo_bgr, thickness=lin_wid_px, lineType=cv2.LINE_AA)
    defects.append(
        SyntheticDefect(kind="LINEAR", length_mm=lin_len_mm, width_mm=lin_wid_mm, center_px=c1)
    )

    # 2. Rounded indication (e.g., 1.8 mm diameter porosity -> aspect ratio 1:1)
    rnd_diam_mm = 1.8
    radius_px = max(2, int(round((rnd_diam_mm * pixels_per_mm) / 2.0)))
    c2 = (2 * width_px // 3, height_px // 3)
    cv2.circle(frame, c2, radius_px, fluo_bgr, thickness=-1, lineType=cv2.LINE_AA)
    defects.append(
        SyntheticDefect(kind="ROUNDED", length_mm=rnd_diam_mm, width_mm=rnd_diam_mm, center_px=c2)
    )

    # Slight optical blur to mimic developer bleed-out diffusion
    frame = cv2.GaussianBlur(frame, (3, 3), sigmaX=0.7)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), frame):
            raise OSError(f"Could not write synthetic image to {out}")

    return frame, defects