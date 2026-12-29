"""pyFPI: Python toolkit for Fluorescent Penetrant Inspection (FPI)."""

from __future__ import annotations

from .capture import FrameSource, GigECameraSource, ImageFileSource, USBCameraSource
from .metrics import AcceptanceCriteria, EvaluationSummary, center_distance_mm, evaluate_indications
from .report import InspectionReport, build_report, save_report_bundle
from .synthetic import SyntheticDefect, generate_fpi_plate
from .vision import Indication, analyze_fpi_frame, segment_fluorescence

__version__ = "0.1.0"

__all__ = [
    "AcceptanceCriteria",
    "EvaluationSummary",
    "FrameSource",
    "GigECameraSource",
    "ImageFileSource",
    "Indication",
    "InspectionReport",
    "SyntheticDefect",
    "USBCameraSource",
    "__version__",
    "analyze_fpi_frame",
    "build_report",
    "center_distance_mm",
    "evaluate_indications",
    "generate_fpi_plate",
    "save_report_bundle",
    "segment_fluorescence",
]