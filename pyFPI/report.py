"""Inspection report generation (CSV, JSON, and annotated image) for pyFPI."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .metrics import AcceptanceCriteria, EvaluationSummary, evaluate_indications
from .vision import Indication

_VERIFICATION_NOTE = (
    "Automated computer-vision aid only. Final indication evaluation and part "
    "acceptance require verification by a certified PT Level 2 or Level 3 inspector "
    "per ISO 3452 / ASTM E1417."
)


@dataclass(frozen=True)
class InspectionReport:
    """Auditable summary of a single FPI frame inspection."""

    part_id: str
    inspector: str
    timestamp_utc: str
    pixels_per_mm: float
    total_indications: int
    linear_count: int
    rounded_count: int
    disposition: str
    evaluation: EvaluationSummary
    indications: list[Indication]
    warnings: list[str] = field(default_factory=list)
    verification_note: str = _VERIFICATION_NOTE


def build_report(
    indications: list[Indication],
    part_id: str = "UNSPECIFIED",
    inspector: str = "UNSPECIFIED",
    pixels_per_mm: float = 10.0,
    criteria: AcceptanceCriteria | None = None,
    warnings: list[str] | None = None,
) -> InspectionReport:
    """Construct an :class:`InspectionReport` with acceptance criteria evaluation."""
    linear_count = sum(1 for ind in indications if ind.kind == "LINEAR")
    rounded_count = sum(1 for ind in indications if ind.kind == "ROUNDED")
    evaluation = evaluate_indications(
        indications,
        pixels_per_mm=pixels_per_mm,
        criteria=criteria,
    )
    return InspectionReport(
        part_id=part_id,
        inspector=inspector,
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        pixels_per_mm=pixels_per_mm,
        total_indications=len(indications),
        linear_count=linear_count,
        rounded_count=rounded_count,
        disposition=evaluation.disposition,
        evaluation=evaluation,
        indications=list(indications),
        warnings=list(warnings) if warnings else [],
    )


def save_report_bundle(
    report: InspectionReport,
    annotated_bgr: np.ndarray,
    out_dir: str | Path,
) -> dict[str, Path]:
    """Write ``annotated.png``, ``indications.csv``, and ``report.json`` into *out_dir*."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    img_path = dest / "annotated.png"
    csv_path = dest / "indications.csv"
    json_path = dest / "report.json"

    if not cv2.imwrite(str(img_path), annotated_bgr):
        raise OSError(f"Failed to write annotated image to {img_path}")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "kind", "length_mm", "width_mm", "aspect_ratio", "center_x", "center_y"])
        for ind in report.indications:
            writer.writerow(
                [
                    ind.id,
                    ind.kind,
                    f"{ind.length_mm:.2f}",
                    f"{ind.width_mm:.2f}",
                    f"{ind.aspect_ratio:.2f}",
                    ind.center_px[0],
                    ind.center_px[1],
                ]
            )

    payload = {
        **asdict(report),
        "evaluation": asdict(report.evaluation),
        "indications": [asdict(ind) for ind in report.indications],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {"image": img_path, "csv": csv_path, "json": json_path}
